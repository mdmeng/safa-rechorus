# -*- coding: UTF-8 -*-
"""
SAFA: Sequential Recommendation with Adaptive Sparse Attention and Frequency-Aware Encoding
（课程大作业复现实现，接入 ReChorus 2.0 框架）

参考论文:
    Cao, W.; Liu, H.; Yang, X.; Li, B.; Wang, L.; Yu, Z.; Leung, M.-F.
    "SAFA: Sequential Recommendation With Adaptive Sparse Attention and
     Frequency-Aware Encoding", IEEE TKDE, 2026, vol.38, no.7, pp.4627-4640.
    DOI: 10.1109/TKDE.2026.3686613

实现说明（与原文的对应关系，详见报告"具体实现方法"一节）:
    Eq.(2)  c_i = v_i + p_i + a_i        -> item emb + position emb + 出现频率 emb
    Eq.(3-4) alpha-entmax                -> _alpha_entmax()，bisection 求解 tau
    Eq.(5)  A_alpha = alpha-entmax(QK^T/sqrt(d)) V
    Eq.(6)  Q = ReLU(C W_Q + b_Q), K = C, V = C   （仅 Q 做投影以省参数）
    Eq.(7)  alpha = sigmoid(W_alpha c_bar + b_alpha) + 1 in (1,2)，c_bar = sum_i c_i
    Eq.(8-9) A_1 = LayN( Drop(FFN(A_alpha)) + C )
    Eq.(10-12) 沿序列维做 rfft，按阈值 omega 切分低/高频，再 irfft 回时域
    Eq.(13) A_2 = LFC[X] + beta * HFC[X]，beta 可学习
    Eq.(14) X_hat = gamma * A_1 + (1 - gamma) * A_2
    Eq.(15) X_tilde = LayN( X_hat + Drop(FFN2(X_hat)) )
    Eq.(16) 取末位置表征 x_l 与物品向量内积得到打分
    Eq.(17-18) 简化 Focal Loss: L = -sum_i (1 - p_i)^tau * log(p_i)，tau = 6

与原文的必要偏离（已在报告中记录）:
    1. 原文对全库物品做 softmax；ReChorus 的 Top-k 协议给的是 [target + N 个负例]
       的候选集，本实现在候选集上做 softmax + focal，属协议适配。
    2. 原文未说明 num_layers / num_heads / maxlen，此处按 ReChorus SASRec 惯例
       设为可调参数，默认 num_layers=1, num_heads=1, history_max=20。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import SequentialModel


# ----------------------------------------------------------------------------
# 前馈网络：ReChorus 的 utils/layers.py 未提供 PositionwiseFeedForward，此处自带
# ----------------------------------------------------------------------------
class FFN(nn.Module):
	def __init__(self, d_model, d_ff, dropout=0.5, act='relu'):
		super().__init__()
		self.net = nn.Sequential(
			nn.Linear(d_model, d_ff),
			nn.ReLU() if act == 'relu' else nn.GELU(),
			nn.Dropout(dropout),
			nn.Linear(d_ff, d_model),
		)

	def forward(self, x):
		return self.net(x)


# ----------------------------------------------------------------------------
# alpha-entmax: 稀疏概率映射（alpha=1 退化为 softmax，alpha=2 退化为 sparsemax）
# ----------------------------------------------------------------------------
def _alpha_entmax(z, alpha, n_iter=25, min_tau=-1e4):
	"""
	:param z:     [..., n] 未归一化的打分
	:param alpha: [..., 1] 或可广播到 z 前几维的张量，取值需 in (1, 2]
	:return:      概率单纯形上的稀疏分布，shape 同 z
	注意: bisection 初始区间宽度为 1.0，25 次迭代精度约 3e-8，已足够；
	      迭代次数是本模型的主要开销来源，故不宜设得过大。
	"""
	# 数值保护：alpha 过近 1 会让指数 1/(alpha-1) 爆炸。下限取 1.05 而非 1.001：
	# 实测 alpha 训练中向 1 靠拢时，1/(alpha-1)≈1000 会把 (a1*z-tau)∈[0,1] 全
	# 次方下溢成 0 -> 注意力行全零、梯度断。1.05 处指数=20，数值安全。
	alpha = alpha.clamp(min=1.05, max=2.0)
	a1 = (alpha - 1.0).unsqueeze(-1)			# [..., 1]
	exp = 1.0 / a1

	z_max = z.max(dim=-1, keepdim=True).values		# [..., 1]
	lo = a1 * z_max - 1.0
	hi = a1 * z_max
	for _ in range(n_iter):
		mid = (lo + hi) / 2.0
		p = torch.clamp(a1 * z - mid, min=0.0) ** exp
		s = p.sum(dim=-1, keepdim=True)
		too_small_tau = s > 1.0			# tau 偏小 -> 概率和 > 1 -> 抬高 tau
		lo = torch.where(too_small_tau, mid, lo)
		hi = torch.where(too_small_tau, hi, mid)
	tau = (lo + hi) / 2.0
	p = torch.clamp(a1 * z - tau, min=0.0) ** exp
	return p / p.sum(dim=-1, keepdim=True).clamp(min=1e-12)


class SparseSelfAttention(nn.Module):
	"""自适应稀疏自注意力（Eq.5-7）。支持三种 alpha 模式，用于消融与创新点对比。"""

	def __init__(self, d_model, n_heads, mode='global', alpha_init=1.5, dropout=0.5,
				 attn_dropout=0.0, alpha_pool='sum'):
		super().__init__()
		assert d_model % n_heads == 0, 'emb_size must be divisible by num_heads'
		self.d_model = d_model
		self.n_heads = n_heads
		self.d_h = d_model // n_heads
		self.mode = mode				# fixed | global | per_head
		self.alpha_init = alpha_init
		self.alpha_pool = alpha_pool		# sum(论文 Eq.7) | mean(创新 H1：长度归一化)
		self.attn_drop = nn.Dropout(attn_dropout)	# 论文未对注意力分布做 dropout，默认 0

		# Eq.(6): 仅对 Q 做投影，K = V = C
		self.w_q = nn.Linear(d_model, d_model)
		self.drop = nn.Dropout(dropout)

		if mode == 'fixed':
			self.register_buffer('fixed_alpha', torch.tensor(float(alpha_init)))
		else:
			out_dim = n_heads if mode == 'per_head' else 1
			# Eq.(7): alpha = sigmoid(W_alpha c_bar + b_alpha) + 1
			self.w_alpha = nn.Linear(d_model, out_dim)
			nn.init.normal_(self.w_alpha.weight, mean=0.0, std=0.01)
			# 关键: alpha = sigmoid(bias) + 1, 故要让初始 alpha = alpha_init,
			# 需 sigmoid(bias) = alpha_init - 1, 即 bias = logit(alpha_init - 1)。
			# (旧版本误写成比值 (a0-1)/(1-(a0-1)), 使 alpha_init=1.5 时 bias=6.9,
			#  sigmoid 饱和 -> alpha 实际起步 1.999 且梯度~1e-3, "自适应"形同冻结。)
			with torch.no_grad():
				v = min(max(alpha_init - 1.0, 1e-3), 1.0 - 1e-3)
				self.w_alpha.bias.fill_(float(np.log(v / (1.0 - v))))

	def _get_alpha(self, c_bar):
		"""c_bar: [B, d] -> alpha: [B, H, 1] 或 [B, 1, 1]"""
		if self.mode == 'fixed':
			return self.fixed_alpha.expand(c_bar.size(0), self.n_heads, 1)
		a = torch.sigmoid(self.w_alpha(c_bar)) + 1.0		# [B, H or 1]
		return a.view(a.size(0), -1, 1)

	def forward(self, x, attn_mask, valid=None):
		"""x: [B, L, d]; attn_mask: [1, 1, L, L]，1 表示可见;
		valid: [B, L, 1] float, 1=真实交互 0=padding。padding 位的 item/p/f 嵌入
		是可学习的**非零**向量，若不过滤，c_bar 会随同 batch 的最大长度变化。"""
		B, L, _ = x.shape
		q = F.relu(self.w_q(x))
		k, v = x, x
		q = q.view(B, L, self.n_heads, self.d_h).transpose(1, 2)	# [B,H,L,dh]
		k = k.view(B, L, self.n_heads, self.d_h).transpose(1, 2)
		v = v.view(B, L, self.n_heads, self.d_h).transpose(1, 2)

		scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.d_h)
		scores = scores.masked_fill(attn_mask == 0, -1e4)
		if valid is not None:
			# 屏蔽 key 侧的 padding 列（否则 entmax 会把质量分给 pad 位）
			# 注意 valid 形状是 [B, L, 1]，必须先降到 [B, L] 再扩 4 个轴，
			# 否则会变成 5 维把 scores 广播成 5D。
			vmask = valid.squeeze(-1).unsqueeze(1).unsqueeze(2) == 0	# [B,1,1,L]
			scores = scores.masked_fill(vmask, -1e4)

		# 论文 c_bar = sum_i c_i（序列和表征），必须剔除 padding。
		# 创新 H1：alpha_pool='mean' 时改为对有效长度取平均，使 W_alpha·c_bar 的
		# 量级不随序列长度增长（sum 时 std ~ sqrt(l)*||W||，会把 sigmoid 推到饱和）。
		xv = x if valid is None else x * valid
		c_bar = xv.sum(dim=1)
		if self.alpha_pool == 'mean':
			if valid is not None:
				cnt = valid.squeeze(-1).sum(dim=1, keepdim=True).clamp(min=1.0)
			else:
				cnt = torch.full((B, 1), float(L), device=x.device)
			c_bar = c_bar / cnt
		alpha = self._get_alpha(c_bar)				# [B,H,1] / [B,1,1]
		alpha = alpha.expand(B, self.n_heads, 1) if alpha.size(1) == 1 else alpha

		if self.mode == 'fixed' and abs(float(self.fixed_alpha) - 1.0) < 1e-6:
			attn = scores.softmax(dim=-1)			# alpha=1 即标准 softmax（SAFA-NS 消融用）
		else:
			attn = _alpha_entmax(scores, alpha)
		self.last_alpha = alpha.detach().mean(dim=-1)	# 供可视化/分析用

		out = torch.matmul(self.attn_drop(attn), v)
		out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)
		return out


class FrequencyAwareEncoder(nn.Module):
	"""频率感知编码器（Eq.10-13）：沿序列维 FFT，按 omega 切低/高频后加权回时域。

	关键实现细节: rfft 的频点栅格由输入长度 L 决定(F=L//2+1)，而 ReChorus 的
	collate_batch 把序列 pad 到 **batch 内最大长度**，导致同一用户的频谱随同 batch
	的其他样本变化(不可复现)；且当 L 较短时 F<=omega，高频分支为空、beta 永不训练。
	因此这里一律把序列零填充到固定长度 max_len(=history_max) 再做 FFT，栅格恒定。
	"""

	def __init__(self, d_model, omega=5, beta_mode='scalar', max_len=20, filter_type='hard'):
		super().__init__()
		self.omega = omega
		self.max_len = max_len
		self.filter_type = filter_type
		if beta_mode == 'vector':
			self.beta = nn.Parameter(torch.ones(d_model) * 0.5)
		else:
			self.beta = nn.Parameter(torch.tensor(0.5))
		if filter_type == 'learnable':
			# LFF（实验开关）：低频 bin 固定为 1，只学高频 bin 的 gain
			# （F=11, omega=3 -> 8 个参数；初始化 = 0.5 = 原硬滤波器的 β）
			F = max_len // 2 + 1
			self.high_gain = nn.Parameter(torch.full((max(0, F - omega),), 0.5))

	def forward(self, x, valid=None):
		"""x: [B, L, d] -> A_2: [B, L, d]
		valid: [B, L, 1]。FFT 前必须把 padding 置零，否则 pad 位的非零嵌入会被
		当成真实信号混进低频分量。"""
		L = x.size(1)
		if valid is not None:
			x = x * valid
		pad = max(0, self.max_len - L)
		if pad > 0:					# 固定长度栅格
			x = F.pad(x, (0, 0, 0, pad))
		Ln = x.size(1)
		xf = torch.fft.rfft(x, dim=1)				# [B, F, d] 复数
		Fn = xf.size(1)
		idx = torch.arange(Fn, device=x.device)
		low = (idx < self.omega).float()
		high = 1.0 - low

		if self.filter_type == 'learnable':
			g = torch.cat([torch.ones(self.omega, device=x.device), self.high_gain])
			assert g.numel() == Fn, (g.numel(), Fn)
			out = torch.fft.irfft(xf * g.view(1, -1, 1), n=Ln, dim=1)
		else:
			lfc = torch.fft.irfft(xf * low.view(1, -1, 1), n=Ln, dim=1)
			hfc = torch.fft.irfft(xf * high.view(1, -1, 1), n=Ln, dim=1)
			out = lfc + self.beta * hfc
		if pad > 0:
			out = out[:, :L, :]
		return out


class SAFABlock(nn.Module):
	"""一个 SAFA block：稀疏注意力分支 + 频域分支 -> 加权融合 -> 前馈 + LayerNorm"""

	def __init__(self, d_model, n_heads, omega, dropout, alpha_mode='global',
				 alpha_init=1.5, use_sparse=True, use_freq=True, gamma=0.7,
				 beta_mode='scalar', attn_dropout=0.0, max_len=20, residual_skip=False,
				 alpha_pool='sum', gamma_mode='fixed', freq_filter='hard'):
		super().__init__()
		self.use_sparse, self.use_freq, self.gamma = use_sparse, use_freq, gamma
		self.gamma_init = gamma
		self.residual_skip = residual_skip		# 仅 num_layers>1 的非末块开启
		self.gamma_mode = gamma_mode			# fixed(论文 Eq.14) | learned(创新 H2)
		self.alpha_pool = alpha_pool

		if use_sparse:
			self.sam = SparseSelfAttention(d_model, n_heads, mode=alpha_mode,
										   alpha_init=alpha_init, dropout=dropout,
										   attn_dropout=attn_dropout, alpha_pool=alpha_pool)
			self.ffn1 = FFN(d_model, d_model, dropout, act='relu')	# Eq.(8)
		if use_freq:
			self.freq = FrequencyAwareEncoder(d_model, omega=omega, beta_mode=beta_mode,
											  max_len=max_len, filter_type=freq_filter)

		if gamma_mode == 'learned' and use_sparse and use_freq:
			# 创新 H2：逐序列分支门控 g = sigmoid(W_g c_bar_mean + b_g)
			# 只有两条分支都存在时才有意义；否则不创建（避免成为永不更新的参数）。
			self.gamma_gate = nn.Linear(d_model, 1)
			nn.init.normal_(self.gamma_gate.weight, mean=0.0, std=0.01)
			with torch.no_grad():
				v = min(max(gamma, 1e-3), 1.0 - 1e-3)
				self.gamma_gate.bias.fill_(float(np.log(v / (1.0 - v))))

		self.norm_in = nn.LayerNorm(d_model)
		self.norm_out = nn.LayerNorm(d_model)
		self.norm_final = nn.LayerNorm(d_model)		# Eq.(15) 外层 LayerNorm
		self.ffn2 = FFN(d_model, d_model, dropout, act='gelu')	# Eq.(15)
		self.drop = nn.Dropout(dropout)

	@staticmethod
	def _mean_pool(h, valid):
		"""h: [B,L,d], valid: [B,L,1] -> [B,d] 的有效位平均"""
		if valid is None:
			return h.mean(dim=1)
		cnt = valid.squeeze(-1).sum(dim=1, keepdim=True).clamp(min=1.0)
		return (h * valid).sum(dim=1) / cnt

	def forward(self, x, attn_mask, valid=None):
		h = self.norm_in(x)
		if self.use_sparse and self.use_freq:
			a1 = self.sam(h, attn_mask, valid)
			a1 = self.norm_out(h + self.drop(self.ffn1(a1)))		# Eq.(9)
			a2 = self.freq(h, valid)					# Eq.(13)
			if self.gamma_mode == 'learned':
				g = torch.sigmoid(self.gamma_gate(self._mean_pool(h, valid)))	# [B,1]
				g = g.unsqueeze(-1)					# [B,1,1]
				self.last_gamma = g.detach().squeeze(-1)		# [B,1] 供分析
				x_hat = g * a1 + (1.0 - g) * a2				# Eq.(14) 的逐序列版
			else:
				x_hat = self.gamma * a1 + (1.0 - self.gamma) * a2	# Eq.(14)
		elif self.use_sparse:
			a1 = self.sam(h, attn_mask, valid)
			x_hat = self.norm_out(h + self.drop(self.ffn1(a1)))
		elif self.use_freq:
			x_hat = self.freq(h, valid)
		else:
			x_hat = h
		# Eq.(15) X~ = LayN(X^ + Drop(FFN(X^)))
		out = self.norm_final(x_hat + self.drop(self.ffn2(x_hat)))
		# 多层堆叠时，非末块保留一条到输入的残差（pre-norm 常见做法），避免尺度漂移；
		# 单层(默认)与末块严格取 Eq.(15) 不做 skip。
		if self.residual_skip:
			out = x + out
		return out if valid is None else out * valid


class SAFA(SequentialModel):
	reader = 'SeqReader'
	runner = 'BaseRunner'
	# ReChorus 用 extra_log_args 拼 model_path/log 名(src/main.py:183-189，与显式
	# --log_file 无关)。凡区分性超参都要进这里，否则不同变体共用同一个 .pt。
	# 但 Linux 文件名上限 255 字节，条目过多会超限(实测 18 项 -> 300 字符保存失败)，
	# 故这里只保留短参数；loss_type/focal_tau/use_*/dropout 等由 run_exp.sh 显式
	# 传 --model_path 区分。**手工跑消融时务必自己指定 --model_path**。
	extra_log_args = ['emb_size', 'num_layers', 'num_heads', 'alpha_mode', 'alpha_init',
					  'omega', 'gamma', 'num_neg', 'test_all', 'alpha_pool', 'gamma_mode',
					  'cand_freq_emb', 'freq_filter']

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--emb_size', type=int, default=64, help='Size of embedding vectors.')
		parser.add_argument('--num_layers', type=int, default=1, help='Number of SAFA blocks.')
		parser.add_argument('--num_heads', type=int, default=1, help='Number of attention heads.')
		parser.add_argument('--omega', type=int, default=5,
							help='Low-frequency cut-off (Eq.11/12). Grid in paper: 1,3,5,7,9.')
		parser.add_argument('--gamma', type=float, default=0.7,
							help='Weight of SAM branch (Eq.14). Grid in paper: 0.1~0.9.')
		parser.add_argument('--alpha_mode', type=str, default='global',
							help="Adaptive alpha: 'fixed'|'global'(paper)|'per_head'(our innovation)")
		parser.add_argument('--alpha_init', type=float, default=1.5,
							help='Initial alpha when alpha_mode=fixed.')
		parser.add_argument('--focal_tau', type=float, default=6.0,
							help='Focusing parameter of the simplified focal loss (Eq.17).')
		parser.add_argument('--loss_type', type=str, default='focal', help="'focal' or 'ce' (SAFA-NF).")
		parser.add_argument('--use_sparse', type=int, default=1, help='0 -> SAFA-NS (no sparse SAM).')
		parser.add_argument('--use_freq', type=int, default=1, help='0 -> SAFA-NE (no freq encoder).')
		parser.add_argument('--use_freq_emb', type=int, default=1, help='0 -> SAFA-NN (no freq emb).')
		parser.add_argument('--use_pos_emb', type=int, default=1, help='0 -> SAFA-NP (no pos emb).')
		parser.add_argument('--n_freq_bucket', type=int, default=64, help='Buckets of item occurrence freq.')
		parser.add_argument('--beta_mode', type=str, default='scalar', help="'scalar' or 'vector'.")
		parser.add_argument('--attn_dropout', type=float, default=0.0,
							help='Dropout on attention weights (paper has none, keep 0).')
		parser.add_argument('--alpha_pool', type=str, default='sum',
							help="alpha conditioning: 'sum'(paper Eq.7) | 'mean'(H1 length-normalized)")
		parser.add_argument('--gamma_mode', type=str, default='fixed',
							help="branch fusion: 'fixed'(paper Eq.14) | 'learned'(H2 per-sequence gate)")
		parser.add_argument('--cand_freq_emb', type=int, default=0,
							help='1: add candidate-side frequency embedding to item scoring (experimental)')
		parser.add_argument('--freq_filter', type=str, default='hard',
							help="frequency filter: 'hard'(paper) | 'learnable'(LFF per-frequency gains)")
		return SequentialModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.emb_size = args.emb_size
		self.num_layers = args.num_layers
		self.num_heads = args.num_heads
		self.omega = args.omega
		self.gamma = args.gamma
		self.alpha_mode = args.alpha_mode
		self.alpha_init = args.alpha_init
		self.focal_tau = args.focal_tau
		self.loss_type = args.loss_type
		self.use_sparse = bool(args.use_sparse)
		self.use_freq = bool(args.use_freq)
		self.use_freq_emb = bool(args.use_freq_emb)
		self.use_pos_emb = bool(args.use_pos_emb)
		self.n_freq_bucket = args.n_freq_bucket
		self.beta_mode = args.beta_mode
		self.attn_dropout = args.attn_dropout
		self.alpha_pool = args.alpha_pool
		self.gamma_mode = args.gamma_mode
		self.cand_freq_emb = int(args.cand_freq_emb)
		self.freq_filter = args.freq_filter
		self.max_his = args.history_max
		self.len_range = torch.from_numpy(np.arange(self.max_his)).to(self.device)

		# 物品在训练集中的出现频次 -> 分桶（Eq.2 中的 a_i）
		train_items = np.asarray(corpus.data_df['train']['item_id'])
		cnt = np.bincount(train_items, minlength=self.item_num + 1).astype(np.float64)
		bucket = np.floor(np.log2(np.maximum(cnt, 1.0))).astype(np.int64)
		bucket = np.clip(bucket, 0, self.n_freq_bucket - 1)
		bucket[0] = 0					# 0 号位是 padding
		self.register_buffer('freq_bucket', torch.from_numpy(bucket).long())

		self._define_params()
		self.apply(self.init_weights)
		self._restore_gate_inits()

	def _restore_gate_inits(self):
		"""ReChorus 的 BaseModel.init_weights 通过 self.apply 把所有 Linear 的 bias
		重置为 N(0,0.01)，会覆盖构造时设好的 logit 初值。这里在 apply 之后重设
		α 门控与 γ 门控的 bias，保证 α 初始 = alpha_init、g 初始 = gamma。"""
		with torch.no_grad():
			for blk in self.blocks:
				sam = getattr(blk, 'sam', None)
				if sam is not None and hasattr(sam, 'w_alpha'):
					v = min(max(sam.alpha_init - 1.0, 1e-3), 1.0 - 1e-3)
					sam.w_alpha.bias.fill_(float(np.log(v / (1.0 - v))))
				gg = getattr(blk, 'gamma_gate', None)
				if gg is not None:
					v = min(max(blk.gamma_init, 1e-3), 1.0 - 1e-3)
					gg.bias.fill_(float(np.log(v / (1.0 - v))))

	def _define_params(self):
		self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)
		self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size)
		self.f_embeddings = nn.Embedding(self.n_freq_bucket, self.emb_size)
		self.blocks = nn.ModuleList([
			SAFABlock(d_model=self.emb_size, n_heads=self.num_heads, omega=self.omega,
					  dropout=self.dropout, alpha_mode=self.alpha_mode, alpha_init=self.alpha_init,
					  use_sparse=self.use_sparse, use_freq=self.use_freq, gamma=self.gamma,
					  beta_mode=self.beta_mode, attn_dropout=self.attn_dropout,
					  max_len=self.max_his, residual_skip=(i < self.num_layers - 1),
					  alpha_pool=self.alpha_pool, gamma_mode=self.gamma_mode,
					  freq_filter=self.freq_filter)
			for i in range(self.num_layers)
		])
		self.norm = nn.LayerNorm(self.emb_size)

	def forward(self, feed_dict):
		self.check_list = []
		i_ids = feed_dict['item_id']				# [B, n_cand]
		history = feed_dict['history_items']			# [B, L]
		lengths = feed_dict['lengths']				# [B]
		batch_size, seq_len = history.shape

		valid_his = (history > 0).long()
		# Eq.(2): item + position + frequency
		c = self.i_embeddings(history)
		if self.use_pos_emb:
			position = (lengths[:, None] - self.len_range[None, :seq_len]) * valid_his
			c = c + self.p_embeddings(position)
		if self.use_freq_emb:
			c = c + self.f_embeddings(self.freq_bucket[history])

		causality_mask = np.tril(np.ones((1, 1, seq_len, seq_len), dtype=int))
		attn_mask = torch.from_numpy(causality_mask).to(self.device)

		h = c
		valid = valid_his[:, :, None].float()
		for block in self.blocks:
			h = block(h, attn_mask, valid)
		h = self.norm(h) * valid

		his_vector = h[torch.arange(batch_size), lengths - 1, :]	# Eq.(16): 末位置表征
		i_vectors = self.i_embeddings(i_ids)
		if self.cand_freq_emb:
			i_vectors = i_vectors + self.f_embeddings(self.freq_bucket[i_ids])
		prediction = (his_vector[:, None, :] * i_vectors).sum(-1)	# [B, n_cand]
		return {'prediction': prediction.view(batch_size, -1), 'his_vector': his_vector}

	def loss(self, out_dict):
		"""简化 Focal Loss（Eq.17-18）：第 0 列为正例，其余为负例。
		Eq.18 规定 p_i = y_hat_i (y_i=1) 或 1 - y_hat_i (y_i=0)，
		因此  正例项 = -(1 - y_hat)^tau * log(y_hat)
		      负例项 = -(y_hat)^tau * log(1 - y_hat)     <-- 注意 log 里是 1-y_hat
		"""
		pred = out_dict['prediction']
		log_prob = F.log_softmax(pred, dim=-1)
		prob = log_prob.exp()
		if self.loss_type == 'ce':
			return -log_prob[:, 0].mean()
		pos_term = -(((1.0 - prob[:, 0]).clamp(min=0.0) ** self.focal_tau)
					* log_prob[:, 0]).mean()
		neg_prob = (1.0 - prob[:, 1:]).clamp(min=1e-8)
		# 按论文 Eq.(17) 对候选求和（正:负 = 1:N），不做 mean 缩放。
		# 注意: 在候选集 softmax 下 ŷ_neg ≈ 1/(N+1)，τ=6 时 ŷ^6 ≈ 1e-10 量级，
		# 负例支路近乎无梯度——这是原文公式在 Top-k 候选协议下的固有性质，
		# 已在报告"实现与偏离"一节如实说明。
		neg_term = -((prob[:, 1:] ** self.focal_tau) * neg_prob.log()).sum(dim=1).mean()
		return pos_term + neg_term
