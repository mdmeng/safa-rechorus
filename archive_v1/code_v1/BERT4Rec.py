# -*- coding: UTF-8 -*-
"""
BERT4Rec（ReChorus 2.0 风格独立实现）

参考论文:
    Sun, W. et al., CIKM 2019. "BERT4Rec: Sequential Recommendation with
    Bidirectional Encoder Representations from Transformer." arXiv:1904.06690

为什么需要这个文件:
    ReChorus 2.0 的 master 分支里 **没有** 独立的 BERT4Rec 模型，只在
    ContraRec.py / CLRec.py / S3Rec.py 里提供了 `BERT4RecEncoder` 组件，
    而该组件只返回序列末位置的向量，无法支撑 BERT4Rec 的
    CLM（Corrupted Masking / masked item prediction）训练目标。
    本文件复用框架的 `utils.layers.TransformerLayer`，补齐：
      1) 返回全序列输出的双向编码器
      2) 训练期随机掩码 + 被掩位置的全库交叉熵
      3) 推理期在历史末尾追加 [MASK] 来预测 target
    从而与 ReChorus 的 SeqReader / BaseRunner / Top-k 评估协议完全兼容。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import SequentialModel
from utils import layers


class BiTransformerEncoder(nn.Module):
	"""双向 Transformer 编码器，返回全序列表示（区别于只回末位置的 BERT4RecEncoder）。"""

	def __init__(self, emb_size, max_his, num_layers=2, num_heads=2, dropout=0.5):
		super().__init__()
		self.p_embeddings = nn.Embedding(max_his + 2, emb_size)
		self.transformer_block = nn.ModuleList([
			layers.TransformerLayer(d_model=emb_size, d_ff=emb_size, n_heads=num_heads,
									dropout=dropout, kq_same=False)
			for _ in range(num_layers)
		])

	def forward(self, seq, lengths):
		"""seq: [B, L, d] 已含 item embedding; lengths: [B] 有效长度(含 MASK 位)"""
		B, L, _ = seq.shape
		len_range = torch.from_numpy(np.arange(L)).to(seq.device)
		valid_mask = len_range[None, :] < lengths[:, None]
		position = len_range[None, :] * valid_mask.long()
		seq = seq + self.p_embeddings(position)
		attn_mask = valid_mask.view(B, 1, 1, L)
		for block in self.transformer_block:
			seq = block(seq, attn_mask)
		return seq * valid_mask[:, :, None].float()


class BERT4Rec(SequentialModel):
	reader = 'SeqReader'
	runner = 'BaseRunner'
	# 同 SAFA: 所有影响模型行为的超参都要进 extra_log_args，否则共用 .pt 互相覆盖
	extra_log_args = ['emb_size', 'num_layers', 'num_heads', 'mask_prob',
					  'dropout', 'history_max']

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--emb_size', type=int, default=64, help='Size of embedding vectors.')
		parser.add_argument('--num_layers', type=int, default=2, help='Number of transformer layers.')
		parser.add_argument('--num_heads', type=int, default=2, help='Number of attention heads.')
		parser.add_argument('--mask_prob', type=float, default=0.2,
							help='Masking ratio p of the CLM objective (paper: 0.2 for Beauty).')
		return SequentialModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.emb_size = args.emb_size
		self.num_layers = args.num_layers
		self.num_heads = args.num_heads
		self.mask_prob = args.mask_prob
		self.max_his = args.history_max
		self.mask_id = self.item_num			# 物品表多留一行给 [MASK]
		self._define_params()
		self.apply(self.init_weights)

	def _define_params(self):
		self.i_embeddings = nn.Embedding(self.item_num + 1, self.emb_size)
		self.encoder = BiTransformerEncoder(self.emb_size, self.max_his,
											num_layers=self.num_layers,
											num_heads=self.num_heads,
											dropout=self.dropout)

	def _random_mask(self, history, lengths):
		"""训练期：对每条序列按比例 p 随机掩码，返回掩码输入与被掩位置的真值。"""
		B, L = history.shape
		masked = history.clone()
		targets = torch.zeros_like(history)
		n_mask = torch.ceil(lengths.float() * self.mask_prob).long().clamp(min=1)
		rand = torch.rand(B, L, device=history.device)
		pos_valid = torch.from_numpy(np.arange(L)[None, :]).to(history.device) < lengths[:, None]
		order = torch.rand(B, L, device=history.device).argsort(dim=-1)
		rank = order.argsort(dim=-1)						# 位置在随机序中的名次
		select = pos_valid & (rank < n_mask[:, None])
		masked[select] = self.mask_id
		targets[select] = history[select]
		return masked, targets, select

	def forward(self, feed_dict):
		self.check_list = []
		history = feed_dict['history_items']			# [B, L]
		lengths = feed_dict['lengths']					# [B]
		i_ids = feed_dict['item_id']					# [B, n_cand]，第 0 列为 target
		B = history.size(0)

		if feed_dict.get('phase', 'train') == 'train':
			masked, targets, select = self._random_mask(history, lengths)
			seq = self.encoder(self.i_embeddings(masked), lengths)
			rep = seq[select]							# [n_mask, d]
			item_weight = self.i_embeddings.weight[1:self.item_num]	# 物品 id 1..item_num-1
			# 注意: ReChorus 的 BaseRunner.fit 会把 out_dict['prediction'] 按
			# [batch_size, n_candidates] 的形状做 shuffle 还原, 因此 CLM 的全库
			# logits 必须放在独立的键里, 不能占用 'prediction'。
			return {
				'prediction': torch.zeros(history.size(0), i_ids.size(1), device=history.device),
				'mask_logits': rep @ item_weight.t(),
				'mask_labels': targets[select] - 1,
				'is_train': True,
			}
		else:
			# 推理：在历史末尾追加 [MASK]，用 MASK 位置的输出预测 target
			seq_in = F.pad(history, (0, 1))				# [B, L+1]
			pos = lengths.clamp(max=seq_in.size(1) - 1)
			seq_in[torch.arange(B), pos] = self.mask_id
			seq = self.encoder(self.i_embeddings(seq_in), pos + 1)
			his_vector = seq[torch.arange(B), pos, :]
			i_vectors = self.i_embeddings(i_ids)
			prediction = (his_vector[:, None, :] * i_vectors).sum(-1)
			return {'prediction': prediction.view(B, -1), 'is_train': False}

	def loss(self, out_dict):
		if out_dict.get('is_train'):
			return F.cross_entropy(out_dict['mask_logits'], out_dict['mask_labels'].long())
		# 理论上不会走到（评估不调 loss），保底用 BPR 形式
		pred = out_dict['prediction']
		pos_pred, neg_pred = pred[:, 0], pred[:, 1:]
		return F.softplus(-(pos_pred[:, None] - neg_pred)).mean()
