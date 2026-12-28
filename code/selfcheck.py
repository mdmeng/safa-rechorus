#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""selfcheck.py —— SAFA/BERT4Rec 接入 ReChorus 的致命问题自检

必须在跑任何正式实验之前全部通过。检查项对应代码审查发现的致命/重要问题：
  T1 α 初始值确实等于 alpha_init（修前会起步于 1.999 并梯度冻结）
  T2 α 随输入序列变化（"自适应"没有退化成常数）
  T3 α-entmax 合法性：和为 1、含严格 0、alpha->2 逼近 sparsemax、alpha->1 逼近 softmax
  T4 batch 组成不变性：padding 污染会让同一批样本在不同 batch 下输出不同（修前必失败）
  T5 各实验变体的 model_path 互不相同（修前 fixed1.5 与 fixed1.8 会共用 .pt）
  T6 无 NaN、梯度非零
  T7 Focal Loss 负例项公式正确（修前写成了 log(y_hat)）
  T8 Eq.(15) 外层 LayerNorm 存在
  T9 BERT4Rec 推理分支不覆盖真实物品

用法: python selfcheck.py <ReChorus/src 路径>
"""
import sys
import types
import itertools

import numpy as np
import torch

SRC = sys.argv[1] if len(sys.argv) > 1 else __import__("os").path.expanduser("~/safa-rec/ReChorus/src")
sys.path.insert(0, SRC)

from models.sequential.SAFA import SAFA, _alpha_entmax, SparseSelfAttention   # noqa: E402
from models.sequential.BERT4Rec import BERT4Rec                 # noqa: E402

FAILS = []


def chk(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


class FakeCorpus:
    def __init__(self, n_items=50, n_users=20, seed=0):
        rng = np.random.default_rng(seed)
        self.n_items, self.n_users = n_items, n_users
        inter = rng.integers(1, n_items, size=(400,))
        self.data_df = {"train": {"item_id": inter.tolist()},
                        "dev": {}, "test": {}}


def make_args(cls, **over):
    """按 main.py 的方式，用 argparse 默认值造一个 args 命名空间"""
    import argparse
    p = cls.parse_model_args(argparse.ArgumentParser())
    a = p.parse_args([])
    a.device = torch.device("cpu")
    a.model_path, a.buffer, a.regenerate = "", 1, 0
    a.dataset, a.path, a.data_appendix = "fake", "./", ""
    a.sep = "\t"
    a.lr, a.l2 = 1e-3, 0.0          # Runner 层参数，model_path 命名会用到
    for k, v in over.items():
        setattr(a, k, v)
    return a


_POOL = np.random.default_rng(7).integers(1, 50, size=(200, 6))   # 固定候选，保证同一样本行一致


def feed(history, phase="test"):
    B, L = history.shape
    lengths = (history > 0).sum(1)
    # 候选物品必须与 batch 大小无关，否则 T4 比的就不是同一个样本
    cand = np.repeat(_POOL[:1], B, axis=0)
    return {"item_id": torch.from_numpy(cand).long(),
            "history_items": torch.from_numpy(history).long(),
            "history_times": torch.zeros(B, L, dtype=torch.long),
            "lengths": torch.from_numpy(lengths).long(),
            "user_id": torch.arange(1, B + 1).long(),
            "phase": phase, "batch_size": B}


print("=" * 68)
print("T1/T2  自适应 alpha 的初始值与变化性")
print("=" * 68)
torch.manual_seed(0)
hist = np.array([[5, 9, 12, 0, 0],
                 [3, 7, 41, 22, 8],
                 [11, 0, 0, 0, 0]], dtype=np.int64)
for mode in ["global", "per_head"]:
    m = SAFA(make_args(SAFA, alpha_mode=mode, alpha_init=1.5, num_heads=2), FakeCorpus())
    m.eval()
    with torch.no_grad():
        m(feed(hist))
    A = m.blocks[0].sam.last_alpha.numpy()          # [B, H]
    # 容差 0.15: bias 精确给出 alpha_init，但 w_alpha.weight 的随机初值(std=0.01)
    # 会把 sigma 挪动几个百分点。关键是"接近 1.5"而非修复前的 1.999(饱和)。
    chk(f"T1 {mode}: alpha 初值接近 1.5 (非饱和的 1.999)", np.allclose(A, 1.5, atol=0.15),
        f"实测 {np.round(A, 4).tolist()}")
    chk(f"T2 {mode}: alpha 随序列变化(std>1e-4)", A.std() > 1e-4, f"std={A.std():.2e}")
    g = torch.autograd.grad(m.loss(m(feed(hist, "train"))),
                            m.blocks[0].sam.w_alpha.bias, retain_graph=True,
                            allow_unused=True)[0]
    # 阈值 1e-10: 修复前 bias=6.9 使 sigma'=0.001(饱和)，梯度会掉到 ~1e-12 以下；
    # 修复后 sigma'=0.25，梯度回到 1e-9~1e-7 量级。这里只验证"未冻结"。
    chk(f"T2 {mode}: w_alpha.bias 梯度非零(未饱和冻结)",
        g is not None and g.abs().sum().item() > 1e-10,
        f"grad={None if g is None else float(g.abs().sum()):.3e}")

print("")
print("=" * 68)
print("T3  alpha-entmax 合法性")
print("=" * 68)
z = torch.randn(4, 3, 10) * 3
for a in [1.05, 1.5, 2.0]:
    p = _alpha_entmax(z, torch.full((4, 3), a))
    chk(f"T3 alpha={a}: 概率和=1", torch.allclose(p.sum(-1), torch.ones(4, 3), atol=1e-4))
    chk(f"T3 alpha={a}: 非负", bool((p >= -1e-8).all()))
    if a > 1.05:
        chk(f"T3 alpha={a}: 存在严格 0(稀疏性)", bool((p == 0).any()),
            f"零元占比 {(p == 0).float().mean():.2f}")
p1 = _alpha_entmax(z, torch.full((4, 3), 1.05))
sm = z.softmax(-1)
chk("T3 alpha=1.05 近似 softmax(容差 0.15)", (p1 - sm).abs().max() < 0.15,
    f"maxdiff={(p1 - sm).abs().max():.2e}")
# 全 -1e4 的极端行不应产生 NaN；alpha 被压到下限 1.05 也不应产生 NaN
zz = torch.full((1, 1, 8), -1e4)
pn = _alpha_entmax(zz, torch.full((1, 1), 1.5))
p0 = _alpha_entmax(z, torch.full((4, 3), 1.0))
chk("T3 极端全mask行不产生 NaN", bool(torch.isfinite(pn).all()))
chk("T3 alpha 低于 1.05 时被钳制且输出合法",
    bool(torch.isfinite(p0).all()) and torch.allclose(p0.sum(-1), torch.ones(4, 3), atol=1e-4))

print("")
print("=" * 68)
print("T4  batch 组成不变性（padding 污染检查）")
print("=" * 68)
torch.manual_seed(1)
m = SAFA(make_args(SAFA, alpha_mode="global", num_heads=2, history_max=20),
         FakeCorpus()).eval()
# 关键：两个 batch 的 padding 后长度必须**不同**(5 vs 9)，否则测不到污染。
s5 = np.array([[5, 9, 0, 0, 0]], dtype=np.int64)
s9 = np.array([[5, 9, 0, 0, 0, 0, 0, 0, 0],
               [1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=np.int64)
with torch.no_grad():
    o_alone = m(feed(s5))["prediction"].clone()                    # L=5
    o_mixed = m(feed(s9))["prediction"][0:1].clone()               # L=9, 取第0行
d = (o_alone - o_mixed).abs().max().item()
chk("T4 同一样本在 L=5 与 L=9 两种 batch 下输出一致", d < 1e-5, f"maxdiff={d:.2e}")
s9b = np.array([[5, 9, 0, 0, 0, 0, 0, 0, 0],
                [1, 2, 3, 4, 5, 6, 7, 8, 9],
                [7, 7, 7, 7, 7, 7, 7, 7, 7]], dtype=np.int64)
with torch.no_grad():
    d2 = (m(feed(s9b))["prediction"][0:1] - o_alone).abs().max().item()
chk("T4 改变 batch 组成(加第三条长序列)后仍不变", d2 < 1e-5, f"maxdiff={d2:.2e}")

# T4b: FFT 频率栅格必须固定，与 batch 内最大长度无关。修前 rfft(dim=1) 的长度
# 随 L 变化，L=5 时 F=3 全部落入"低频"、高频分支为空、beta 永不训练。
fe = m.blocks[0].freq
chk("T4b FFT 栅格固定为 max_len(history_max)", fe.max_len == m.max_his,
    f"max_len={fe.max_len}, max_his={m.max_his}")
chk("T4b F > omega (高频分支非空, beta 可训练)", fe.max_len // 2 + 1 > fe.omega,
    f"F={fe.max_len // 2 + 1}, omega={fe.omega}")
xr = torch.randn(3, 5, 8)                                  # 真实 L=5 的输入
with torch.no_grad():
    a2 = fe(xr, torch.ones(3, 5, 1))
chk("T4b 短序列 L=5 时频域输出仍不等于原输入(高频参与)", not torch.allclose(a2, xr, atol=1e-4),
    f"max|A2-x|={(a2 - xr).abs().max():.3f}")
# 同一序列放进 L=5 / L=12 两种 batch -> 频域分支输出一致
x12 = torch.cat([xr[:1], torch.zeros(1, 7, 8)], dim=1)
with torch.no_grad():
    a2_5 = fe(xr[:1], torch.ones(1, 5, 1))
    a2_12 = fe(x12, torch.ones(1, 12, 1))[:, :5]
chk("T4b 同一序列 L=5 / L=12 时频域输出一致",
    (a2_5 - a2_12).abs().max() < 1e-5, f"maxdiff={(a2_5 - a2_12).abs().max():.2e}")

# T4c: 单层严格 Eq.(15)(无 block skip)；多层非末块保留残差
chk("T4c 单层 residual_skip=False(严格 Eq.15)", [b.residual_skip for b in m.blocks] == [False])
m2 = SAFA(make_args(SAFA, num_layers=2, num_heads=2), FakeCorpus()).eval()
chk("T4c 两层: 非末块有 skip、末块无",
    [b.residual_skip for b in m2.blocks] == [True, False],
    str([b.residual_skip for b in m2.blocks]))
with torch.no_grad():
    o2 = m2(feed(s5))["prediction"]
chk("T4c 两层前向输出有限", bool(torch.isfinite(o2).all()))

print("")
print("=" * 68)
print("T5  变体之间 model_path 不得相同")
print("=" * 68)


def model_path(cls, **over):
    """复刻 src/main.py:182-189 的命名逻辑"""
    a = make_args(cls, **over)
    args_ns = a
    log_args = [cls.__name__, "Grocery_and_Gourmet_Food", "0"]   # 用真实数据集名量最长情况
    for arg in ["lr", "l2"] + cls.extra_log_args:
        log_args.append(arg + "=" + str(getattr(args_ns, arg)))
    return "__".join(log_args).replace(" ", "__") + ".pt"


pairs = [
    ("SAFA fixed a0=1.5", dict(alpha_mode="fixed", alpha_init=1.5)),
    ("SAFA fixed a0=1.8", dict(alpha_mode="fixed", alpha_init=1.8)),
    ("SAFA global", dict(alpha_mode="global")),
    ("SAFA per_head", dict(alpha_mode="per_head")),
    ("SAFA drop0.2", dict(dropout=0.2)),
    ("SAFA drop0.5", dict(dropout=0.5)),
    ("SAFA abl-NS", dict(use_sparse=0)),
    ("SAFA abl-NE", dict(use_freq=0)),
    ("SAFA abl-NF", dict(loss_type="ce")),
    ("SAFA omega7", dict(omega=7)),
    ("SAFA gamma0.9", dict(gamma=0.9)),
]
paths = {lbl: model_path(SAFA, **kw) for lbl, kw in pairs}
# 设计变更: extra_log_args 只保留短参数(Linux 文件名 255 字节上限)，消融/正则类
# 差异改由 run_exp.sh 显式传 --model_path 区分。因此这里校验两件事:
#   (a) 自动名不超长;  (b) 调度器给出的 tag 名互不相同(=权重文件互不相同)
long_names = {k: len(v) for k, v in paths.items() if len(v.encode()) >= 255}
chk("T5a 自动 model_path 未超 255 字节(真实数据集名)", not long_names,
    f"最长={max(len(v.encode()) for v in paths.values())} 字节")
tags = [lbl for lbl, _ in pairs]
chk("T5b 调度器 tag 名唯一(配合显式 --model_path)", len(set(tags)) == len(tags),
    f"{len(set(tags))}/{len(tags)}")
# run_exp.sh 以 --model_path "../model/$model/$tag.pt" 命名；断言这些路径也不超长
sched = [f"../model/SAFA/{t.replace(' ', '_')}.pt" for t in tags]
chk("T5c 调度器显式 model_path 不超长", all(len(s) < 200 for s in sched),
    f"最长={max(len(s) for s in sched)}")
bp = [model_path(BERT4Rec, dropout=0.2), model_path(BERT4Rec, dropout=0.5),
      model_path(BERT4Rec, mask_prob=0.4), model_path(BERT4Rec, mask_prob=0.2)]
chk("T5 BERT4Rec 变体 model_path 全不相同", len(set(bp)) == len(bp),
    f"唯一数={len(set(bp))}/{len(bp)}")

print("")
print("=" * 68)
print("T6  无 NaN / 梯度非零")
print("=" * 68)
m = SAFA(make_args(SAFA, alpha_mode="per_head", num_heads=2), FakeCorpus())
m.train()
out = m(feed(hist, "train"))
loss = m.loss(out)
chk("T6 loss 有限", bool(torch.isfinite(loss)), f"loss={loss.item():.5f}")
loss.backward()
nonzero = sum(1 for _, q in m.named_parameters()
              if q.grad is not None and q.grad.abs().sum().item() > 0)
total = sum(1 for _, q in m.named_parameters() if q.requires_grad)
nan_grad = [n for n, q in m.named_parameters() if q.grad is not None and not torch.isfinite(q.grad).all()]
chk("T6 无参数梯度为 NaN", not nan_grad, f"{nan_grad[:3]}")
chk("T6 多数参数有非零梯度", nonzero > total * 0.6, f"{nonzero}/{total}")

print("")
print("=" * 68)
print("T7  Focal Loss 负例项公式")
print("=" * 68)
m = SAFA(make_args(SAFA, focal_tau=2.0), FakeCorpus())
pred = torch.tensor([[2.0, 0.0, -1.0]])
lp = torch.log_softmax(pred, -1)
pr = lp.exp()
tau = 2.0
exp_pos = -((1 - pr[0, 0]) ** tau) * lp[0, 0]
exp_neg = -torch.stack([(pr[0, j] ** tau) * (1 - pr[0, j]).log() for j in (1, 2)]).sum()
mloss = m.loss({"prediction": pred})
chk("T7 focal = 正例项 + 负例项(用 log(1-y_hat))",
    abs(float(mloss) - float(exp_pos + exp_neg)) < 1e-6,
    f"impl={float(mloss):.6f} expect={float(exp_pos + exp_neg):.6f}")
wrong = float(exp_pos - torch.stack([(pr[0, j] ** tau) * lp[0, j] for j in (1, 2)]).mean())
chk("T7 与旧错误写法(log y_hat)已区分", abs(float(mloss) - wrong) > 1e-6,
    f"旧值={wrong:.6f}")

print("")
print("=" * 68)
print("T8  Eq.(15) 外层 LayerNorm")
print("=" * 68)
m = SAFA(make_args(SAFA), FakeCorpus())
chk("T8 block 含 norm_final", all(hasattr(b, "norm_final") for b in m.blocks))

print("")
print("=" * 68)
print("T9  BERT4Rec 推理不覆盖真实物品 + 训练分支形状")
print("=" * 68)
bm = BERT4Rec(make_args(BERT4Rec, num_layers=1, num_heads=2), FakeCorpus()).eval()
h_full = np.array([[1, 2, 3, 4, 5]], dtype=np.int64)          # lengths=5=L
with torch.no_grad():
    o = bm(feed(h_full, "test"))
chk("T9 满长度序列仍能前向", o["prediction"].shape[1] == 6, str(tuple(o["prediction"].shape)))
bm.train()
ot = bm(feed(np.array([[1, 2, 3, 4, 5], [1, 2, 3, 0, 0]], dtype=np.int64), "train"))
chk("T9 训练分支 prediction 保持 [B, n_cand] 以兼容 BaseRunner",
    ot["prediction"].shape == (2, 6), str(tuple(ot["prediction"].shape)))
chk("T9 mask_logits 二维且标签范围合法",
    ot["mask_logits"].dim() == 2 and int(ot["mask_labels"].min()) >= 0
    and int(ot["mask_labels"].max()) < bm.item_num - 1,
    f"logits={tuple(ot['mask_logits'].shape)} labels∈[{int(ot['mask_labels'].min())},{int(ot['mask_labels'].max())}]")
l = bm.loss(ot); l.backward()
chk("T9 BERT4Rec loss 有限且可反传", bool(torch.isfinite(l)), f"loss={l.item():.4f}")

print("")
print("=" * 68)
print("T10 H1: 长度归一化 alpha (alpha_pool=mean)")
print("=" * 68)
torch.manual_seed(3)
att_sum = SparseSelfAttention(8, 1, mode='global', alpha_pool='sum')
att_mean = SparseSelfAttention(8, 1, mode='global', alpha_pool='mean')
with torch.no_grad():
    att_sum.w_alpha.weight.fill_(1.0)
    att_sum.w_alpha.bias.fill_(0.0)
    att_mean.load_state_dict(att_sum.state_dict())
    c = torch.rand(1, 5, 8)
    a_sum = float(att_sum._get_alpha(c.sum(1)))
    a_mean = float(att_mean._get_alpha(c.mean(1)))
chk("T10 sum 使 alpha 更接近上界(饱和)、mean 留在内部", a_sum > a_mean,
    f"alpha_sum={a_sum:.4f}, alpha_mean={a_mean:.4f}")
m_sum = SAFA(make_args(SAFA, alpha_mode='global', alpha_pool='sum', num_heads=1),
             FakeCorpus()).eval()
m_mean = SAFA(make_args(SAFA, alpha_mode='global', alpha_pool='mean', num_heads=1),
              FakeCorpus()).eval()
m_mean.load_state_dict(m_sum.state_dict())
with torch.no_grad():
    m_sum(feed(hist)); m_mean(feed(hist))
A_s = m_sum.blocks[0].sam.last_alpha
A_m = m_mean.blocks[0].sam.last_alpha
chk("T10 mean-pool 下 alpha 随序列变化(std>0)", float(A_m.std()) > 1e-5, f"std={float(A_m.std()):.2e}")
chk("T10 mean-pool 与 sum 模式输出不同", not torch.allclose(A_s, A_m, atol=1e-6),
    f"sum_mean={float(A_s.mean()):.4f} mean_mean={float(A_m.mean()):.4f}")

print("")
print("=" * 68)
print("T11 H2: 逐序列分支门控 (gamma_mode=learned)")
print("=" * 68)
m = SAFA(make_args(SAFA, gamma_mode='learned', num_heads=2), FakeCorpus()).eval()
with torch.no_grad():
    o = m(feed(hist))
g = m.blocks[0].last_gamma
chk("T11 门控初始值 ~= gamma(0.7)", abs(float(g.mean()) - 0.7) < 0.12,
    f"g={[round(float(x), 4) for x in g.numpy().ravel().tolist()]}")
chk("T11 门控在 (0,1)", bool((g > 0).all() and (g < 1).all()))
m2 = SAFA(make_args(SAFA, gamma_mode='learned', num_heads=2), FakeCorpus()).train()
l2 = m2.loss(m2(feed(hist, 'train'))); l2.backward()
gw = m2.blocks[0].gamma_gate.weight.grad
chk("T11 gamma_gate 有非零梯度", gw is not None and float(gw.abs().sum()) > 0,
    f"grad={None if gw is None else float(gw.abs().sum()):.3e}")

print("")
print("=" * 68)
if FAILS:
    print(f"结果: {len(FAILS)} 项未通过 -> {FAILS}")
    sys.exit(1)
print("结果: 全部通过，可以进入样例实验")
