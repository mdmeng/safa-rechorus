#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""probe_alpha.py —— 加载已训练 SAFA 权重，查看学到的 alpha 分布与 w_alpha 参数

用法: python probe_alpha.py <run_name> <dataset> <alpha_mode>
  run_name: e.g. SAFA 或 alpha-perhead
"""
import sys
import pickle
import argparse

import numpy as np
import torch

SRC = "/home/mdmeng/safa-rec/ReChorus/src"
sys.path.insert(0, SRC)
from models.sequential.SAFA import SAFA          # noqa: E402
from utils import utils                          # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "SAFA"
DS = sys.argv[2] if len(sys.argv) > 2 else "Grocery_and_Gourmet_Food"
MODE = sys.argv[3] if len(sys.argv) > 3 else "global"

class A: pass
a = A()
a.model_name, a.model_mode = "SAFA", ""
a.dataset, a.path = DS, "/home/mdmeng/safa-rec/ReChorus/data/"
a.sep, a.data_appendix = "\t", ""
a.random_seed, a.gpu = 0, "0"
a.load, a.train, a.verbose = 0, 0, 20
a.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
a.buffer, a.model_path = 1, ""
a.emb_size, a.num_layers, a.num_heads = 64, 1, 2
a.omega, a.gamma = 5, 0.7
a.alpha_mode, a.alpha_init = MODE, 1.5
a.focal_tau, a.loss_type = 6.0, "focal"
a.use_sparse, a.use_freq, a.use_freq_emb, a.use_pos_emb = 1, 1, 1, 1
a.n_freq_bucket, a.beta_mode, a.attn_dropout = 64, "scalar", 0.0
a.history_max, a.num_neg, a.dropout, a.test_all = 20, 99, 0.5, 0

corpus = pickle.load(open(a.path + DS + "/SeqReader.pkl", "rb"))
model = SAFA(a, corpus).to(a.device)
ckpt = f"/home/mdmeng/safa-rec/ReChorus/model/SAFA/{RUN}__{DS}__seed0.pt"
sd = torch.load(ckpt, map_location=a.device)
missing, unexpected = model.load_state_dict(sd, strict=False)
print(f"[load] {ckpt}")
print(f"        missing={len(missing)} unexpected={len(unexpected)}")
model.eval()

for i, blk in enumerate(model.blocks):
    sam = getattr(blk, "sam", None)
    if sam is None:
        continue
    if hasattr(sam, "w_alpha"):
        w = sam.w_alpha.weight.detach().cpu()
        b = sam.w_alpha.bias.detach().cpu()
        print(f"block{i}: w_alpha.weight norm={w.norm():.4f}  bias={b.tolist()}")
        # 粗略：若 c_bar 量级 ~ N(0, x)，sigmoid 的输入 = W c_bar + b
    else:
        print(f"block{i}: fixed alpha = {float(sam.fixed_alpha):.4f}")

data = model.Dataset(model, corpus, "test")
data.prepare()
from torch.utils.data import DataLoader
dl = DataLoader(data, batch_size=256, shuffle=False, collate_fn=data.collate_batch)
vals = []
with torch.no_grad():
    for bi, b in enumerate(dl):
        b = utils.batch_to_gpu(b, a.device)
        model(b)
        for blk in model.blocks:
            sam = getattr(blk, "sam", None)
            if sam is not None and hasattr(sam, "last_alpha"):
                vals.append(sam.last_alpha.cpu().numpy())
        if bi >= 15:
            break
A_ = np.concatenate(vals, axis=0)
print(f"[alpha] n={A_.shape[0]}  shape={A_.shape}")
print(f"        mean per head: {np.round(A_.mean(0), 4).tolist()}")
print(f"        std  per head: {np.round(A_.std(0), 4).tolist()}")
print(f"        min/max: {A_.min():.4f} / {A_.max():.4f}")
