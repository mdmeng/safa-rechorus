#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""probe_alpha_v2.py —— 读取 v2 训练日志与 checkpoint，做 H1/H2 的机制诊断。

用法:
    python probe_alpha_v2.py <log_file.txt> [--max_batches 40]
输出:
    终端打印 + results/alpha_diag_<名称>.json
    内容: 每个 block 的 w_alpha 权重范数/bias、α 的均值/方差/分位数、
          按序列长度分桶的 α 均值、α 与长度的相关系数；
          若 gamma_mode=learned: gamma_gate 的权重范数/bias、g 的分布与分桶。

依赖: 日志第一屏的 "参数 | 值" 表 + model/SAFA/<name>.pt + data/<ds>/SeqReader.pkl
"""
import os
import re
import sys
import json
import pickle
import argparse

import numpy as np
import torch

RC = __import__("os").path.expanduser("~/safa-rec/ReChorus")
SRC = os.path.join(RC, "src")
sys.path.insert(0, SRC)

from models.sequential.SAFA import SAFA            # noqa: E402
from utils import utils                            # noqa: E402
from torch.utils.data import DataLoader            # noqa: E402
from helpers.BaseReader import BaseReader          # noqa: E402
from helpers.BaseRunner import BaseRunner          # noqa: E402

MAXB = 40
ARGP = argparse.ArgumentParser()
ARGP.add_argument("log", type=str)
ARGP.add_argument("--max_batches", type=int, default=MAXB)
ARGP.add_argument("--out", type=str, default=__import__("os").path.expanduser("~/safa-rec/results"))
NS = ARGP.parse_args()


def parse_log_args(path):
    kv = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "|" not in line:
                continue
            parts = line.rstrip("\n").split("|")
            if len(parts) != 2:
                continue
            k, v = parts[0].strip(), parts[1].strip()
            if not k or " " in k or k == "Arguments":
                continue
            kv[k] = v
    return kv


def conv(v):
    try:
        return int(v)
    except Exception:
        pass
    try:
        return float(v)
    except Exception:
        pass
    return v


def main():
    log_path = NS.log
    base = os.path.basename(log_path)[:-4]
    parts = base.split("__")
    ds = parts[1] if len(parts) > 1 else None
    kv = parse_log_args(log_path)

    p = argparse.ArgumentParser()
    p = BaseReader.parse_data_args(p)
    p = BaseRunner.parse_runner_args(p)
    p = SAFA.parse_model_args(p)
    args = p.parse_args([])
    for k, v in kv.items():
        if hasattr(args, k) and isinstance(v, (int, float)) and k not in ("dataset",):
            setattr(args, k, conv(v))
        elif hasattr(args, k) and isinstance(v, str):
            cur = getattr(args, k)
            if isinstance(cur, str):
                setattr(args, k, v)
            elif isinstance(cur, (int, float)):
                setattr(args, k, conv(v))
    args.dataset = ds
    args.path = RC + "/data/"
    args.sep = "\t"
    args.data_appendix = ""
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.buffer = 1
    args.verbose = 20
    args.model_path = ""
    args.random_seed = int(kv.get("random_seed", 0))

    corpus = pickle.load(open(os.path.join(RC, "data", ds, "SeqReader.pkl"), "rb"))
    model = SAFA(args, corpus).to(args.device)
    ckpt = os.path.join(RC, "model", "SAFA", base + ".pt")
    sd = torch.load(ckpt, map_location=args.device)
    model.load_state_dict(sd, strict=False)
    model.eval()

    print(f"[probe] {base}")
    print(f"  cfg: alpha_mode={args.alpha_mode} alpha_pool={args.alpha_pool} "
          f"gamma_mode={args.gamma_mode} gamma={args.gamma} omega={args.omega}")
    rep = {"name": base, "dataset": ds,
           "config": {k: kv.get(k) for k in ("alpha_mode", "alpha_pool", "alpha_init",
                                              "gamma_mode", "gamma", "omega", "num_neg",
                                              "num_heads", "num_layers", "lr", "dropout")},
           "blocks": []}

    for bi, blk in enumerate(model.blocks):
        sam = getattr(blk, "sam", None)
        if sam is None:
            continue
        rec = {"block": bi}
        if hasattr(sam, "w_alpha"):
            w = sam.w_alpha.weight.detach().cpu()
            b = sam.w_alpha.bias.detach().cpu()
            rec["w_alpha_weight_norm"] = float(w.norm())
            rec["w_alpha_bias"] = [float(x) for x in b.ravel()]
            print(f"  block{bi} w_alpha: ||W||={float(w.norm()):.4f} bias={rec['w_alpha_bias']}")
        if hasattr(blk, "gamma_gate"):
            gw = blk.gamma_gate.weight.detach().cpu()
            gb = blk.gamma_gate.bias.detach().cpu()
            rec["gamma_gate_weight_norm"] = float(gw.norm())
            rec["gamma_gate_bias"] = float(gb.ravel()[0])
            print(f"  block{bi} gamma_gate: ||w||={float(gw.norm()):.4f} bias={float(gb.ravel()[0]):.4f}")
        rep["blocks"].append(rec)

    data = model.Dataset(model, corpus, "test")
    data.prepare()
    dl = DataLoader(data, batch_size=256, shuffle=False, collate_fn=data.collate_batch)
    alphas, gammas, lens = [], [], []
    with torch.no_grad():
        for i, b in enumerate(dl):
            b = utils.batch_to_gpu(b, args.device)
            model(b)
            ln = b["lengths"].detach().cpu().numpy()
            lens.append(ln)
            for blk in model.blocks:
                sam = getattr(blk, "sam", None)
                if sam is not None and hasattr(sam, "last_alpha"):
                    alphas.append(sam.last_alpha.cpu().numpy())
                if hasattr(blk, "last_gamma"):
                    gammas.append(blk.last_gamma.cpu().numpy().reshape(-1))
            if i + 1 >= NS.max_batches:
                break

    lens = np.concatenate(lens).astype(float)
    A = np.concatenate(alphas, axis=0)          # [N, H]
    print(f"  test 样本数 {len(lens)} | alpha shape {A.shape} mean={A.mean():.4f} std={A.std():.4f} "
          f"min={A.min():.4f} max={A.max():.4f}")
    print(f"  per-head mean: {np.round(A.mean(0), 4).tolist()} std: {np.round(A.std(0), 4).tolist()}")
    rep["n_samples"] = int(len(lens))
    rep["alpha"] = {"mean": float(A.mean()), "std": float(A.std()),
                    "min": float(A.min()), "max": float(A.max()),
                    "per_head_mean": np.round(A.mean(0), 4).tolist(),
                    "per_head_std": np.round(A.std(0), 4).tolist(),
                    "corr_len": float(np.corrcoef(A.mean(1), lens)[0, 1]) if A.shape[0] > 2 else None}
    # by length buckets
    edges = [1, 5, 10, 15, 21]
    buckets = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (lens >= lo) & (lens < hi)
        if m.sum() == 0:
            continue
        buckets.append({"lo": lo, "hi": hi - 1, "n": int(m.sum()),
                        "alpha_mean": float(A[m].mean()), "alpha_std": float(A[m].std())})
    rep["alpha_by_length"] = buckets
    print("  alpha by length:", [(b["lo"], b["hi"], round(b["alpha_mean"], 4), b["n"]) for b in buckets])
    if gammas:
        G = np.concatenate(gammas)
        print(f"  gamma(g) mean={G.mean():.4f} std={G.std():.4f} min={G.min():.4f} max={G.max():.4f} "
              f"corr_len={np.corrcoef(G, lens)[0,1]:.3f}")
        gb = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (lens >= lo) & (lens < hi)
            if m.sum() == 0:
                continue
            gb.append({"lo": lo, "hi": hi - 1, "n": int(m.sum()),
                       "g_mean": float(G[m].mean()), "g_std": float(G[m].std())})
        rep["gamma"] = {"mean": float(G.mean()), "std": float(G.std()),
                        "min": float(G.min()), "max": float(G.max()),
                        "corr_len": float(np.corrcoef(G, lens)[0, 1])}
        rep["gamma_by_length"] = gb
        print("  g by length:", [(b["lo"], b["hi"], round(b["g_mean"], 4), b["n"]) for b in gb])

    os.makedirs(NS.out, exist_ok=True)
    op = os.path.join(NS.out, f"alpha_diag_{base}.json")
    json.dump(rep, open(op, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("  saved ->", op)


if __name__ == "__main__":
    main()
