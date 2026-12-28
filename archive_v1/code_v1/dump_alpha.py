#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""dump_alpha.py —— 从已训练好的 SAFA checkpoint 里提取学到的 alpha 分布

用途: 验证创新点 P1（per-head 可学习 alpha）是否真的让不同注意力头学到了
      不同的稀疏度；并给出 global 模式下 alpha 随序列变化的分布。

用法:
    python dump_alpha.py <log_file> [--phase perhead|global]
说明:
    从 ReChorus 日志头部回读全部超参 -> 重建模型 -> 载入对应 .pt 权重 ->
    在 test 集上前向，收集每个 block/head 的 alpha。
"""
import os
import re
import sys
import argparse as ap

import numpy as np
import torch

RC = "/home/mdmeng/safa-rec/ReChorus"
SRC = os.path.join(RC, "src")
sys.path.insert(0, SRC)

ARG_PAT = re.compile(r"^\s*(\S+)\s*\|\s*(.+?)\s*$")


def args_from_log(path):
    """ReChorus 会把所有参数以 'name | value' 的形式打在日志开头"""
    kv = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i > 120:
                break
            m = ARG_PAT.match(line.rstrip())
            if m and not line.startswith("="):
                kv[m.group(1)] = m.group(2).strip()
    return kv


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    log_file = sys.argv[1]
    kv = args_from_log(log_file)
    if not kv:
        print("[err] 未能从日志解析出参数")
        sys.exit(1)

    parser = ap.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='0')
    parser = __import__('helpers').BaseReader.BaseReader.parse_data_args(parser)
    parser = __import__('models').BaseModel.BaseModel.parse_model_args(parser)
    for k, v in kv.items():
        # 用日志里记录的取值覆盖默认值
        try:
            val = eval(v) if (v.startswith('[') or v.isdigit() or
                              re.match(r'^-?\d+\.?\d*(e-?\d+)?$', v)) else v
        except Exception:
            val = v
        sys.argv += [f'--{k}', str(val)]
    sys.argv += ['--path', os.path.join(RC, 'data') + '/', '--gpu', '0', '--train', '0']
    args, _ = parser.parse_known_args()
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    import pickle
    ds = args.dataset
    reader_pkl = os.path.join(RC, 'data', ds, 'SeqReader.pkl')
    corpus = pickle.load(open(reader_pkl, 'rb'))

    from models.sequential.SAFA import SAFA
    model = SAFA(args, corpus).to(args.device)

    # 定位权重文件
    mp = kv.get('model_path', '')
    if not mp or not os.path.exists(mp):
        cands = []
        for root, _, files in os.walk(os.path.join(RC, 'model', 'SAFA')):
            for fn in files:
                if fn.endswith('.pt'):
                    cands.append(os.path.join(root, fn))
        print(f"[info] 候选权重 {len(cands)} 个")
        # 用 dataset + seed + 关键超参匹配
        key = f"{ds}__{kv.get('random_seed', '0')}"
        hit = [c for c in cands if key in os.path.basename(c)]
        if not hit:
            print("[err] 找不到匹配的 .pt；已有:", [os.path.basename(c) for c in cands][:10])
            sys.exit(1)
        mp = hit[0]
    model.load_state_dict(torch.load(mp, map_location=args.device))
    model.eval()
    print(f"[info] loaded {mp}")
    print(f"[info] alpha_mode = {args.alpha_mode}, num_heads = {args.num_heads}")

    data = model.Dataset(model, corpus, 'test')
    data.prepare()
    from torch.utils.data import DataLoader
    dl = DataLoader(data, batch_size=256, shuffle=False, collate_fn=data.collate_batch)

    alphas = []
    from utils import utils
    with torch.no_grad():
        for b in dl:
            b = utils.batch_to_gpu(b, args.device)
            model(b)
            for blk in model.blocks:
                if hasattr(blk, 'sam') and hasattr(blk.sam, 'last_alpha'):
                    alphas.append(blk.sam.last_alpha.cpu().numpy())
            if len(alphas) > 40:
                break
    A = np.concatenate(alphas, axis=0)          # [n_samples, H]
    print(f"[result] alpha 形状 {A.shape}  范围 [{A.min():.4f}, {A.max():.4f}]")
    print(f"[result] 各 head 均值: {np.round(A.mean(axis=0), 4).tolist()}")
    print(f"[result] 各 head 标准差: {np.round(A.std(axis=0), 4).tolist()}")
    print(f"[result] head 间离散度(跨head标准差): {A.mean(axis=0).std():.4f}")
    np.save(os.path.join(RC, 'log', f'alpha_dist_{args.alpha_mode}.npy'), A)
    print(f"[saved] {RC}/log/alpha_dist_{args.alpha_mode}.npy")


if __name__ == "__main__":
    main()
