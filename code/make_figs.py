#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""make_figs.py —— 由 results/*.json 生成报告用图

用法: python make_figs.py <results_dir> <fig_dir>
"""
import os
import sys
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

KEYS = ["NDCG@5", "NDCG@10", "NDCG@20", "HR@5", "HR@10", "HR@20"]
DS_LABEL = {"Grocery_and_Gourmet_Food": "Amazon-Grocery", "ML_1MTOPK": "ML-1M"}


def load(rd, name):
    p = os.path.join(rd, name + ".json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fig_main(rows, out):
    """主对比：每个数据集一张分组柱状图（NDCG@10 与 HR@10）"""
    datasets = sorted({r["dataset"] for r in rows})
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4))
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        sub = [r for r in rows if r["dataset"] == ds]
        sub.sort(key=lambda r: (-r.get("NDCG@10", 0)))
        names = [r["tag"] for r in sub]
        x = range(len(sub))
        nd = [r.get("NDCG@10", 0) for r in sub]
        hr = [r.get("HR@10", 0) for r in sub]
        ns = [r.get("NDCG@10_std", 0) for r in sub]
        ax.bar([i - 0.2 for i in x], nd, width=0.38, yerr=ns, capsize=3, label="NDCG@10")
        ax.bar([i + 0.2 for i in x], hr, width=0.38, label="HR@10")
        ax.set_xticks(list(x))
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
        ax.set_title(DS_LABEL.get(ds, ds))
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(nd):
            ax.text(i - 0.2, v + 0.005, f"{v:.3f}", ha="center", fontsize=7)
    fig.suptitle("Main comparison: SAFA vs baselines")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_main.png"), dpi=150)
    plt.close(fig)
    print("  fig_main.png")


def fig_ablation(rows, out):
    """消融：相对完整版的变化百分比"""
    for ds in sorted({r["dataset"] for r in rows}):
        sub = [r for r in rows if r["dataset"] == ds]
        base = next((r for r in sub if r["tag"] in ("SAFA-full", "abl-full")), None)
        if not base:
            continue
        names, deltas = [], []
        for r in sub:
            if r["tag"] in ("SAFA-full", "abl-full"):
                continue
            if "NDCG@10" in r and base.get("NDCG@10"):
                names.append(r["tag"].replace("abl-", ""))
                deltas.append(100 * (r["NDCG@10"] - base["NDCG@10"]) / base["NDCG@10"])
        if not names:
            continue
        fig, ax = plt.subplots(figsize=(6, 3.6))
        colors = ["#c0392b" if d < 0 else "#27ae60" for d in deltas]
        ax.bar(names, deltas, color=colors)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("NDCG@10 change vs SAFA-full (%)")
        ax.set_title(f"Ablation on {DS_LABEL.get(ds, ds)}")
        for i, d in enumerate(deltas):
            ax.text(i, d + (0.4 if d >= 0 else -1.2), f"{d:+.1f}%", ha="center", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_ablation_{ds}.png"), dpi=150)
        plt.close(fig)
        print(f"  fig_ablation_{ds}.png")


def fig_innov(rows, out):
    # v2 的 2x2 因子: alpha-global(SAFA 主表)/ctrl-fixed/innov-H1/innov-H2/innov-H3
    # 只用 Grocery 的 3-seed 结果（ML-1M 仅 seed0 部分，见 results/innovation.md 的表）
    groc = [r for r in rows if r["dataset"] == "Grocery_and_Gourmet_Food"]
    order = ["alpha-global", "ctrl-fixed", "innov-H1", "innov-H2", "innov-H3"]
    labels = ["SAFA\n(sum,fixed)", "fixed a=1.5", "H1\n(mean a)", "H2\n(learned g)", "H3\n(mean+learned)"]
    sub = {r["tag"]: r for r in groc}
    tags = [t for t in order if t in sub]
    idx = [order.index(t) for t in tags]
    vals = [sub[t]["NDCG@10"] for t in tags]
    errs = [sub[t].get("NDCG@10_std", 0) for t in tags]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(idx, vals, yerr=errs, capsize=3, width=0.6)
    for x, v in zip(idx, vals):
        ax.text(x, v + 0.0015, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.32, 0.36)
    ax.set_title("Innovation variants on Grocery (3 seeds)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_innovation.png"), dpi=150)
    plt.close(fig)
    print("  fig_innovation.png")


def fig_sens(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, prefix, label in [(axes[0], "sens-gamma", "gamma (SAM branch weight)"),
                              (axes[1], "sens-omega", "omega (low-freq cut-off)")]:
        sub = sorted([r for r in rows if r["tag"].startswith(prefix)],
                     key=lambda r: r["tag"])
        if not sub:
            continue
        names = [r["tag"].replace(prefix, "") for r in sub]
        ax.plot(range(len(sub)), [r.get("NDCG@10", 0) for r in sub], "o-", label="NDCG@10")
        ax.plot(range(len(sub)), [r.get("HR@10", 0) for r in sub], "s--", label="HR@10")
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(names)
        ax.set_xlabel(label)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Hyper-parameter sensitivity")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_sensitivity.png"), dpi=150)
    plt.close(fig)
    print("  fig_sensitivity.png")


def main():
    rd = sys.argv[1] if len(sys.argv) > 1 else "results"
    out = sys.argv[2] if len(sys.argv) > 2 else "figures"
    os.makedirs(out, exist_ok=True)
    for name, fn in [("main", fig_main), ("ablation", fig_ablation),
                     ("innovation", fig_innov), ("sensitivity", fig_sens)]:
        rows = load(rd, name)
        if rows:
            fn(rows, out)
        else:
            print(f"[skip] {name}: no data")
    print("DONE ->", out)


if __name__ == "__main__":
    main()
