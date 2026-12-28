#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""parse_results.py —— 从 ReChorus 日志中提取结果，生成报告用表格

用法:
    python parse_results.py <log_dir> <out_dir>
产出:
    results/main.csv / results/main.md          主对比表（含 mean±std）
    results/ablation.csv / .md                  消融表
    results/innovation.csv / .md                创新点表
    results/sensitivity.csv / .md               超参敏感性表
    results/summary.json                        机器可读汇总
"""
import os
import re
import sys
import json
import glob
import statistics as st

PAT = re.compile(r"Test After Training:\s*\((.*?)\)")
KV = re.compile(r"(HR|NDCG)@(\d+):([0-9.]+)")
BEST_PAT = re.compile(r"Best Iter\(dev\)=\s*(\d+)")
EPOCH_PAT = re.compile(r"Epoch\s+(\d+)\s+loss=([0-9.naN-]+)\s*\[([0-9. ]+) s\]")


def parse_log(path):
    """返回 {'test': {...}, 'dev': {...}, 'best_epoch': int, 'epochs': int, 'sec_per_epoch': float}"""
    with open(path, encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    out = {"test": {}, "dev": {}, "best_epoch": None, "epochs": 0, "sec": []}
    m = PAT.search(txt)
    if m:
        out["test"] = {f"{a}@{b}": float(c) for a, b, c in KV.findall(m.group(1))}
    m2 = re.search(r"Dev  After Training:\s*\((.*?)\)", txt)
    if m2:
        out["dev"] = {f"{a}@{b}": float(c) for a, b, c in KV.findall(m2.group(1))}
    m3 = BEST_PAT.search(txt)
    if m3:
        out["best_epoch"] = int(m3.group(1))
    ep = EPOCH_PAT.findall(txt)
    out["epochs"] = len(ep)
    out["sec"] = [float(x[2]) for x in ep if x[2].strip()]
    return out


MAIN_TAGS = {"SASRec", "BERT4Rec", "SAFA", "TiSASRec"}


def classify(name):
    """按日志文件名前缀归类；tune/t2/t3 等调参轮次进 'other'，不污染主表"""
    tag = name.split("__")[0]
    if tag.startswith("abl-"):
        return "ablation", tag
    if tag.startswith(("alpha-", "innov-", "ctrl-")):
        return "innovation", tag
    if tag.startswith("sens-"):
        return "sensitivity", tag
    if tag in MAIN_TAGS:
        return "main", tag
    return "other", tag


def agg(rows, keys):
    """按 (tag, dataset) 聚合多个 seed -> mean±std"""
    groups = {}
    for r in rows:
        groups.setdefault((r["tag"], r["dataset"]), []).append(r)
    out = []
    for (tag, ds), g in sorted(groups.items()):
        rec = {"tag": tag, "dataset": ds, "n_seed": len(g)}
        for k in keys:
            vals = [x["test"].get(k) for x in g if x["test"].get(k) is not None]
            if not vals:
                continue
            rec[k] = st.mean(vals)
            rec[k + "_std"] = st.stdev(vals) if len(vals) > 1 else 0.0
        eps = [x["epochs"] for x in g if x["epochs"]]
        rec["epochs"] = int(st.mean(eps)) if eps else 0
        secs = [s for x in g for s in x["sec"]]
        rec["sec_per_epoch"] = round(st.mean(secs), 2) if secs else 0
        out.append(rec)
    return out


def to_md(rows, keys, title, ds_order):
    lines = [f"### {title}", ""]
    hdr = ["模型/变体"] + [f"{k}" for k in keys] + ["epochs"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "---|" * len(hdr))
    for ds in ds_order:
        sub = [r for r in rows if r["dataset"] == ds]
        if not sub:
            continue
        lines.append(f"| **{ds}** | " + " | ".join([""] * (len(hdr) - 1)) + " |")
        for r in sub:
            cells = [r["tag"]]
            for k in keys:
                if k in r:
                    s = f"{r[k]:.4f}"
                    if r.get("n_seed", 1) > 1:
                        s += f"±{r[k + '_std']:.4f}"
                    cells.append(s)
                else:
                    cells.append("-")
            cells.append(str(r.get("epochs", "")))
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    log_dir = sys.argv[1] if len(sys.argv) > 1 else __import__("os").path.expanduser("~/safa-rec/ReChorus/log")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
    os.makedirs(out_dir, exist_ok=True)

    buckets = {"main": [], "ablation": [], "innovation": [], "sensitivity": [],
               "other": []}
    for p in sorted(glob.glob(os.path.join(log_dir, "*.txt"))):
        name = os.path.basename(p)[:-4]
        if "__" not in name:
            continue
        kind, tag = classify(name)
        ds = name.split("__")[1] if len(name.split("__")) > 1 else "?"
        r = parse_log(p)
        if not r["test"]:
            continue
        r["tag"], r["dataset"], r["file"] = tag, ds, os.path.basename(p)
        buckets[kind].append(r)

    keys = ["NDCG@5", "NDCG@10", "NDCG@20", "HR@5", "HR@10", "HR@20"]
    ds_order = ["Grocery_and_Gourmet_Food", "ML_1MTOPK"]
    summary = {}

    # 主实验聚合结果，供消融/创新点表复用 SAFA 的 global/full 行
    main_agg = agg(buckets["main"], keys) if buckets["main"] else []
    safa_ref = [dict(r, tag="SAFA-full") for r in main_agg if r["tag"] == "SAFA"]

    for kind, title in [("main", "主对比实验"), ("ablation", "消融实验"),
                        ("innovation", "创新点对比 (alpha/gamma 参数化)"),
                        ("sensitivity", "超参敏感性")]:
        rows = buckets[kind]
        if kind == "ablation":
            a = agg(rows, keys) + safa_ref
        elif kind == "innovation":
            a = [dict(r, tag="alpha-global") for r in safa_ref] + agg(rows, keys)
        elif kind == "sensitivity":
            a = agg(rows, keys)
            # γ=0.1(ω=3) 与 ω=3(γ=0.1) 就是主配置本身，由 v2main 的 SAFA 跑出
            # 3 seeds（run_exp_v2.sh 的 v2sens 不再重复跑）→ 从主表把这两个点补回
            gro = [r for r in main_agg if r["tag"] == "SAFA"
                   and r["dataset"] == "Grocery_and_Gourmet_Food"]
            if gro:
                b = gro[0]
                a = sorted(a + [dict(b, tag="sens-gamma0.1"),
                                dict(b, tag="sens-omega3")],
                           key=lambda r: r["tag"])
        else:
            a = agg(rows, keys)
        if not a:
            print(f"[warn] {kind}: 无结果")
            continue
        summary[kind] = a
        with open(os.path.join(out_dir, f"{kind}.json"), "w", encoding="utf-8") as f:
            json.dump(a, f, ensure_ascii=False, indent=2)
        # csv
        import csv as _csv
        cols = ["tag", "dataset", "n_seed", "epochs", "sec_per_epoch"] + \
               [k for kk in keys for k in (kk, kk + "_std")]
        with open(os.path.join(out_dir, f"{kind}.csv"), "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in a:
                w.writerow(r)
        with open(os.path.join(out_dir, f"{kind}.md"), "w", encoding="utf-8") as f:
            f.write(to_md(a, keys, title, ds_order))
        print(f"[ok] {kind}: {len(rows)} runs -> {len(a)} aggregated rows")

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("DONE ->", out_dir)


if __name__ == "__main__":
    main()
