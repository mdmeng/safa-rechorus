# SAFA 复现 @ ReChorus —— 机器学习理论期末大作业

> 论文：**SAFA: Sequential Recommendation With Adaptive Sparse Attention and Frequency-Aware Encoding**
> （Cao et al., *IEEE TKDE* 2026, 38(7):4627–4640, DOI 10.1109/TKDE.2026.3686613）
> 框架：[ReChorus 2.0](https://github.com/THUwangcy/ReChorus)　组员：朱海平（24334176）
> 本仓库地址：**https://github.com/mdmeng/safa-rechorus**

**详细的使用说明、复现步骤、参数与结果都在 [`code/README.md`](code/README.md)**，本文件只做导览。

## 目录结构

```
.
├── README.md              # 本文件（导览）
├── code/                  # ★ 提交代码（SAFA.py 为核心复现）
│   ├── SAFA.py            #   SAFA 复现（含全部消融/创新开关，默认=论文配置）
│   ├── SAFA_CL.py         #   CL-SAFA 实验子类（未采纳）
│   ├── selfcheck.py       #   11 组断言自检 T1–T11
│   ├── run_exp_v2.sh      #   实验调度器（WSL/Linux；RC/VENV 环境变量可覆盖路径）
│   ├── parse_results.py   #   日志 -> 结果表（md/csv/json）
│   ├── make_figs.py       #   结果图
│   ├── probe_alpha_v2.py  #   α/门控诊断
│   └── README.md          #   完整说明（环境/数据/运行/参数/结果/偏离记录）
├── results/               # v2 结果表（main/ablation/innovation/sensitivity + α 诊断）
├── figures/               # 4 张报告用图（PNG）
├── logs/                  # 81 个 v2 完成 run 的训练日志 + .hash/.rc（可复算核对）
├── notes/                 # 设计文档、复现记录、结果汇总、创新评估、可复算性说明
├── archive_v1/            # v1 旧协议结果/日志/代码（不参与 v2 结论）
└── _ref/                  # ReChorus 参考源码片段与数据预处理脚本（仅供参考）
```

## 快速上手

```bash
# 环境（WSL2/Linux + Python 3.10）
python3.10 -m venv --system-site-packages ~/safa-rec/venv
~/safa-rec/venv/bin/pip install -r requirements.txt

# 复现主实验（需先按 code/README.md §4–§6 准备 ReChorus 与数据）
cd code
bash run_exp_v2.sh v2main 4        # 主对比：3 模型 × 2 数据集 × 3 seed
python selfcheck.py <ReChorus>/src # 11 组自检
```

## 报告

实验报告见仓库随附 `SAFA_复现报告.docx`（或课程平台提交版）。
核心结论：Grocery 上 SAFA 优于框架原生 SASRec/TiSASRec（NDCG@10 +6.2%）；
ML-1M 上略落后；消融显示频域编码是主要贡献（−10.1%）；7 项创新尝试均未超过基线，记录为负结果。
