# SAFA @ ReChorus —— 机器学习理论课期末大作业

> 仓库地址：**https://github.com/mdmeng/safa-rechorus**

> 论文复现：**SAFA: Sequential Recommendation With Adaptive Sparse Attention and Frequency-Aware Encoding**
> Weibin Cao et al., *IEEE Transactions on Knowledge and Data Engineering*, 2026, vol.38, no.7, pp.4627-4640.
> DOI: [10.1109/TKDE.2026.3686613](https://doi.org/10.1109/TKDE.2026.3686613)

框架：[ReChorus 2.0](https://github.com/THUwangcy/ReChorus)（软件学报 2022）

---

## 1. 这个仓库做了什么（v2 最终）

1. 在 ReChorus 2.0 中**从零实现 SAFA**（论文未提供官方开源代码）：自适应稀疏注意力（α-entmax）、
   频率感知编码、Focal Loss，以及 v2 新增的两个可切换改动（H1 长度归一化 α、H2 逐序列分支门控）。
2. 基线用**框架原生** SASRec、TiSASRec。v1 曾自补 `BERT4Rec.py`（不在框架内）；v2 已从主表移除，
   该文件存放于 archive_v1/code_v1/，不参与 v2。
3. 在 **2 个数据集**上做对比：`Grocery_and_Gourmet_Food` 为框架内置；`ML_1MTOPK` 按框架自带的
   `MovieLens_1M` notebook 逻辑从 ml-1m 派生（rating≥4、5-core、按 day 80/10/10；用户已确认可用）。
4. **所有模型统一 `num_neg=99`**；主对比 = 3 模型 × 2 数据集 × 3 seed；
   Grocery 上另做 3 seed 的消融 / 创新点 / 敏感性；ML-1M 的消融后补了 seed0 的 5 个变体，
   其中 NE、NP 有 3 seed 结果（NS/NF/NN 为 seed0 单点），ML-1M 的敏感性未做。
5. 创新点尝试 H1/H2/H3（长度归一化 α / 逐序列 γ 门控 / 组合），Grocery 3 seed 下**均未超过 SAFA**
   → 降级为“分析型贡献”：α 的长度依赖诊断 + focal 退化分析 + 负结果。

## 2. 目录结构

```
code/
├── SAFA.py            # 核心复现（含 v2 的 --alpha_pool / --gamma_mode 与实验开关）
├── SAFA_CL.py         # CL-SAFA（DuoRec 式对比正则，未采纳）
├── selfcheck.py       # 11 组断言自检 T1–T11（v2 加 T10/T11）
├── run_exp_v2.sh      # v2 实验调度器（v2main/v2innov/v2abl/v2sens/v2abl_ml1m_*；WSL/Linux）
├── parse_results.py   # 日志 -> CSV / Markdown（std 为样本标准差 ddof=1）
├── make_figs.py       # 结果图
├── probe_alpha_v2.py  # v2：α 均值/方差/按长度分桶 + 门控 g 诊断
└── README.md          # 本文件

（v1 阶段文件 BERT4Rec.py / run_exp.sh / probe_alpha.py / dump_alpha.py 已归档到
 ../archive_v1/code_v1/，不参与 v2 结论）

_ref/                  # 框架参考源码 + 官方 demo（Topk_Amazon.sh）+ ML-1M 预处理脚本
results/               # v2 结果表（main/ablation/innovation/sensitivity）+ alpha_diag_*.json
figures/               # 4 张图：main / ablation_Grocery / innovation / sensitivity
logs/                  # v2 的 81 个完成 run 日志（含 ML-1M 消融 9 个）+ .hash/.rc + selfcheck
notes/                 # design_v2.md / experiment_log.md / results_summary.md / innovation_pilot.md / unexpected_results_analysis.md / verification.md
archive_v1/            # v1 的 results / figures / logs（旧协议，不参与 v2 结论）
```

## 3. 环境

| 项目 | 值 |
|---|---|
| 系统 | WSL2 Ubuntu 22.04.5 |
| Python | 3.10.20 |
| PyTorch | 2.5.1+cu121 |
| GPU | NVIDIA RTX 4070 Laptop (8 GB) |
| numpy / pandas / scipy / scikit-learn | 2.2.6 / 2.3.3 / 1.15.3 / 1.6.1 |

```bash
# ReChorus 要求 Python 3.10；venv 建在 WSL 原生盘（跨 /mnt/c 的 IO 太慢）
python3.10 -m venv --system-site-packages ~/safa-rec/venv
~/safa-rec/venv/bin/pip install pandas tqdm pyyaml requests
```

## 4. 安装到 ReChorus

```bash
git clone https://github.com/THUwangcy/ReChorus   # v2.0（本项目基于 2026-12 的 master 源码）
cp SAFA.py <ReChorus>/src/models/sequential/
# v1 的自补基线 BERT4Rec.py 不在 v2 主表中（已归档 archive_v1/code_v1/）；
# v2 的基线 SASRec/TiSASRec 是 ReChorus 自带模型，无需拷贝。
```

> 脚本中的路径均可用环境变量覆盖：`RC`（ReChorus 根目录，默认 `~/safa-rec/ReChorus`）、
> `VENV`（虚拟环境目录，默认 `~/safa-rec/venv`）。`run_exp_v2.sh` 依赖 GNU `stat`/`md5sum`，
> 仅支持 WSL/Linux。

**无需任何注册**：ReChorus 2.0 的 `src/models/sequential/__init__.py` 用
`glob("*.py")` 自动导出全部模块，`src/main.py` 再通过
`eval('{0}.{0}{1}'.format(model_name, model_mode))` 动态取类。

## 5. 数据

| 数据集 | 来源 | 规模 | 说明 |
|---|---|---|---|
| `Grocery_and_Gourmet_Food` | ReChorus 官方内置（已预处理） | 14681 users / 8713 items / 151254 交互 | 5-core，dev/test 各带 99 个负例 |
| `ML_1MTOPK` | GroupLens ml-1m，按 `_ref/prep_ml1m.py` 处理 | 6032 users / 3125 items / 574197 正交互 | rating≥4 视为正反馈，5-core，按 day 80/10/10 切分 |

```bash
python _ref/prep_ml1m.py     # 产出 <ReChorus>/data/ML_1MTOPK/{train,dev,test}.csv
```

> ML-1M 数据准备：从 GroupLens 下载 ml-1m.zip（https://grouplens.org/datasets/movielens/1m/），
> 解压到 `<ReChorus>/data/MovieLens_1M/ml-1m/`，再运行 `python3.10 ../_ref/prep_ml1m.py`
> （按 ReChorus MovieLens_1M notebook 逻辑派生 ML_1MTOPK：rating≥4、5-core、按 day 80/10/10、
> 每行 99 个采样负例；数据根目录可用环境变量 `SAFA_BASE` 覆盖）。
> Grocery_and_Gourmet_Food 为 ReChorus 官方提供，按其 data/README.md 下载即可。
>
> 与 SAFA 原文 ML-1M（6041 / 3417 / 999611）的差异原因：原文把**全部评分**当隐式反馈，
> 未做 rating≥4 过滤；且 ReChorus 采用 5-core + day 维度切分。

## 6. 运行

单次运行（v2 最终主配置；Grocery 用 γ=0.1/ω=3，ML-1M 用 γ=0.7/ω=5）：

```bash
cd <ReChorus>/src
python main.py --model_name SAFA --dataset Grocery_and_Gourmet_Food --path ../data/ \
  --gpu 0 --emb_size 64 --num_layers 1 --num_heads 2 --lr 1e-4 --l2 1e-5 \
  --dropout 0.5 --batch_size 256 --history_max 20 --num_workers 1 \
  --omega 3 --gamma 0.1 --alpha_mode global --alpha_pool sum --gamma_mode fixed \
  --focal_tau 6 --num_neg 99
# 基线（同一 num_neg=99；SASRec/TiSASRec 官方 demo 配置）
python main.py --model_name SASRec   --dataset Grocery_and_Gourmet_Food --path ../data/ \
  --gpu 0 --emb_size 64 --num_layers 1 --num_heads 1 --lr 1e-4 --l2 1e-6 \
  --history_max 20 --dropout 0 --num_neg 99
```

批量（v2 最终脚本，本作业实际使用）：

```bash
bash run_exp_v2.sh v2main 4   # 主对比：SAFA + SASRec + TiSASRec × 2 数据集 × 3 seed
bash run_exp_v2.sh v2innov 4  # 创新点：H1/H2/H3 + ctrl-fixed；Grocery 3 seed，ML-1M 仅 seed0 部分
bash run_exp_v2.sh v2abl 4    # 消融：NS/NE/NF/NN/NP × 3 seed（Grocery）
bash run_exp_v2.sh v2abl_ml1m_s0 4       # ML-1M 消融 seed0（5 变体）
bash run_exp_v2.sh v2abl_ml1m_nenp_s12 4 # ML-1M 的 NE/NP 补 seeds 1、2
bash run_exp_v2.sh v2sens 4   # 敏感性：γ/ω × 3 seed（Grocery）
```

> `run_exp_v2.sh` 的缓存键 `.hash` = 代码 hash + 该 run 的参数 hash + 数据 pkl 签名；
> 改代码、改配置或重生成数据后会自动重跑对应 run。v1 的 `run_exp.sh` 与日志已归档到
> `../archive_v1/`，主表只来自 v2 统一协议（所有模型 `num_neg=99`）。

汇总与画图：

```bash
python parse_results.py <ReChorus>/log ./results
python make_figs.py ./results ./figures
```

`run_exp_v2.sh` 幂等：已完成且代码/参数/数据 hash 一致的日志会被 `[skip]`，可断点续跑。

## 7. SAFA 参数说明

### 7.1 模型超参

| 参数 | 默认 | 论文对应 |
|---|---|---|
| `--emb_size` | 64 | 论文 §实验设置 d=64 |
| `--num_layers` | 1 | 【论文未说明】按 ReChorus SASRec 惯例设为可调 |
| `--num_heads` | 2 | 【论文未说明】同上 |
| `--omega` | 5 | Eq.(11)(12) 低/高频划分阈值，论文网格 {1,3,5,7,9} |
| `--gamma` | 0.7 | Eq.(14) SAM 分支权重，论文网格 {0.1,…,0.9} |
| `--focal_tau` | 6 | Eq.(17) 聚焦参数 τ=6 |
| `--history_max` | 20 | 序列最大长度 |
| `--num_neg` | 99（主实验） | **非论文参数**: ReChorus 训练期负采样数。见 §8 第 1 条 |

> 主实验实际命令（两数据集仅 `--omega/--gamma` 不同，其余相同）：
> - Grocery：`--emb_size 64 --num_layers 1 --num_heads 2 --lr 1e-4 --l2 1e-5 --history_max 20 --dropout 0.5 --batch_size 256 --omega 3 --gamma 0.1 --alpha_mode global --focal_tau 6 --num_neg 99`
> - ML-1M：同上，但 `--omega 5 --gamma 0.7`
>   （Grocery 的 γ=0.1/ω=3 来自 v1 dev 扫描；ML-1M 未做 γ/ω 扫描，沿用 0.7/5）

### 7.2 消融开关（对应论文变体）

| 开关 | 置 0/改值后 | 论文变体 |
|---|---|---|
| `--use_sparse 0` | 去掉自适应稀疏注意力分支 | SAFA-NS |
| `--use_freq 0` | 去掉频率感知编码器 | SAFA-NE |
| `--loss_type ce` | Focal Loss 换成普通交叉熵 | SAFA-NF |
| `--use_freq_emb 0` | 去掉物品出现频率嵌入 a_i | SAFA-NN |
| `--use_pos_emb 0` | 去掉位置嵌入 p_i | SAFA-NP |

### 7.3 创新点 / 机制开关（v2）

**α 的三种参数化** `--alpha_mode {global, fixed, per_head}`：
- `global`：**论文原方案**，Eq.(7) `α = σ(W_α c̄ + b_α) + 1 ∈ (1,2)`，逐序列一个标量，所有 head 共享。
- `fixed`：固定 `--alpha_init`（如 1.5），作为不自适应的对照组 `ctrl-fixed`。
- `per_head`：v1 的尝试，`W_α ∈ R^{H×d}`；实验显示两 head 确实分工（1.83 / 1.37）但 ≈ 固定 α=1.5，
  v2 不再当作创新点，也不重跑。

**H1 长度归一化 α** `--alpha_pool {sum, mean}`：`sum` = 论文 Eq.(7)；`mean` = 按有效长度平均
`c̄ = (1/l) Σ_{i∈valid} c_i`（消除 α 对序列长度的依赖）。

**H2 逐序列分支门控** `--gamma_mode {fixed, learned}`：`fixed` = 论文 Eq.(14) 的标量 γ；
`learned` = 用 `g = σ(W_g · mean_pool(h) + b_g)` 逐序列决定 `X̂ = g·A₁ + (1−g)·A₂`，
bias 初始化为该数据集的 γ（Grocery 0.1 / ML-1M 0.7），initial g ≈ γ。

v2 创新点是 2×2 因子：`(sum,fixed)=SAFA 主表`、`(mean,fixed)=innov-H1`、
`(sum,learned)=innov-H2`、`(mean,learned)=innov-H3`，另加 `ctrl-fixed`（α=1.5）。

**实测结论**：三个创新变体在 Grocery 上都没有超过 SAFA（见 §9）。三者的价值是“分析型”：
- 诊断到 **α 随序列长度上升**（sum 版 1.56→1.88）；mean 版把它拉平（1.72→1.73），但精度没提升；
- learned γ 学到了随长度变化的 g（Grocery 均值 0.203/std 0.091；ML-1M 均值 0.339/std 0.036），
  可替代手工 γ，但精度与固定 γ 持平。
- `_restore_gate_inits()`：ReChorus `init_weights` 会把 Linear bias 重置，α/γ 门控初值需在
  `apply(init_weights)` 之后重设。

## 8. 实现与论文的必要偏离（诚实记录）

1. **打分空间**：论文 Eq.(16) 对全库物品做 softmax；ReChorus 的 Top-k 协议每次给
   `[target + num_neg 个负例]` 候选集，本实现把 softmax + Focal Loss 施加在该候选集上。
   **论文式 focal τ=6 在 `num_neg=1`（2 个候选）时几乎退化为常数权重、负例分支无梯度，
   故主实验取 `num_neg=99`（100 个候选，更接近全库 softmax），这是对原文 softmax 的近似。**
   （v1 旧配置 γ=0.7/ω=5 下的对照：num_neg=1 → test NDCG@10 0.2931，num_neg=99 → 0.3265；
   这是 v1 配置的数字，不能与 v2 主表 0.3509 直接比较；v2 未在 γ=0.1 下重做 num_neg=1 对照。）
2. **未说明的超参**：论文未给出 `num_layers` / `num_heads` / 训练序列长度 / epoch 数 /
   早停准则，本实现取 ReChorus 惯例（layers=1, heads=2, history_max=20,
   epoch≤150, early_stop=10, 以 NDCG@5 为 main_metric）。
3. **Eq.(15) 符号歧义**：原文 `X̃ = LayN(X̂ + Drop(FFN(X)))` 中 `X` 与 `X̂` 混用，
   疑为笔误；本实现按残差语义取 `FFN(X̂)`。
4. **因果掩码**：论文未说明稀疏注意力是否用 causal mask，本实现沿用 SASRec 的下三角
   因果掩码（序列推荐的必要约束，否则信息泄漏）。
5. **`c̄` 的定义**：论文 Eq.(7) 写作 `c̄ = Σ_{i=1}^{l} c_i`（求和而非平均），本实现照抄求和。
   实测训练后 α 随序列长度上升：Grocery v2 主配置 α 均值 1.676，按长度 1-4/5-9/10-14/15-20
   分别为 1.562/1.652/1.819/1.880；ML-1M（γ=0.7）均值 1.830，按长度 1.52/1.64/1.67/1.83
   （ML-1M 测试集 2874 条中 2845 条长度为 15-20，小桶样本少）。
   v1 在 γ=0.7 下 global α 达 1.911；v2 主配置（γ=0.1）下是 1.676。
6. **FFT 的固定长度**：论文未说明 FFT 的频率网格如何处理 padding，本实现把序列零填充到
   `history_max=20` 再 rfft（F=11 > ω=5），保证频域分支与 batch 组成无关。
7. **多层残差**：`num_layers>1` 时非末块保留到输入的残差，单层/末块严格 Eq.(15)。

## 9. 结果（v2，统一 num_neg=99）

全部结果由 `parse_results.py` 从 `logs/` 自动解析（3 seed 为 mean±std，`std` 为样本标准差
ddof=1）。**v1（num_neg 不一致）的结果只存档在 `../archive_v1/`，不与 v2 混比。**
完整 6 指标表与结论见 `../notes/results_summary.md` 与 `../results/*.md`。

**主对比（v2main，3 seeds，NDCG@10 / HR@10）**

| 数据集 | 模型 | NDCG@10 | HR@10 |
|---|---|---|---|
| Grocery | **SAFA** | **0.3518±0.0016** | **0.5098±0.0018** |
| Grocery | TiSASRec | 0.3340±0.0010 | 0.4811±0.0024 |
| Grocery | SASRec | 0.3312±0.0027 | 0.4793±0.0035 |
| ML-1M | TiSASRec | **0.4536±0.0017** | **0.6768±0.0011** |
| ML-1M | SASRec | 0.4467±0.0072 | 0.6665±0.0085 |
| ML-1M | SAFA | 0.4393±0.0026 | 0.6755±0.0050 |

- **Grocery：SAFA 胜出**（vs SASRec +6.2%、vs TiSASRec +5.3%）。
- **ML-1M：SAFA 略落后**（vs SASRec −1.7%、vs TiSASRec −3.2%）；如实报告，不宣称一致胜出。

**消融（Grocery，3 seeds，NDCG@10）**：NE 去频域 0.3163（**−10.1%**）、NS 去稀疏注意力
0.3564（**+1.3%**）、NF CE 0.3518（0）、NN 去频率嵌入 0.3466（−1.5%）、NP 去位置 0.3531（+0.4%）。
→ 频域编码器是主要贡献；稀疏注意力在该配置下略负；focal ≈ CE；位置编码在 Grocery 上影响很小。

**ML-1M 消融补充（2026-12-28）**：seed0 的 5 个变体：NE 0.4305、NP 0.4232、NS 0.4354、NF 0.4402、
NN 0.4377（对照 SAFA seed0 0.4364）；NE 与 NP 又补了 seeds 1、2 → NE **0.4265±0.0042（−2.93%）**、
NP **0.4210±0.0020（−4.17%）**，3/3 seed 为负；NS/NF/NN 仅 seed0。
→ NE 与 Grocery 同向；NP 与 Grocery 反向（数据集依赖）；NS ≈ 0、NF/NN 在噪声内。

**创新点（Grocery，3 seeds，NDCG@10）**：SAFA 0.3518、ctrl-fixed(α=1.5) 0.3488、
H1 mean α 0.3497、H2 learned γ 0.3454、H3 0.3433 → **三变体均未超过 SAFA（负结果）**，
按 `design_v2` 规则降级为分析型贡献：α 随长度单调上升（1.56→1.88）、mean-pool 消除依赖但
不提精度；learned γ 能替代手动 γ 但不提精度。ML-1M 的 innov 仅 seed0 部分（H2/H3/ctrl-fixed）。

**敏感性（Grocery，3 seeds）**：γ 越小越好（0.1→0.3518 … 0.9→0.3227）；ω=3 最好。

**局限**：见 `../notes/results_summary.md` §6（100 候选 sampled 评估；ML-1M 未调 γ/ω；
ML-1M 消融仅 NE/NP 为 3 seed，NS/NF/NN 为 seed0；ML-1M 敏感性未跑；3 seeds 的 std 不稳；调参预算不对等；未做显著性检验）。

## 10. 调参记录与实验日志

- `../notes/experiment_log.md`：环境、修复的 bug 清单、v1/v2 调参轮次结果、配置选择依据。
- `../notes/design_v2.md`：理论设计（H1/H2/H3）、预注册判定规则与已知限制。
- `../notes/results_summary.md`：v2 最终结果汇总 + 局限。
- `../logs/`：v2 的 72 个完成 run 的日志（含 .hash / .rc）。
- `../archive_v1/`：v1 的 results / figures / logs（不同协议，不参与 v2 结论）。
- `selfcheck.py`：11 组断言（T1–T11：α 初始值/自适应性/entmax 合法性/padding 不变性/
  权重名唯一/H1 mean-pool/H2 门控…），全绿才允许开跑。
- `probe_alpha_v2.py`：读 checkpoint 输出 α 均值/方差/按长度分桶、g 的分布。

## 11. 参考

- Cao et al., *SAFA*, IEEE TKDE 2026.
- Wang et al., *ReChorus: An Effective and Efficient Framework for Recommendation*, 软件学报 2022.
- Kang & McAuley, *SASRec*, ICDM 2018.
- Sun et al., *BERT4Rec*, CIKM 2019.
- Peters et al., *Sparse Sequence-to-Sequence Models* (α-entmax), ACL 2019.
