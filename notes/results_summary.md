# SAFA 复现 v2 —— 最终结果汇总（2026-12-28 06:20）

## 0. 口径

- 框架 ReChorus 2.0（`THUwangcy/ReChorus` master）；数据集 `Grocery_and_Gourmet_Food`（框架内置）
  与 `ML_1MTOPK`（按框架自带 `MovieLens_1M` notebook 逻辑从 ml-1m 派生）。
- **所有模型统一 `num_neg=99`**：训练每个样本 [target + 99 个随机负例]（100 候选）；
  dev/test 由数据集 csv 给定的 99 个负例 + target（100 候选）。
  评估为这 100 个候选上的 HR@K / NDCG@K（**不是全库排名**，与论文全库排名的数字不可直接比）。
- 3 个随机种子 0/1/2；表内为 mean±std（**样本标准差 ddof=1**）。
- 早停：dev NDCG@5（main_metric）连续 10 epoch 不提升；epoch 上限 150；check_epoch 5。
- SAFA 主配置（Grocery，dev 选出）：`emb=64, layers=1, heads=2, lr=1e-4, l2=1e-5,
  dropout=0.5, batch=256, history_max=20, omega=3, gamma=0.1, alpha_mode=global（sum）,
  focal_tau=6, num_neg=99`。
- SAFA 主配置（ML-1M）：同上但 `omega=5, gamma=0.7`（v1 沿用；ML-1M 未做 γ/ω 扫描）。
- 基线：SASRec、TiSASRec（均为 ReChorus `models/sequential/` 原生、官方 demo 超参），
  只多传了协议统一的 `num_neg=99`。
  SASRec：`emb=64, layers=1, heads=1, lr=1e-4, l2=1e-6, history_max=20, dropout=0`
  TiSASRec：`emb=64, layers=1, heads=1, lr=1e-4, l2=1e-6, history_max=20`（其余默认）
- 全部结果由 `code/parse_results.py` 从 `logs/*.txt` 自动解析；均值/方差由 3 个 seed 的 test 值算得。

## 1. 主对比（v2main，18 runs，3 seeds）

| 数据集 | 模型 | NDCG@5 | NDCG@10 | NDCG@20 | HR@5 | HR@10 | HR@20 |
|---|---|---|---|---|---|---|---|
| Grocery | **SAFA** | **0.3225±0.0017** | **0.3518±0.0016** | **0.3775±0.0010** | **0.4192±0.0018** | **0.5098±0.0018** | **0.6123±0.0007** |
| Grocery | TiSASRec | 0.3071±0.0015 | 0.3340±0.0010 | 0.3603±0.0008 | 0.3978±0.0024 | 0.4811±0.0024 | 0.5858±0.0025 |
| Grocery | SASRec | 0.3039±0.0027 | 0.3312±0.0027 | 0.3562±0.0028 | 0.3945±0.0025 | 0.4793±0.0035 | 0.5786±0.0030 |
| ML-1M | TiSASRec | **0.4099±0.0023** | **0.4536±0.0017** | **0.4856±0.0010** | **0.5420±0.0026** | **0.6768±0.0011** | 0.8026±0.0076 |
| ML-1M | SASRec | 0.4044±0.0065 | 0.4467±0.0072 | 0.4796±0.0050 | 0.5358±0.0063 | 0.6665±0.0085 | 0.7963±0.0013 |
| ML-1M | SAFA | 0.3930±0.0035 | 0.4393±0.0026 | 0.4760±0.0030 | 0.5314±0.0028 | 0.6755±0.0050 | **0.8198±0.0038** |

**结论（必须如实写进报告）：**
1. **Grocery 上 SAFA 明显胜出**：NDCG@10 0.3518 vs SASRec 0.3312（**+6.2% 相对**）、TiSASRec 0.3340（+5.3%）。
2. **ML-1M 上 SAFA 略微落后**：NDCG@10 0.4393 vs SASRec 0.4467（−1.7%）、TiSASRec 0.4536（−3.2%）；
   HR@10 三者接近（0.6755 vs 0.6665 vs 0.6768，SAFA 略高于 SASRec，与 TiSASRec 基本持平）。
   **不宣称 SAFA 在两数据集上一致胜出。**
3. v1 里“SAFA 在 ML-1M 胜过 SASRec”是**协议不一致造成的假象**（v1 中 SAFA 用 num_neg=99、基线用默认 1）；
   v2 统一协议后消失。v1 结果已归档到 `archive_v1/`，不再与 v2 混比。

## 2. 创新点（v2innov）—— 结果为负

Grocery 3 seeds：

| 变体 | NDCG@10 | 相对 SAFA |
|---|---|---|
| SAFA（sum α, fixed γ；主表） | **0.3518±0.0016** | — |
| ctrl-fixed（α=1.5 固定） | 0.3488±0.0007 | −0.85% |
| innov-H1（mean-pooled α） | 0.3497±0.0012 | −0.60% |
| innov-H2（逐序列 learned γ） | 0.3454±0.0053 | −1.82% |
| innov-H3（mean α + learned γ） | 0.3433±0.0053 | −2.42% |

ML-1M：仅 seed0 的部分（预算原因，未成 3 seed）：ctrl-fixed 0.4413、H2 0.4398、H3 0.4409；
SAFA seed0 为 0.4364，SAFA 3-seed 均值为 0.4393±0.0026。这三个单点比 SAFA seed0 高约 0.8%~1.1%，
也在 SAFA 3-seed 均值之上，但 **n=1、且差距在 seed 间标准差量级（0.0026）**——
既不能据此说“提升”，也不能说“更差”，只能作中性描述；**H1 seed0 未跑完（缺失）**。
只有 Grocery 的 3-seed 结果可以下结论：H1/H2/H3 均未超过 SAFA。

**判断（按 design_v2 预注册规则）：H1/H2/H3 均未成立 → 降级为分析型贡献。**
可写进报告的正面发现（有诊断数据支撑，见 §4）：
- 论文 Eq.(7) 的 `c̄=Σc_i` 使学到的 α **随序列长度单调上升**：Grocery sum 版按长度
  1-4/5-9/10-14/15-20 的 α 为 1.562/1.652/1.819/1.880；ML-1M 为 1.520/1.635/1.672/1.832
  （ML-1M 测试 2874 条里 2845 条在 15-20 桶，小桶样本少）。
- H1 的 mean-pool 使 α 与长度**无关**（Grocery 1.716/1.769/1.794/1.729，近乎平），
  但精度 0.3497 仍低于 sum 版 0.3518 → **“消除长度依赖”并不等于“提升精度”**。
- H2 的 g 确实学到（非塌缩）：Grocery g 均值 0.203、std 0.091、与长度相关 0.304；
  ML-1M g 均值 0.339、std 0.036；但精度与固定 γ 持平/更低 → **可替代手工 γ，不提升精度**。
- focal τ=6 与 CE 在统一协议下无差别（消融 NF 0.3518 vs full 0.3518）→ 支持“focal 退化”的理论分析。

## 2b. 其他创新尝试（未提升；详见 notes/innovation_pilot.md）

- per-head 可学习 α（v1 配置）：Grocery seed0 0.3326 vs global 0.3265、fixed α=1.5 0.3335；ML-1M seed0 0.4412 vs fixed 0.4413 → 仅追平 fixed，未成立。
- CL-SAFA（DuoRec 式 dropout 双视图 InfoNCE）：Grocery seed0 dev NDCG@10 0.3887 vs 基线 0.3932（−1.14%）→ no-go。
- LFF（可学习逐频点增益）：dev 0.3915 vs 0.3932（−0.43%）→ no-go。
- 候选侧频率嵌入：dev 0.3788 vs 0.3932（−3.66%）→ no-go。
- 预注册门槛：dev NDCG@10 ≥ 0.3971 且 dev NDCG@5 ≥ 0.3634、HR@10 ≥ 0.5551。
- 调研但未实施：TiSAFA、importance-resampled 难负例、TiSRec 分段、AFSRec、BSARec 高频增强、R-Drop、输出侧 α-entmax、num_neg 499 体检。

## 3. 消融（Grocery 3 seeds；ML-1M 补充：NE/NP 3 seeds，NS/NF/NN seed0）

| 变体 | NDCG@10 | 相对 full |
|---|---|---|
| SAFA-full | 0.3518±0.0016 | — |
| abl-NS-nosparse（去稀疏注意力） | **0.3564±0.0008** | **+1.31%** |
| abl-NE-nofreq（去频域编码器） | **0.3163±0.0052** | **−10.09%** |
| abl-NF-ce（focal→CE） | 0.3518±0.0016 | 0.00% |
| abl-NN-nofreqe（去频率嵌入） | 0.3466±0.0029 | −1.48% |
| abl-NP-nopos（去位置编码） | 0.3531±0.0023 | +0.37% |

- **频域编码器是主要贡献**（Grocery 3 seed，移除 −10.1%；ML-1M 3 seed −2.93%，同向但量级小）。
- 在 v2 主配置 γ=0.1 下移除稀疏注意力仍小幅变好（+1.3%），但幅度比 v1 γ=0.7 的 +5.8% 小很多
  → 与“γ 越小注意力占比越小、其负面影响越小”一致。
- focal 与 CE 完全打平；频率嵌入 −1.5%；位置编码影响很小（Grocery +0.4%；ML-1M −4.17%，见下）。

**ML-1M 消融**（5 个变体均含 seed0；NE、NP 另有 seeds 1、2 → 3 seed）

| 变体 | NDCG@10 | 相对 SAFA | n_seed |
|---|---|---|---|
| SAFA-full（3 seed 均值） | 0.4393±0.0026 | — | 3 |
| SAFA seed0（配对参照） | 0.4364 | — | 1 |
| abl-NE-nofreq（去频域编码器） | 0.4265±0.0042 | −2.93% | 3 |
| abl-NP-nopos（去位置编码） | 0.4210±0.0020 | −4.17% | 3 |
| abl-NS-nosparse（去稀疏注意力） | 0.4354 | −0.23% | 1 |
| abl-NF-ce（focal→CE） | 0.4402 | +0.87% | 1 |
| abl-NN-nofreqe（去频率嵌入） | 0.4377 | +0.30% | 1 |

- 配对 Δ（NDCG@10）：NE −0.0059/−0.0191/−0.0136（3/3 负）；NP −0.0132/−0.0220/−0.0197（3/3 负）。
- 只有 NE、NP 是 3 seed；其余单 seed，不能下强结论（NS/NF/NN 的差在 seed 噪声内）。
- NE 与 Grocery 同向（−10.1% vs −2.93%，量级小）；NP 与 Grocery 反向（+0.4% vs −4.17%，数据集依赖）。
- 参照：seed0 SAFA 0.4364 比 3-seed 均值 0.4393 低 0.0029（约 1.1 SD）→ seed0 对比会略夸大正向 Δ。

## 4. α / 门控诊断（`results/alpha_diag_*.json`，另有 `results/alpha_diag/` 副本；probe_alpha_v2.py）

| run | ‖W_α‖ | bias | α 均值±std | α 按长度 1-4/5-9/10-14/15-20 |
|---|---|---|---|---|
| Grocery SAFA (sum) | 0.306 | 0.208 | 1.676±0.257 | 1.562 / 1.652 / 1.819 / 1.880 |
| Grocery H1 (mean) | 0.871 | 0.351 | 1.752±0.167 | 1.716 / 1.769 / 1.794 / 1.729 |
| Grocery H2 | 0.357 | 0.176 | 1.849±0.214 | 1.748 / 1.890 / 1.893 / 1.886 |
| Grocery H3 | 1.297 | 0.351 | 1.834±0.221 | 1.837 / 1.842 / 1.875 / 1.766 |
| ML-1M SAFA (sum) | 0.151 | 0.081 | 1.830±0.092 | 1.520 / 1.635 / 1.672 / 1.832 |
| ML-1M H2 | 0.193 | 0.126 | 1.892±0.114 | 1.537 / 1.724 / 1.749 / 1.894 |
| ML-1M H3 | 0.648 | 0.071 | 1.705±0.041 | 1.545 / 1.648 / 1.652 / 1.706 |

门控 g（gamma_mode=learned）：
- Grocery H2：均值 0.203、std 0.091、min 0.017、max 0.514、与长度相关 0.304；
  按长度 0.155/0.210/0.250/0.239。
- Grocery H3：均值 0.185、std 0.055、相关 0.227。
- ML-1M H2：均值 0.339、std 0.036、相关 −0.060；ML-1M H3：均值 0.343、std 0.036、相关 −0.037。

（对照组 ctrl-fixed 的 α 恒为 1.5，std 0。）

## 5. 超参敏感性（v2sens，Grocery，3 seeds，NDCG@10）

γ（ω=3）：0.1→0.3518、0.3→0.3460、0.5→0.3395、0.7→0.3328、0.9→0.3227
→ **γ 越小越好，0.1 最好**（与 v1 的 dev 扫描一致）。
ω（γ=0.1）：1→0.3423、3→0.3518、5→0.3435、7→0.3384、9→0.3355
→ **ω=3 最好**。

## 6. 局限 / 未做（写报告必列）

1. 评估是 **100 候选 sampled 协议**（ReChorus 默认），非全库排名；论文的 HR/NDCG 数值不能直接比。
   数据集也不同（论文 7 个 Amazon/LastFM/ML1M 全量；我们 Grocery + 派生的 ML_1MTOPK）。
2. **ML-1M 上 SAFA 输给基线**；ML-1M 的 SAFA 超参（γ=0.7）未调（论文 ML-1M 最佳 γ=0.9），
   γ/ω 扫描只在 Grocery 做。
3. **创新点 H1/H2/H3 均未带来提升**（Grocery 3 seed 证据；ML-1M 只有 seed0 部分，H1 缺失）。
4. **ML-1M 消融只补了 NE、NP 两个变体的 3 seed**，NS/NF/NN 仍为 seed0 单点；Grocery 消融 3 seed 完整。
5. 敏感性只有 Grocery（该数据集是调参数据集，敏感性可能偏乐观）。
6. 3 seeds 的 std 不稳定；未做显著性检验；ML-1M dev/test 仅 214/226 用户。
7. 调参预算不对等：SAFA 用 dev 按数据集选了 γ/ω/lr，基线用官方 demo 固定超参。
8. 未做的对照：same-mean fixed α、shuffled α、causal mask 有/无、门控输入消融、全库评估。
9. 小组编号：提交时按课程要求填写；代码仓库 https://github.com/mdmeng/safa-rechorus。
10. v1（不同协议）结果只存档；**主表只来自 v2**。

## 6b. 与论文预期不一致的结果：不是实现错误（详见 `unexpected_results_analysis.md`）

- 证据：selfcheck T1–T11 全过；四张表 6 指标由随附日志独立复算全部一致；v1 隔离在 archive_v1/。
- **ML-1M 上 SAFA 输**：主因是协议。v1（SAFA 99 负例 vs SASRec 1 负例）SAFA 0.4382 > SASRec 0.4292；
  v2 统一 99 负例后 SASRec 升到 0.4467、TiSASRec 0.4536，SAFA 0.4393 基本不变 → 是基线变强，不是 SAFA 变差。
  另：ML-1M 的 γ=0.7 未调（论文 ML-1M 最优 γ=0.9；Grocery γ 0.7→0.1 涨 7%）、ML_1MTOPK 为 5-core+rating≥4
  派生（test 仅 226 用户）、评估是 100 候选 sampled（论文全库排名）、causal mask/√d_h/pre-norm 等论文未写明。
- **NS（去稀疏注意力）+1.3%**：γ 单调（0.9→0.1 变好）；γ=0.1 时注意力仅占 10% 权重 → +1.3%（v1 γ0.7 时 +5.8%；
  ML-1M v1 seed0 −0.6%）；α≈1.68 近 sparsemax、序列短；Grocery 不在论文 7 个数据集里。α-entmax 已单测，非 bug。
- **focal ≈ CE**：τ=6、100 候选时 ŷ_neg^6≈1e-12 → 负例项≈0，Eq.(17) 退化为正例加权 CE（T7 单测过）；公式固有性质。
- **另一面（须声明）**：Grocery 胜出部分来自 SAFA 用 dev 调了 γ/ω/lr，基线用官方固定超参（调参预算不对等）。

## 7. 文件索引

- `results/{main,ablation,innovation,sensitivity}.{md,csv,json}`、`results/summary.json`
- `results/alpha_diag/*.json`（α/gate 诊断）
- `figures/fig_main.png`、`fig_ablation_Grocery_and_Gourmet_Food.png`、`fig_innovation.png`、
  `fig_sensitivity.png`
- `logs/*.txt`（v2 完成 run：72 个；含 .hash / .rc）、`logs/selfcheck_v2.log`
- `archive_v1/`：v1 的 results/figures/logs（旧协议，不参与 v2 结论）
- `notes/{design_v2.md, experiment_log.md, innovation_pilot.md, verification.md}`、`code/README.md`
- 代码：`code/SAFA.py`、`archive_v1/code_v1/BERT4Rec.py`（v1 基线，v2 不再使用）、`code/selfcheck.py`、
  `code/run_exp_v2.sh`、`code/parse_results.py`、`code/make_figs.py`、`code/probe_alpha_v2.py`、`code/README.md`
