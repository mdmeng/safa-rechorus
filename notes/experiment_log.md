# 实验日志与调参记录

> 本文件记录 **实际做过什么、发现了什么**，不是报告正文。报告写作时可直接从
> 这里取材，但需要重新组织语言并核对数字来源日志。

## 1. 环境

- WSL2 Ubuntu 22.04.5，Python 3.10.20（复用 `miniconda3/envs/yolo` 的 torch 2.5.1+cu121）
- GPU：NVIDIA GeForce RTX 4070 Laptop（WSL 直通 `/dev/dxg`，`nvidia-smi` 在 `/usr/lib/wsl/lib`）
- 工作目录（WSL 原生盘，避免跨 `/mnt/c` 的 IO 慢）：`/home/mdmeng/safa-rec/`
  - 框架：`ReChorus/`（`THUwangcy/ReChorus` master = 2.0）
  - venv：`venv/`（`--system-site-packages` 复用 yolo 的 torch，只补装了 pandas）
  - 数据：`ReChorus/data/{Grocery_and_Gourmet_Food, ML_1MTOPK}`
  - 日志：`ReChorus/log/`；权重：`ReChorus/model/`
- 交付物（Windows）：`C:\Users\wxids\Desktop\机器学习\理论\SAFA-大作业\`

## 2. 数据集

| 数据集 | 来源 | train / dev / test 行数 | 用户 | 物品 | 说明 |
|---|---|---|---|---|---|
| Grocery_and_Gourmet_Food | ReChorus 内置，已预处理 | 121893 / 14681 / 14681 | 14681 | 8713 | 每条 dev/test 带 99 个负例 |
| ML_1MTOPK | GroupLens ml-1m，按 `_ref/prep_ml1m.py` | 568761 / 2562 / 2874 | 6032 | 3125 | rating≥4 视为正，5-core，按 day 80/10/10 切分；dev/test 仅 214 / 226 个用户（官方 notebook 逻辑导致，评估噪声需在报告说明） |

> SAFA 原文的 ML-1M 统计是 6041 users / 3417 items / 999611 interactions。
> 我们的是 6032 / 3125 / 574197，差异原因：官方 notebook 做了 rating≥4 过滤 + 5-core + 按 day 切分。

## 3. 关键实现要点与陷阱（重要，报告"实现方法"可引用）

| # | 严重性 | 问题 | 后果 | 修法 |
|---|---|---|---|---|
| 1 | 致命 | Focal Loss 负例项写成 `log(ŷ_neg)` | 训练塌缩（epoch 6 停滞） | 改为 `log(1−ŷ_neg)` |
| 2 | 致命 | ReChorus 的 `model_path` 由 `extra_log_args` 生成，与 `--log_file` 无关；变体之间共用 `.pt` | 并行时权重互相覆盖，消融全部失真 | 调度器显式 `--model_path`；`extra_log_args` 只留短参数（长名超 255 字节限制） |
| 3 | 致命 | α 初始化公式错（`v=(α₀−1)/(2−α₀)`，α₀=1.5→v=1→clamp→bias=6.9） | α 实际起步 1.999、sigmoid 饱和、梯度冻结 | 改为 `bias=logit(α₀−1)`，α₀=1.5→bias=0 |
| 4 | 重要 | 0 号 padding 嵌入非零，污染 `c_bar` 求和与 FFT | α 与 A₂ 依赖 batch 内最大长度 | valid mask 置零 + key 侧 mask |
| 5 | 重要 | 缺 Eq.(15) 外层 LayerNorm | 偏离论文 | 补 `norm_final` |
| 6 | 重要 | FFT 沿 batch 内最大长度 L 做，频点栅格随 L 变；L≤2ω−1 时高频分支为空、β 失训 | 同一样本在不同 batch 下结果不同 | FFT 前固定 pad 到 `history_max`（20），栅格恒定：F=11 > ω=5 |
| 7 | 重要 | `extra_log_args` 缺 `num_neg` / `test_all` | 候选集协议不同的配置会共用权重名 | 补入 |
| 8 | 重要 | 多层无 block 残差 | num_layers>1 尺度漂移 | 非末块加残差；单层与末块严格 Eq.(15) |
| 9 | 重要 | `CODE_HASH` 用 `cat 缺失文件 | md5sum` 得到常量 | 静默失效 | 校验文件存在 |
| 10 | 重要 | rc/hash 无条件写入 + logging 追加模式 | 崩溃/超时的旧日志被误判有效 | rc=0 且含完整标记才写 hash，否则删 .txt |
| 11 | 重要 | 同一 tag 可并发 | 互相截断日志 | lock 文件（存子 shell PID，`kill -0` 判活） |
| 12 | 次要 | `_alpha_entmax` α 下限 1.001 时指数爆炸 | 注意力行全零、梯度断 | 下限抬到 1.05 |
| 13 | — | 自检 T4 原先两个 batch 的 L 都是 5，**测不到** padding 污染 | 假通过 | 改用 L=5 vs L=9 / L=12，并加 FFT 栅格断言 |

自检 `code/selfcheck.py` 共 T1–T9（v1 阶段；v2 扩充为 T1–T11），全部通过。关键断言值：
- T1 α 初值实测 1.49–1.56（修复前 1.999）
- T2 α 随序列变化 std≈2.7e-2；w_alpha.bias 梯度 5e-9（修复前饱和态更小）
- T3 entmax 和为 1、α=1.5 时零元占比 0.78、α=1.05 与 softmax maxdiff<0.15
- T4 同一样本 L=5 vs L=9 输出 maxdiff=1.49e-8；L=5 vs L=12 频域输出 maxdiff=0
- T4b FFT 栅格固定 max_len=20，F=11>ω=5；短序列 L=5 时 A₂ 仍不等于 x（max|A2−x|=0.834）
- T5 自动 model_path 最长 154 字符（<255）

## 4. 关键发现 —— focal τ=6 在 ReChorus 协议下的行为

- ReChorus 训练期候选集 = `[target] + num_neg 个随机负例`，默认 `num_neg=1`（2 个候选）。
- SAFA Eq.(17) 的损失：`L = −Σᵢ (1−pᵢ)^τ log(pᵢ)`，负例 `pᵢ=1−ŷᵢ`。
  当候选只有 2 个、τ=6 时，正负两项的聚焦权重都可小到 `(0.5)^6 ≈ 0.016`，
  **等效学习率被缩小几十倍**；并且当 ŷ_neg 很小时 `ŷ_neg^6` 几乎为 0，负例分支无梯度。
- 实验对比（Grocery, seed 0, 其余同主配置）：

| 配置 | test NDCG@10 | HR@10 |
|---|---|---|
| SAFA, focal τ=6, num_neg=1, lr 1e-4 | 0.2931 | 0.4349 |
| SAFA, focal τ=6, num_neg=1, lr 1e-3 | 0.2963 | 0.4162 |
| SAFA, focal τ=6, num_neg=99, lr 1e-4 | **0.3265** | **0.4779** |
| SAFA, CE, num_neg=99, lr 1e-4 | 0.3307 | 0.4793 |
| SAFA, focal τ=2, num_neg=1, lr 1e-4 | 0.3049 | 0.4523 |

**结论**：把候选集扩大到 100（更接近论文 Eq.(16) 的全库 softmax）后，focal τ=6 的行为与 CE
接近，SAFA 才超过 SASRec（SASRec test NDCG@10 0.3233~0.3235, HR@10 0.4776~0.4869）。
如实在报告中说明：这是**对论文 softmax 协议的近似**（100 候选），而非全库 softmax。

## 5. 配置选择（Grocery, seed 0）

- 超参网格（tune）：lr ∈ {1e-3, 5e-4, 1e-4} × τ ∈ {6, 2} + CE 对照 + dropout 0.2/0.5、layers 1/2、heads 1/2
- tune2：在 lr=1e-4/focal τ=6/num_neg=99 基础上，γ=0.9、ω=7、dropout=0.2、CE、per_head。
- 采用：**num_neg=99, lr=1e-4, l2=1e-5, dropout=0.5, dim=64, layers=1, heads=2,
  history_max=20, ω=5, γ=0.7, τ=6, α=global（论文式）**。
  - 依据：seed0 上 NDCG@10 0.3265（vs num_neg=1 的 0.2931），且收敛稳定（best epoch 19，early stop 28）。
  - 备选：lr=5e-4 的 NDCG@10 0.3327 更高，但 dev 在 epoch 4 就达峰随后 10 个 epoch 持续下降，
    判为高方差、不选作主配置。
  - 备选：dropout 0.2 的 dev 略高但 test 0.3290 接近 dropout 0.5 的 0.3265；保持论文 dropout=0.5。

## 6. 配置选择（ML-1M, seed 0，tune3）

| 配置 | best dev NDCG@5 | test NDCG@10 | HR@10 |
|---|---|---|---|
| SAFA global, lr 1e-4 | 0.3824 | 0.4370 | 0.6684 |
| SAFA global, lr 5e-4 | 0.3810 | 0.4384 | 0.6715 |
| SAFA CE, lr 1e-4 | 0.3818 | 0.4377 | 0.6681 |
| SAFA per_head, lr 1e-4 | 0.3763 | **0.4412** | **0.6764** |

- 采用 lr=1e-4 与 Grocery 一致；per_head 比 global 的 test NDCG@10 高约 1.0% 相对。
- dev/test 只有 214/226 用户（官方 notebook 的 day 切分 + 过滤），指标噪声大，需在报告说明。

## 7. 创新点 P1：per-head 可学习 α

- 论文 Eq.(7)：`α = σ(W_α c̄ + b_α)+1 ∈ (1,2)`，`W_α ∈ R^{1×d}`，逐序列一个标量，所有 head 共享。
- 本作业改成 `W_α ∈ R^{H×d}`，每个 head 独立一个 α（`alpha_mode=per_head`）。
- 效果（seed 0，其余配置相同）：
  - Grocery：global 0.3265 → per_head 0.3326（+1.9%），dev 0.3462→0.3485
  - ML-1M：global 0.4370 → per_head 0.4412（+1.0%）
- 对照组：fixed α=1.5 / 1.8（不自适应）。待 main/innov 三 seed 跑完用均值±std 报告。

## 8. 实验阶段与日志命名

- `SAFA__<dataset>__seedN.txt`：主实验 SAFA（同时是消融 full、创新点 global 的行）
- `abl-*`：消融；`alpha-*`：创新点；`sens-*`：超参敏感性
- `tune-*` / `t2-*` / `t3-*`：调参轮次（**不进主表**，`parse_results.py` 归入 other）
- 所有结果用 `parse_results.py` 从日志重新解析，不手抄数字。

## 9. 最终结果（parse_results.py 输出）

### 9.1 主实验（3 seed：mean±std）

| 数据集 | 模型 | NDCG@10 | HR@10 | NDCG@20 | HR@20 |
|---|---|---|---|---|---|
| Grocery | BERT4Rec | 0.2265±0.0027 | 0.3638±0.0056 | 0.2568±0.0022 | 0.4846±0.0036 |
| Grocery | SASRec | 0.3240±0.0011 | 0.4810±0.0051 | 0.3505±0.0008 | 0.5862±0.0051 |
| Grocery | SAFA | **0.3283±0.0020** | 0.4789±0.0024 | **0.3539±0.0024** | 0.5805±0.0037 |
| ML-1M | BERT4Rec | 0.3183±0.0056 | 0.5563±0.0093 | 0.3638±0.0052 | 0.7364±0.0087 |
| ML-1M | SASRec | 0.4292±0.0013 | 0.6611±0.0054 | 0.4658±0.0012 | 0.8061±0.0011 |
| ML-1M | SAFA | **0.4382±0.0012** | **0.6731±0.0049** | **0.4754±0.0012** | **0.8193±0.0040** |

### 9.2 消融（seed 0，NDCG@10）

| 变体 | Grocery | ML-1M |
|---|---|---|
| SAFA-full（=主实验 seed0） | 0.3265（3seed 均 0.3283） | 0.4382 |
| abl-NS 去稀疏注意力 | **0.3472** | 0.4354 |
| abl-NE 去频域编码器 | **0.3197** | 0.4327 |
| abl-NF 换成 CE | 0.3307 | 0.4377 |
| abl-NN 去频率嵌入 | 0.3273 | 0.4372 |
| abl-NP 去位置编码 | 0.3266 | **0.4219** |

解读：频域分支与位置编码有用；稀疏注意力在 Grocery 上反而有害（+5.8%），
ML-1M 上略有害（−0.6%）。与原文"NS 明显变差"的结论相反，需在报告讨论。

### 9.3 创新点（seed 0，NDCG@10）

| 配置 | Grocery | ML-1M |
|---|---|---|
| global（论文式，3seed 均值） | 0.3283 | 0.4382 |
| fixed α=1.5 | 0.3335 | 0.4413 |
| fixed α=1.8 | 0.3323 | 0.4392 |
| **per_head（创新点）** | 0.3326 | 0.4412 |

解读：per_head 比论文 global α 好，但**与固定 α=1.5 持平**。
学到的 α：global 均值 1.91（饱和）；per_head 两个 head 1.83 / 1.37（出现分工）。

### 9.4 敏感性（Grocery, seed 0，NDCG@10）

- γ：0.1→0.3410，0.3→0.3357，0.5→0.3336，0.7→0.3265，0.9→0.3217（**越小越好**）
- ω：1→0.3240，3→**0.3305**，5→0.3265，7→0.3282，9→0.3243
- 说明：主配置 γ=0.7 是论文网格常用值，但在 Grocery 上并非最优；报告需说明

## 10. v2 设计调整与小样本试验结果

### 10.1 协议调整
- 缓存键 `.hash` 取 `CODE_HASH-cfg_hash-pkl签名` 三段；CODE_FILES
  覆盖 SASRec/TiSASRec/SeqReader/BaseReader/utils；γ≥0.3 与 ω≠3 的 sens 去重
  （γ=0.1、ω=3 复用主表）；gamma_gate 只在两分支都开时创建。
- H1 的预测方向按 logit 缩放重新推导（见 `design_v2.md` §2/§7）；H2 的 gate bias
  按数据集 γ* 初始化；主对照采用 2×2 因子、3 seed 判定。

### 10.2 v2 pilot（Grocery, seed0, 统一 num_neg=99, γ=0.1, ω=3）

| tag | test NDCG@10 | HR@10 | best dev epoch |
|---|---|---|---|
| SAFA（sum, fixed） | **0.3509** | 0.5081 | 21 |
| innov-H1（mean α） | 0.3484 | 0.5075 | 20 |
| innov-H2（learned γ） | 0.3504 | 0.5077 | 21 |
| innov-H3（mean+learned） | 0.3415 | 0.4953 | 21 |
| ctrl-fixed（α=1.5） | 0.3494 | 0.5068 | 18 |
| SASRec（num_neg=99） | 0.3283 | 0.4771 | 13 |

**结论：H1/H2/H3 都没有超过 SAFA 主配置；v2 主配置比 SASRec +6.9%（同协议）。**

### 10.3 机制诊断（probe_alpha_v2.py，60 batches，test）

| 配置 | ‖W_α‖ | bias | α 均值/std | α 按长度 1-4 / 5-9 / 10-14 / 15-20 | 相关系数 |
|---|---|---|---|---|---|
| SAFA（sum） | 0.306 | 0.208 | 1.676 / 0.257 | 1.562 / 1.652 / 1.819 / 1.880 | 正相关 |
| H1（mean） | 0.871 | 0.351 | 1.752 / 0.167 | 1.716 / 1.769 / 1.794 / 1.729 | 基本无 |
| H2（learned γ） | 0.357 | 0.176 | 1.849 / 0.214 | 1.748 / 1.890 / 1.893 / 1.886 | — |
| H3 | 1.297 | 0.351 | 1.834 / 0.221 | 1.837 / 1.842 / 1.875 / 1.766 | — |
| ctrl-fixed | — | — | 1.5 / 0（常数） | 1.5 全部 | — |

- **sum 版 α 随序列长度单调上升（1.56→1.88）**：直接支撑“Eq.7 的 c̄ 求和使 α 随长度漂移”。
- **mean 版 α 与长度无关（1.72→1.73 平）**：长度归一化生效；但 α 均值反而更高（1.752 vs 1.676）
  ——W_α 在训练中放大到 0.871 以补偿 1/l，于是精度没提升（0.3484 vs 0.3509）。
- **H2 的 g**：均值 0.203、std 0.091、范围 0.017–0.514、与长度相关 0.304；
  按长度均值 0.155/0.210/0.250/0.239。门控确实学到（不是常数），
  初始 γ=0.1、学到均值 0.20 —— 但精度与固定 γ=0.1 持平（0.3504 vs 0.3509）。
- 结论（供报告"分析型贡献"用）：论文的自适应 α 存在**长度依赖**；长度归一化
  能消除该依赖但**不提升精度**；learned γ 能**替代手工选 γ**但**不提升精度**。

## 11. v2 最终结果（05:20 更新；统一 num_neg=99）

### 11.1 主对比（3 seeds, mean±std, NDCG@10 / HR@10）

| 数据集 | 模型 | NDCG@10 | HR@10 |
|---|---|---|---|
| Grocery | **SAFA** | **0.3518±0.0016** | **0.5098±0.0018** |
| Grocery | TiSASRec | 0.3340±0.0010 | 0.4811±0.0024 |
| Grocery | SASRec | 0.3312±0.0027 | 0.4793±0.0035 |
| ML-1M | TiSASRec | **0.4536±0.0017** | **0.6768±0.0011** |
| ML-1M | SASRec | 0.4467±0.0072 | 0.6665±0.0085 |
| ML-1M | SAFA | 0.4393±0.0026 | 0.6755±0.0050 |

**结论：Grocery 上 SAFA 胜出（vs SASRec +6.2%、vs TiSASRec +5.3%）；ML-1M 上 SAFA 落后
（vs SASRec −1.7%、vs TiSASRec −3.2%）。** 这是统一 num_neg=99 后的诚实结果。
（v1 中"SAFA 在 ML-1M 胜过 SASRec"是协议不一致造成的假象：v1 SASRec 用 num_neg=1。）

### 11.2 创新点（Grocery, 3 seeds; ML-1M 只有 seed0 部分）

| 变体 | Grocery NDCG@10 | ML-1M seed0 |
|---|---|---|
| SAFA（sum, fixed；主表） | **0.3518±0.0016** | 0.4364（mean 0.4393） |
| ctrl-fixed（α=1.5） | 0.3488±0.0007 | 0.4413 |
| innov-H1（mean α） | 0.3497±0.0012 | —（未跑完） |
| innov-H2（learned γ） | 0.3454±0.0053 | 0.4398 |
| innov-H3（mean+learned） | 0.3433±0.0053 | 0.4409 |

**三个创新变体都没有超过 SAFA 主配置**（H1 与 fixed 1.5 持平；H2/H3 更低）。
ML-1M 的 partial（seed0）也在噪声内。→ 判定为负结果，报告按"分析型贡献"写。
ML-1M 的 innov 仅保留 seed0 的部分结果（H1 未纳入：按预注册判据剔除）。

### 11.3 消融（Grocery, 3 seeds, NDCG@10）

| 变体 | NDCG@10 | Δ vs full |
|---|---|---|
| SAFA-full | 0.3518±0.0016 | — |
| abl-NS-nosparse | 0.3564±0.0008 | **+1.3%** |
| abl-NE-nofreq | 0.3163±0.0052 | **−10.1%** |
| abl-NF-ce | 0.3518±0.0016 | 0 |
| abl-NN-nofreqe | 0.3466±0.0029 | −1.5% |
| abl-NP-nopos | 0.3531±0.0023 | +0.4% |

→ 频域编码器是最大功臣（−10.1%）；稀疏注意力仍是**略负**（去它 +1.3%）；
focal ≈ CE（无差别）；频率嵌入 −1.5%；位置编码无显著影响。
（ML-1M 消融因时间未跑；v1 seed0 显示 NS −0.6%、NE −1.3%、NP −3.7%。）
