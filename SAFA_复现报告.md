# SAFA 顺序推荐模型的复现与机制分析
**——基于 ReChorus 框架的实验报告**

**课程**：机器学习理论 期末大作业　**组员**：朱海平（24334176）
**代码仓库**：https://github.com/mdmeng/safa-rechorus

---

## 摘要

本文在开源推荐框架 ReChorus 2.0 上复现了 IEEE TKDE 2026 的 SAFA 模型（Sequential Recommendation with Adaptive Sparse Attention and Frequency-Aware Encoding）。SAFA 以 α-entmax 自适应稀疏注意力抑制噪声交互，以频率感知编码建模序列的长短期偏好，并以简化 Focal Loss 训练。我们在框架内置的 Grocery_and_Gourmet_Food 与按框架 notebook 派生的 ML_1MTOPK（下称 ML-1M）两个数据集上，与框架原生序列模型 SASRec、TiSASRec 进行统一协议（所有模型 100 候选、3 个随机种子）的对比。在 Grocery 上 SAFA 取得最优 NDCG@10（0.3518±0.0016，相对 SASRec +6.2%）；在 ML-1M 上 SAFA 略低于两个基线。消融显示频域编码是主要增益来源（Grocery 上移除后 NDCG@10 下降 10.1%），稀疏注意力分支在本数据上略为负贡献，Focal Loss 与交叉熵等价。我们进一步诊断出论文自适应稀疏度 α 随序列长度漂移的现象，并先后尝试了 7 项改动（per-head α、长度归一化 α、逐序列 γ 门控、二者组合、dropout 双视图对比正则、逐频点可学频域增益、候选侧频率嵌入），均未超过基线，如实记为负结果。本报告最后对与论文预期不一致的观察给出协议、超参与机制层面的解释。

**关键词**：序列推荐；SAFA；α-entmax；频率感知编码；ReChorus；可复现性

## 1 背景

推荐系统是缓解信息过载的核心技术。实际系统中用户很少给出显式评分，可观测的只有点击、购买等隐式反馈：正例极少、未观测不等于不喜欢（假负例），并且曝光本身带有流行度偏差。序列推荐把用户的历史交互按时间排序、预测下一个可能交互的物品，是推荐系统的重要子领域。

基于自注意力的模型（如 SASRec）能建模长程依赖，但仍受两个问题困扰：一是交互序列中的误点击等噪声在注意力聚合中被放大；二是注意力权重通常经 softmax 归一化，对全部历史位置都分配非零质量，容易导致表征过平滑。SAFA（Cao 等，IEEE TKDE 2026）提出用 α-entmax 代替 softmax 得到稀疏注意力，并用沿序列维的 FFT 把交互序列分解为低频（长期稳定偏好）与高频（短期兴趣）分量，两者加权融合后再做前馈与残差。

本作业的任务是：以推荐系统为背景，从提供的论文列表（本作业选 SAFA，选题经课程论文范围确认）选择论文，在 ReChorus 推荐算法框架中复现，并在框架提供的至少两个数据集上与框架中至少两个同类别算法进行对比分析。

## 2 SAFA 的原理与复现实现

### 2.1 论文模型

SAFA 的输入是用户按时间排序的交互序列。每个位置 i 的嵌入由三部分组成：物品嵌入 v_i、位置嵌入 p_i 与物品出现频率嵌入 a_i，即 c_i = v_i + p_i + a_i。

稀疏注意力用 α-entmax 代替 softmax：α-entmax(z) = argmax_{p∈Δ} pᵀz + H_α(p)，其中 H_α 为 Rényi α-熵；α=1 退化为 softmax，α=2 为 sparsemax。注意力为 A_α = α-entmax(QKᵀ/√d)V，其中 Q=ReLU(CW_Q+b_Q)、K=V=C（只对 Q 做投影以节省参数）。自适应稀疏度 α = σ(W_α c̄ + b_α) + 1 ∈ (1,2)，其中 c̄ = Σ_i c_i 为序列表征之和，即稀疏度由每条序列的内容决定。

频率感知编码器沿序列维做实数 FFT，保留前 ω 个低频分量得到 LFC，把其余分量作为高频 HFC，再逆变换回时域：A_2 = LFC[X] + β·HFC[X]，β 可学习。最终融合为 X̂ = γA_1 + (1−γ)A_2，其中 A_1 是稀疏注意力分支经 FFN 与 LayerNorm 的输出，γ 是控制两分支配比的权重。之后接残差前馈与 LayerNorm，取末位置表征 x̃_l，与物品向量的内积经 softmax 得到预测。

损失采用简化 Focal Loss：L = −Σ_i (1−p_i)^τ log p_i，τ=6；其中 p_i 在 y_i=1 时为预测概率 ŷ_i，否则为 1−ŷ_i。

### 2.2 复现的工程实现

在 ReChorus 2.0 中新增 `SAFA.py`（框架用 glob 自动发现 `models/sequential/*.py`，无需注册）。主要实现要点：

（1）α-entmax 采用二分法求阈值；α 数值下限设为 1.05，避免 α→1 时指数 1/(α−1) 过大。

（2）用 valid mask 把 padding 从 c̄ 求和与 FFT 中剔除；FFT 前把序列固定零填充到 history_max=20，使频率栅格与 batch 内最大长度无关（频点数 F=11>ω=5）。

（3）ReChorus 的 Top-k 协议给每行 [target+num_neg 个负例] 的候选集，本实现把 softmax 与 Focal 施加在候选集上，主实验取 num_neg=99（100 候选），以近似论文的全库 softmax。

（4）ReChorus 的 init_weights 会重置 Linear 层的 bias，故在 apply 之后重设门控初值；当 num_layers>1 时在非末块加残差。

（5）为验证正确性编写了 selfcheck.py：共 11 组断言（T1–T11），覆盖 α 的初值与逐序列变化、α-entmax 的归一与稀疏性、padding 组成不变性、变体模型文件名唯一、H1/H2 新开关等，全部通过后方启动全量实验。

（6）调度脚本 run_exp_v2.sh 用“代码 hash + 参数 hash + 数据签名”做缓存键，81 个训练日志全部随仓库提供并附 .hash/.rc；四张结果表均可由这些日志独立复算，与结果文件一致。

### 2.3 机制诊断与创新尝试

论文 Eq.(7) 的 c̄ 是求和，W_α c̄ 的规模随序列长度增长，可能使 σ 饱和、自适应失效。实测：Grocery 上 SAFA 学到的 α 均值 1.676，按序列长度 1–4 / 5–9 / 10–14 / 15–20 分桶分别为 1.562 / 1.652 / 1.819 / 1.880（见 4.5 节）。据此提出：

H1（长度归一化 α）：c̄ 改为按有效长度取平均；

H2（逐序列分支门控）：把固定的 γ 换成 g=σ(W_g·mean_pool(h)+b_g)，X̂=gA_1+(1−g)A_2；

H3=H1+H2；并设固定 α=1.5 作对照。四个变体构成 (sum/mean α)×(fixed/learned γ) 的 2×2 因子设计。

同时，我们从理论上考察了 Focal Loss：在 100 候选的 softmax 下负例概率 ŷ_neg≈0.01，ŷ_neg^6≈1e−12，负例项几乎为零，损失退化为正例加权交叉熵。

此外，我们还做过其他几项尝试（详见 4.3.2 节）：per-head 可学习 α、DuoRec 式 dropout 双视图对比正则（CL-SAFA）、可学习逐频点频域增益（LFF）与候选侧频率嵌入；它们同样未超过基线，全部作为负结果记录。

## 3 实验设置

数据集：Grocery_and_Gourmet_Food 为 ReChorus 内置（14681 用户、8713 物品、151254 交互；dev/test 各 14681 行，每行带 99 个负例）。ML_1MTOPK 按框架自带的 MovieLens_1M notebook 派生：评分≥4 视为正反馈，5-core 过滤，按天数 80%/10%/10% 切分，重编号后 6032 用户、3125 物品；dev 有 214 个用户（2562 行）、test 226 个用户（2874 行），每行带 99 负例。

训练设置：所有模型统一 num_neg=99（100 候选）。早停依据 dev 的 NDCG@5（连续 10 轮不提升即停），epoch 上限 150。报告 3 个随机种子（0/1/2）的均值±样本标准差（ddof=1）。

SAFA 主配置：emb=64、1 层、2 头、dropout=0.5、lr=1e-4、l2=1e-5、batch=256、history_max=20、Focal τ=6、global α（sum）；Grocery 取 γ=0.1、ω=3（由 v1 在 dev 上的扫描选定），ML-1M 取 γ=0.7、ω=5（沿用 v1，未做进一步扫描）。基线 SASRec、TiSASRec 使用 ReChorus 官方 demo 超参并只多传 num_neg=99。

## 4 结果与分析

### 4.1 主对比

表 1 主对比——NDCG（3 seed，均值±标准差）

| 数据集 | 模型 | NDCG@5 | NDCG@10 | NDCG@20 |
|---|---|---|---|---|
| Grocery | **SAFA** | **0.3225±0.0017** | **0.3518±0.0016** | **0.3775±0.0010** |
| Grocery | TiSASRec | 0.3071±0.0015 | 0.3340±0.0010 | 0.3603±0.0008 |
| Grocery | SASRec | 0.3039±0.0027 | 0.3312±0.0027 | 0.3562±0.0028 |
| ML-1M | TiSASRec | **0.4099±0.0023** | **0.4536±0.0017** | **0.4856±0.0010** |
| ML-1M | SASRec | 0.4044±0.0065 | 0.4467±0.0072 | 0.4796±0.0050 |
| ML-1M | SAFA | 0.3930±0.0035 | 0.4393±0.0026 | 0.4760±0.0030 |

表 2 主对比——HR（3 seed，均值±标准差）

| 数据集 | 模型 | HR@5 | HR@10 | HR@20 |
|---|---|---|---|---|
| Grocery | **SAFA** | **0.4192±0.0018** | **0.5098±0.0018** | **0.6123±0.0007** |
| Grocery | TiSASRec | 0.3978±0.0024 | 0.4811±0.0024 | 0.5858±0.0025 |
| Grocery | SASRec | 0.3945±0.0025 | 0.4793±0.0035 | 0.5786±0.0030 |
| ML-1M | TiSASRec | **0.5420±0.0026** | **0.6768±0.0011** | 0.8026±0.0076 |
| ML-1M | SASRec | 0.5358±0.0063 | 0.6665±0.0085 | 0.7963±0.0013 |
| ML-1M | SAFA | 0.5314±0.0028 | 0.6755±0.0050 | **0.8198±0.0038** |

![图 1 主对比：两数据集上 SAFA 与基线的 NDCG@10 / HR@10](figures/fig_main.png)

由表 1、表 2：在 Grocery 上 SAFA 的六个指标（NDCG@5/10/20、HR@5/10/20）全部优于两基线，NDCG@10 0.3518 相对 TiSASRec 0.3340 与 SASRec 0.3312 分别高 5.3% 与 6.2%。在 ML-1M 上两项基线均优于 SAFA：TiSASRec 0.4536、SASRec 0.4467，SAFA 0.4393；只有在 HR@20 上 SAFA 最高（0.8198）。因此不能宣称 SAFA 在两个数据集上一致胜出；就本作业的协议，SAFA 的优势是数据集相关的。第 4.5 节给出解释。

### 4.2 消融

表 3 组件消融（Grocery，3 seed，NDCG@10）

| 变体 | NDCG@10 | 相对 SAFA-full |
|---|---|---|
| SAFA-full | 0.3518±0.0016 | — |
| 去稀疏注意力 NS | 0.3564±0.0008 | +1.31% |
| 去频域编码 NE | 0.3163±0.0052 | −10.09% |
| Focal→CE NF | 0.3518±0.0016 | 0.00% |
| 去频率嵌入 NN | 0.3466±0.0029 | −1.48% |
| 去位置编码 NP | 0.3531±0.0023 | +0.37% |

![图 2 消融（Grocery）](figures/fig_ablation_Grocery_and_Gourmet_Food.png)

频域编码器的移除在 Grocery 上造成 10.1% 的大幅下降，是 SAFA 的主要贡献来源；稀疏注意力在本配置下去掉略好（+1.3%），Focal 与 CE 完全一致，频率嵌入贡献 1.5%，位置编码在 Grocery 上影响很小（+0.4%，ML-1M 见下）。

**表 4 ML-1M 补充消融**（seed0 的 5 个变体；其中 NE、NP 又补充运行了 seeds 1、2，成为 3 seed；Focal→CE、频率嵌入、稀疏注意力仍只有 seed0 单点）

| 变体 | NDCG@10 | 相对 SAFA-full |
|---|---|---|
| SAFA-full（3 seed） | 0.4393±0.0026 | — |
| SAFA seed0 | 0.4364 | — |
| NE 去频域（3 seed） | 0.4265±0.0042 | −2.93%（3/3 为负） |
| NP 去位置（3 seed） | 0.4210±0.0020 | −4.17%（3/3 为负） |
| NS 去稀疏（seed0） | 0.4354 | −0.23% |
| NF focal→CE（seed0） | 0.4402 | +0.87% |
| NN 去频率嵌入（seed0） | 0.4377 | +0.30% |

在 ML-1M 上，去频域编码器（NE）NDCG@10 下降 2.93%、去位置编码（NP）下降 4.17%，按 seed 配对后 3/3 个 seed 均为负（NE 的配对差为 −0.0059/−0.0191/−0.0136，NP 为 −0.0132/−0.0220/−0.0197）。NE 与 Grocery 的 −10.1% 同向（量级小得多）；NP 在 Grocery 是 +0.4%，在 ML-1M 是 −4.17%，方向相反，提示其贡献依赖数据集（Grocery 序列短、位置信息弱只是可能解释，待验证）。NS 的 seed0 差值为 −0.23%，很小（Grocery 是 +1.3%）；NF 的 seed0 为 +0.87%（在 seed 噪声内，与“focal≈CE”一致）；NN +0.30% 同样在噪声内。除 NE、NP 外都是 seed0 单点，不能下强结论；n=3 也不做显著性声称（只报配对差值与方向）。另外，seed0 的 SAFA（0.4364）比 3-seed 均值（0.4393）低 0.0029（约 1.1 SD），所以以它为参照会略夸大正向的 Δ。

### 4.3 创新尝试与负结果

#### 4.3.1 第一轮：基于论文公式诊断的 H1/H2/H3（Grocery，3 seed）

表 5 第一轮创新变体（Grocery，3 seed，NDCG@10）

| 变体 | NDCG@10 |
|---|---|
| SAFA（sum, fixed） | 0.3518±0.0016 |
| ctrl-fixed α=1.5 | 0.3488±0.0007 |
| H1 mean α | 0.3497±0.0012 |
| H2 learned γ | 0.3454±0.0053 |
| H3 mean+learned | 0.3433±0.0053 |

![图 3 创新点对比（Grocery）](figures/fig_innovation.png)

三个变体均未超过 SAFA 主配置（相对 −0.6% 到 −2.4%），按事先约定的判定规则判为负结果，不能作为有效的精度增益贡献。但机制诊断支持这些改动的动机：α 确实随序列长度上升（1.562→1.880），mean-pool 使 α 与长度无关（1.716/1.769/1.794/1.729）；learned γ 的 g 均值 0.203、标准差 0.091、与长度相关 0.304。这些是“分析型”的发现：长度归一化消除了依赖却不提升精度；门控可以学但增益被固定 γ 的调参抵消。

#### 4.3.2 其余实际尝试（Grocery seed0 的预注册小样本试验）

除 H1/H2/H3 外，我们还实际尝试过以下四项改动，均未超过基线，一并记录：

（1）**per-head 可学习 α**（v1 阶段）。把 Eq.(7) 的逐序列标量 α 改为每个注意力头一个可学 α（W_α ∈ R^{H×d}）。在 v1 配置（γ=0.7、ω=5）下，Grocery seed0 的 test NDCG@10 为 0.3326，略高于论文式 global α 的 0.3265，但与固定 α=1.5 的 0.3335 持平；ML-1M seed0 为 0.4412，与固定 α 的 0.4413 相同。两个头确实学出了不同稀疏度（约 1.83 与 1.37），但精度没有增益，未成立。

（2）**CL-SAFA（DuoRec 式对比正则）**。训练时对同一 batch 做两次 dropout 前向，取末位置序列表征 his_vector 构造对称 InfoNCE（温度 0.1、损失权重 0.1），总损失 L = L_focal + 0.1·L_CL，推理无额外开销。Grocery seed0 的 dev NDCG@10 为 0.3887，较基线 0.3932 下降 1.14%，且 dev NDCG@5 与 HR@10 同步下降，判定为不通过。

（3）**LFF（可学习逐频点频域增益）**。把频率编码器的硬两段滤波放宽为逐频点可学增益：低频 bin 固定为 1、高频 8 个 bin 各一个增益（初始 0.5，即严格等价于原实现的初始化）。Grocery seed0 的 dev NDCG@10 为 0.3915，较基线低 0.43%，判定为不通过。

（4）**候选侧频率嵌入**。把物品出现频率嵌入同时加入候选打分侧（i_vec = i_emb + f_emb[freq_bucket]），使频率信号进入 Eq.(16) 的相似度计算。Grocery seed0 的 dev NDCG@10 为 0.3788，较基线低 3.66%，判定为不通过；与事前分析一致：同一张频率嵌入同时受历史侧与打分侧两路梯度作用，可能退化为无差别的流行度偏置。

注：per-head α 的对照来自 v1 配置（γ=0.7、ω=5）的 seed0；CL-SAFA、LFF、候选侧频率嵌入是按预注册门槛（dev NDCG@10 ≥ 0.3932×1.01 = 0.3971，且 dev NDCG@5 ≥ 0.3634、HR@10 ≥ 0.5551）判定的 Grocery seed0 的小样本试验，均未达到门槛，按约定未追加种子 1、2，记为负结果。所有小样本试验的 test 仅作旁证（CL-SAFA 0.3492、LFF 0.3488、候选侧频率嵌入 0.3413，基线 0.3509），未用于决策。

#### 4.3.3 调研过但未实施的想法

TiSAFA（把 TiSASRec 的时间间隔嵌入并入 SAFA）、importance-resampled 难负例、TiSRec 时间分段、AFSRec 频域数据增强、BSARec 高频增强、R-Drop 输出一致性正则、输出侧 α-entmax（PR-entmax 式）、`num_neg` 99→499 的协议体检。结合预期效果、已有相关工作与实现成本评估后，未纳入本轮实验。

#### 4.3.4 小结

共 7 项实际尝试（per-head α、H1、H2、H3、CL-SAFA、LFF、候选侧频率嵌入）均未超过对应基线，上述尝试均记录为负结果，未构成有效的精度增益方案；其正面价值在于：① 诊断出 α 的长度依赖并验证“消除依赖≠提升精度”；② 验证 learned γ 可替代手工 γ 但精度持平；③ 为“频域编码是主要贡献、稀疏注意力与 focal 无增益”的结论提供了侧面证据。

### 4.4 超参敏感性

以下均为 test NDCG@10（3 seed）。γ（ω=3）：0.1→0.3518、0.3→0.3460、0.5→0.3395、0.7→0.3328、0.9→0.3227，单调下降，γ=0.1 最好；ω（γ=0.1）：1→0.3423、3→0.3518、5→0.3435、7→0.3384、9→0.3355，ω=3 最好。如图 4。

![图 4 超参敏感性（Grocery）](figures/fig_sensitivity.png)

### 4.5 与论文预期不一致的结果：解释

本节对三处与论文预期不一致的结果给出分析。需要强调：这些并非实现错误——11 组自检断言全部通过，四张结果表可由随附日志独立复算且完全一致。下列解释均基于同一套实现的可复算数据。

（1）ML-1M 上 SAFA 低于两项基线。它与论文在该数据集上的结论相反，主要原因是训练协议与超参设置不同，而不是 SAFA 本身变差。在较早的 v1 协议中（SAFA 用 99 负例 softmax 近似、SASRec 用其标准的 1 负例 BPR），SAFA 的 NDCG@10 为 0.4382，高于 SASRec 的 0.4292，这正是论文式的“各模型用自己的标准训练方式”。为了让比较更公平，v2 把所有模型都统一为 num_neg=99，结果 SASRec 升到 0.4467、TiSASRec 达 0.4536，而 SAFA 仍在 0.4393。也就是说，是基线因更多负例而变强，不是 SAFA 变差；统一 99 负例是论文没有做过的受控变体。此外：ML-1M 上 SAFA 的 γ=0.7 未调优（论文 Table III 的 ML-1M 最优为 γ=0.9），而 Grocery 上 γ 从 0.7 调到 0.1 就带来约 7% 的提升（0.3283→0.3518），说明超参对结果影响很大；ML-1M 的数据口径也不同（5-core、rating≥4、按天切分后 test 仅 226 个用户、2874 行；论文为 6041 用户、999611 交互），评估还是 100 候选的 sampled 协议而非全库排名；此外 causal mask、√d_h 缩放、pre-norm、FFT 补到 20 等都是论文未写明、我们按 SASRec 惯例做出的实现选择。

（2）去掉稀疏注意力反而更好（+1.3%）。该结果与论文的 NS 消融方向相反，但机制上自洽：γ 越小越好（4.4 节的单调性），γ=0.1 时注意力分支只占 10% 的权重，去掉它只会略有增益（+1.3%）；v1 的 γ=0.7 下这个增益放大到 +5.8%；ML-1M 的 seed0 上 NS 为 −0.23%（v1 的 seed0 为 −0.6%），注意力作用很小。我们测得 Grocery 上 α 均值 1.68、接近 sparsemax，序列又短（多数少于 10 个物品），causal mask 下可注意的位置更少，注意力能贡献的信息有限；而频域分支提供了全局信息（NE −10.1%）。Grocery 并不在论文的 7 个数据集里，因此论文“NS 明显变差”的结论未在本数据上复现，属合理现象。α-entmax 的实现已通过数值单测（和为 1、α=2 时稀疏、α→1 时趋近 softmax），不是实现错误。

（3）Focal 与 CE 等价。这是论文 Eq.(17) 在 softmax 下的固有性质：τ=6、100 候选时 ŷ_neg^6≈1e−12，负例项几乎为零，损失退化为正例加权交叉熵。消融中 NF（CE）与 full 的 NDCG@10 同为 0.3518，与这一推导一致。公式实现由 T7 单测验证。

（4）其它：NN −1.5%（Grocery，3 seed）量级很小；NP 在 Grocery 为 +0.4%、在 ML-1M 为 −4.17%（3 seed、3/3 为负），提示位置编码的贡献依数据集而定（见 4.2 的 ML-1M 补充消融）；ω 最优为 3 而非 5。

综合来看，这三处不一致不应被读作“实现有误”或“SAFA 方法无效”：它们分别有协议、超参与数据口径上的对应解释，且都能在原始日志中复核。我们保留了每份完成 run 的训练日志与 .hash（代码 hash + 参数 hash + 数据签名）、.rc 退出码；结果表全部由脚本从 81 个日志自动解析生成，没有手工抄录；v1 的旧协议结果单独存放，不与 v2 混用。还需要指出，论文自己报告的优势量级也并不大，例如其表中 ML-1M 上 SAFA 的 HR@10 为 0.2897、最强基线 BSARec 为 0.2776（约 4% 相对）；我们在 Grocery 上 5%～6% 的相对优势与 ML-1M 上 1.7%～3.2% 的落后处于同一量级，说明该模型对数据和协议相当敏感，而不是一个在所有设置下都全面领先的方法。因此，本报告把“ML-1M 上未超过基线”作为报告结果，同时给出上面的解释；后续若按论文的每数据集超参与协议设置再作核验，才可能完全复现论文的数字。此外，论文没有公开官方代码，我们也无法逐项核对论文实现；causal mask、缩放 √d_h、pre-norm、FFT 补长等是我们在忠实于论文公式前提下的合理选择。

最后须说明另一面的公平性：Grocery 上 SAFA 的胜出有一部分来自其 γ/ω/lr 由 dev 按数据集选定，而基线沿用官方 demo 的固定超参（未做同等的 dev 搜索）。若要严格比较结构贡献，应给基线同等调参预算或统一调参流程。

## 5 局限

（1）评估为 100 候选 sampled，与论文的全库排名不同，数值不可直接对比；（2）ML-1M 上 SAFA 的 γ/ω 未调；ML-1M 消融只补了 NE、NP 两个变体的 3 seed，NS/NF/NN 仍为 seed0 单点，敏感性只在 Grocery 完成；ML-1M 的创新点只跑了 seed0 的部分变体（H2、H3、ctrl-fixed；H1 缺失）；（3）仅 3 个种子，标准差估计不稳，未做显著性检验；ML-1M 的 dev/test 只有 214/226 个用户；（4）α/g 诊断只用了 seed0；（5）调参预算不对等（见 4.5 末）；（6）未做的对照：同均值固定 α、打乱 α、causal mask 有/无、全库评估；（7）创新点部分：4.3.2 节的 4 项小样本试验只有 Grocery seed0 单次、按 dev 门槛判定为不通过、未追加种子；per-head α 的对照来自 v1 配置的 seed0。全部 7 项尝试均为负结果，未作为有效创新点。

## 6 结论

我们在 ReChorus 上复现了 SAFA，并在统一协议下与框架原生 SASRec、TiSASRec 比较：Grocery 上 SAFA 全面胜出，ML-1M 上略落后（4.5 节说明原因在协议与设置）。机制上：频域编码是主要贡献（Grocery −10.1%），稀疏注意力与 Focal 在本协议下未带来预期增益；自适应 α 存在长度依赖，长度归一化可以消除该依赖但未提升精度；learned γ 可以替代手工 γ 但精度持平。此外，共 7 项创新尝试（per-head α、H1/H2/H3、CL-SAFA、LFF、候选侧频率嵌入）均未超过基线，记录为负结果。这是一份“部分复现 + 机制分析 + 负结果”的研究报告。

## 参考文献

1. Cao W., Liu H., Yang X., et al. SAFA: Sequential Recommendation with Adaptive Sparse Attention and Frequency-Aware Encoding. IEEE TKDE, 2026, 38(7): 4627–4640.
2. Wang C., Ma W., Zhang M., et al. ReChorus: An Effective and Efficient Framework for Recommendation. 软件学报, 2022.
3. Kang W.-C., McAuley J. Self-Attentive Sequential Recommendation. ICDM, 2018.
4. Sun F., Liu J., Wu J., et al. BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer. CIKM, 2019.
5. Peters B., Niculae V., Martins A. F. T. Sparse Sequence-to-Sequence Models. ACL, 2019.
6. Li J., Wang Y., McAuley J. Time Interval Aware Self-Attention for Sequential Recommendation. CIKM, 2020.
7. Rendle S., Freudenthaler C., Gantner Z., et al. BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI, 2009.
8. He X., Deng K., Wang X., et al. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR, 2020.
9. Qiu R., Huang Z., Yin H., Wang Z. Contrastive Learning for Representation Degeneration Problem in Sequential Recommendation. WSDM, 2022.
10. Zhou K., Yu H., Zhao W. X., et al. Filter-enhanced MLP is All You Need for Sequential Recommendation. WWW, 2022.
11. Liang X., Wu L., Li J., et al. R-Drop: Regularized Dropout for Neural Networks. NeurIPS, 2021.

## 附录：小组分工

本作业由朱海平（学号 24334176）独立完成全部工作，包括：论文研读与理论设计、ReChorus 框架中 SAFA 的实现与自检、实验方案设计与调度、全部训练与结果分析、图表制作及报告撰写。代码仓库：https://github.com/mdmeng/safa-rechorus。
