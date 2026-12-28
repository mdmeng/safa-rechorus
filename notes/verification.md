# 结果可复算性说明

本文件说明如何从随附日志独立复算全部结果表。

## 数据链

1. `logs/<run>.txt`：ReChorus 完整训练日志（含逐 epoch dev 曲线、`Dev/Test After Training` 终检行）。
2. `code/parse_results.py <log目录> <输出目录>`：解析 `Test After Training` 行，按（数据集, 变体）聚合 3 个种子的均值与样本标准差（ddof=1），输出 `results/*.{md,csv,json}`。
3. `results/summary.json`：四张表（main/ablation/innovation/sensitivity）的聚合快照。

## 版本与完整性标记

- 每个 run 随附 `<run>.hash`：`代码hash-参数hash-数据pkl签名` 三段拼接，任一变化都会使缓存失效重跑（见 `code/run_exp_v2.sh` 的 `one()`）。
- `<run>.rc`：训练进程退出码，全部为 0。
- 当前代码 hash 见 `code/README.md` §10；ML-1M 消融的 9 个 run 使用同一实现的后续无行为差异版本（默认路径逐行等价，经代码核对）。

## 自检

`code/selfcheck.py`（11 组断言 T1–T11）：α 初值与逐序列变化、α-entmax 归一性/稀疏性/α→1 收敛、padding 组成不变性、变体权重文件名唯一性、H1/H2 开关初值等。运行方式见 `code/README.md` §6。

## 统计口径

- 主对比/消融/敏感性：3 个随机种子（0/1/2），mean±std（ddof=1）。
- 创新点小样本试验：seed0 单次，判定只使用 dev 指标（见 notes/innovation_pilot.md）。
- 评估协议：100 候选 sampled（dev/test 每行 99 个固定负例），非全库排名。
