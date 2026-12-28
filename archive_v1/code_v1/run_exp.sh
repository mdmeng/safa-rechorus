#!/bin/bash
# ============================================================================
# run_exp.sh —— SAFA 大作业实验调度器
#   用法: bash run_exp.sh <phase> [parallel]
#   phase: main | ablation | innov | sens | all
# 说明: 所有日志写入 $RC/log/, 便于后续 parse_results.py 汇总
# ============================================================================
PHASE=${1:-all}
PAR=${2:-3}
RC=/home/mdmeng/safa-rec/ReChorus
SRC=$RC/src
P=/home/mdmeng/safa-rec/venv/bin/python
LOGD=$RC/log
export PATH=/usr/lib/wsl/lib:$PATH
mkdir -p $LOGD
DS_ALL="Grocery_and_Gourmet_Food ML_1MTOPK"

# ---- 并发信号量 ----
pool() {
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
}

# ================= 官方/论文超参 =================
# SASRec: 严格照 ReChorus 官方 demo (docs/demo_scripts_results/Topk_Amazon.sh)，
# 该脚本未传 --dropout，故 dropout 取默认 0；写出来便于日志留痕。
m_SASRec() { echo "--emb_size 64 --num_layers 1 --num_heads 1 --lr 1e-4 --l2 1e-6 --history_max 20 --dropout 0"; }
# BERT4Rec: 我们自补的实现（框架只有 encoder 组件），超参取 BERT4Rec 原文的
# 2 层 / 2 头 / mask_prob 0.2，dropout 取原文常用的 0.2。
m_BERT4Rec() { echo "--emb_size 64 --num_layers 2 --num_heads 2 --lr 1e-4 --l2 1e-6 --history_max 20 --dropout 0.2 --mask_prob 0.2"; }
# SAFA 主配置（已由 tune/tune2 在 Grocery 上选定）:
#   论文 Table III / Eq.16-18: dim64, dropout0.5, batch256, l2 1e-5, focal tau=6,
#   alpha=global(论文 Eq.7), omega=5, gamma=0.7。
#   关键: num_neg=99 —— 论文 Eq.16 是对全库 softmax；ReChorus 默认 num_neg=1 时
#   训练候选集只有 2 个、focal(tau=6) 的负例项几乎无梯度(见报告分析)，
#   扩大到 100 候选后 SAFA 才与论文行为一致、并超过 SASRec。
#   lr=1e-4: 论文 Table III 是每数据集各自选 lr，这里在 Grocery 的验证集上选出。
m_SAFA()  { echo "--emb_size 64 --num_layers 1 --num_heads 2 --lr 1e-4 --l2 1e-5 --history_max 20 --dropout 0.5 --batch_size 256 --omega 5 --gamma 0.7 --alpha_mode global --focal_tau 6 --num_neg 99"; }

# 代码版本指纹：涵盖模型/框架/入口。任一文件缺失直接中止，避免 cat 缺失文件后
# md5sum 得到常量 d41d8cd9 使校验静默失效。
CODE_FILES="$SRC/models/sequential/SAFA.py $SRC/models/sequential/BERT4Rec.py \
$SRC/models/BaseModel.py $SRC/helpers/BaseRunner.py $SRC/utils/layers.py $SRC/main.py"
_missing=""
for _f in $CODE_FILES; do [ -f "$_f" ] || _missing="$_missing $_f"; done
if [ -n "$_missing" ]; then
  echo "FATAL: 代码指纹文件缺失:$_missing"; exit 1
fi
CODE_HASH=$(cat $CODE_FILES | md5sum | cut -c1-8)
echo "code_hash=$CODE_HASH"

one() { # one <tag> <model> <dataset> <seed> <extra>
  local tag=$1 model=$2 ds=$3 seed=$4 extra=$5
  local name="${tag}__${ds}__seed${seed}"
  # 互斥锁：同一 name 不允许两个进程同时跑（锁里存的是子 shell 的 PID）
  if [ -f "$LOGD/$name.lock" ] && kill -0 "$(cat "$LOGD/$name.lock" 2>/dev/null)" 2>/dev/null; then
    echo "  [skip] $name (lock pid=$(cat "$LOGD/$name.lock"))"; return
  fi
  # 幂等：仅当"跑完(含完整标记)"且"代码版本一致"才跳过
  if grep -q "Test After Training" "$LOGD/$name.txt" 2>/dev/null && \
     [ "$(cat "$LOGD/$name.hash" 2>/dev/null)" = "$CODE_HASH" ]; then
    echo "  [skip] $name (已完成且代码版本一致)"; return
  fi
  # 重跑前清掉旧日志：logging 是追加模式，不清会让旧结果残留在同一个 .txt 里
  rm -f "$LOGD/$name.txt" "$LOGD/$name.stdout" "$LOGD/$name.hash"
  echo "  [run ] $name"
  # 显式指定 model_path: extra_log_args 受 255 字节文件名上限限制无法容纳全部区分性
  # 超参，靠这里保证每个变体的权重文件唯一、并行时不互相覆盖。
  (
    echo "$BASHPID" > "$LOGD/$name.lock"
    cd $SRC && timeout 9000 "$P" main.py --model_name "$model" --dataset "$ds" \
      --path ../data/ --gpu 0 --random_seed "$seed" --model_path "../model/$model/$name.pt" \
      --epoch 150 --early_stop 10 --check_epoch 5 --test_epoch 0 \
      --metric NDCG,HR --topk 5,10,20 --eval_batch_size 512 \
      --log_file ../log/$name.txt $extra > "$LOGD/$name.stdout" 2>&1
    rc=$?
    echo "$rc" > "$LOGD/$name.rc"
    # 只有 rc=0 且日志含完整训练标记才算有效；崩溃/超时的日志一律删除，
    # 避免"旧 marker 残留 -> 被误判为成功"。
    if [ "$rc" -eq 0 ] && grep -q "Test After Training" "$LOGD/$name.txt" 2>/dev/null; then
      echo "$CODE_HASH" > "$LOGD/$name.hash"
    else
      rm -f "$LOGD/$name.txt" "$LOGD/$name.hash"
      echo "  [FAIL] $name rc=$rc"
    fi
    rm -f "$LOGD/$name.lock"
  ) &
}

run_main() {
  echo "### PHASE main: 3 模型 x 2 数据集 x 3 seed"
  for ds in $DS_ALL; do
    for seed in 0 1 2; do
      one SASRec   SASRec   $ds $seed "$(m_SASRec)"   ; pool
      one BERT4Rec BERT4Rec $ds $seed "$(m_BERT4Rec)" ; pool
      one SAFA     SAFA     $ds $seed "$(m_SAFA)"     ; pool
    done
  done
  wait
}

run_ablation() {
  echo "### PHASE ablation: SAFA 组件消融 (seed 0；full = 主实验 SAFA，复用其结果)"
  for ds in $DS_ALL; do
    base="$(m_SAFA)"
    one SAFA            SAFA $ds 0 "$base"                                        ; pool
    one abl-NS-nosparse SAFA $ds 0 "$base --use_sparse 0"                         ; pool
    one abl-NE-nofreq   SAFA $ds 0 "$base --use_freq 0"                           ; pool
    one abl-NF-ce       SAFA $ds 0 "$base --loss_type ce"                         ; pool
    one abl-NN-nofreqe  SAFA $ds 0 "$base --use_freq_emb 0"                       ; pool
    one abl-NP-nopos    SAFA $ds 0 "$base --use_pos_emb 0"                        ; pool
  done
  wait
}

run_innov() {
  echo "### PHASE innov: 创新点 P1 —— alpha 参数化对比 (seed 0；global = 主实验 SAFA，复用)"
  for ds in $DS_ALL; do
    base="$(m_SAFA)"
    one alpha-fixed1.5  SAFA $ds 0 "$base --alpha_mode fixed  --alpha_init 1.5"   ; pool
    one alpha-fixed1.8  SAFA $ds 0 "$base --alpha_mode fixed  --alpha_init 1.8"   ; pool
    one SAFA            SAFA $ds 0 "$base --alpha_mode global"                    ; pool
    one alpha-perhead   SAFA $ds 0 "$base --alpha_mode per_head"                  ; pool
  done
  wait
}

run_sens() {
  echo "### PHASE sens: 超参敏感性 gamma / omega (Grocery, seed 0)"
  base="$(m_SAFA)"
  for g in 0.1 0.3 0.5 0.7 0.9; do
    one "sens-gamma$g" SAFA Grocery_and_Gourmet_Food 0 "$base --gamma $g" ; pool
  done
  for w in 1 3 5 7 9; do
    one "sens-omega$w" SAFA Grocery_and_Gourmet_Food 0 "$base --omega $w" ; pool
  done
  wait
}

run_tune() {
  echo "### PHASE tune: SAFA 超参搜索 (Grocery, seed 0) —— 修 focal loss 后重选配置"
  base="--emb_size 64 --num_layers 1 --num_heads 2 --history_max 20 --dropout 0.5 --batch_size 256 --alpha_mode global"
  for lr in 1e-3 5e-4 1e-4; do
    for tau in 6 2; do
      one "tune-lr${lr}-tau${tau}" SAFA Grocery_and_Gourmet_Food 0 \
          "$base --lr $lr --l2 1e-5 --focal_tau $tau --omega 5 --gamma 0.7" ; pool
    done
  done
  # 普通交叉熵对照
  one "tune-lr1e-3-ce" SAFA Grocery_and_Gourmet_Food 0 \
      "$base --lr 1e-3 --l2 1e-5 --loss_type ce --omega 5 --gamma 0.7" ; pool
  one "tune-lr1e-4-ce" SAFA Grocery_and_Gourmet_Food 0 \
      "$base --lr 1e-4 --l2 1e-6 --loss_type ce --omega 5 --gamma 0.7" ; pool
  # 正则强度与头数（SAFA 首版收敛过快，排查是否 dropout 过强 / 容量不足）
  one "tune-drop02" SAFA Grocery_and_Gourmet_Food 0 \
      "--emb_size 64 --num_layers 1 --num_heads 2 --history_max 20 --dropout 0.2 --batch_size 256 --alpha_mode global --lr 5e-4 --l2 1e-5 --focal_tau 6 --omega 5 --gamma 0.7" ; pool
  one "tune-drop02-l2low" SAFA Grocery_and_Gourmet_Food 0 \
      "--emb_size 64 --num_layers 1 --num_heads 2 --history_max 20 --dropout 0.2 --batch_size 256 --alpha_mode global --lr 5e-4 --l2 1e-6 --focal_tau 6 --omega 5 --gamma 0.7" ; pool
  one "tune-l2-layers2" SAFA Grocery_and_Gourmet_Food 0 \
      "--emb_size 64 --num_layers 2 --num_heads 2 --history_max 20 --dropout 0.2 --batch_size 256 --alpha_mode global --lr 5e-4 --l2 1e-5 --focal_tau 6 --omega 5 --gamma 0.7" ; pool
  one "tune-h1-lr5e4-d02" SAFA Grocery_and_Gourmet_Food 0 \
      "--emb_size 64 --num_layers 1 --num_heads 1 --history_max 20 --dropout 0.2 --batch_size 256 --alpha_mode global --lr 5e-4 --l2 1e-5 --focal_tau 6 --omega 5 --gamma 0.7" ; pool
  wait
}

run_tune2() {
  echo "### PHASE tune2: SAFA @ Grocery —— 候选集大小 num_neg、gamma/omega、alpha 模式 (seed 0)"
  base="--emb_size 64 --num_layers 1 --num_heads 2 --history_max 20 --dropout 0.5 --batch_size 256 --alpha_mode global --lr 1e-4 --l2 1e-5 --focal_tau 6 --omega 5 --gamma 0.7"
  one t2-nn99-lr1e-4     SAFA Grocery_and_Gourmet_Food 0 "$base --num_neg 99" ; pool
  one t2-nn99-lr5e-4     SAFA Grocery_and_Gourmet_Food 0 "$base --num_neg 99 --lr 5e-4" ; pool
  one t2-nn99-gamma09    SAFA Grocery_and_Gourmet_Food 0 "$base --num_neg 99 --gamma 0.9" ; pool
  one t2-nn99-omega7     SAFA Grocery_and_Gourmet_Food 0 "$base --num_neg 99 --omega 7" ; pool
  one t2-nn99-drop02     SAFA Grocery_and_Gourmet_Food 0 "$base --num_neg 99 --dropout 0.2" ; pool
  one t2-nn99-ce         SAFA Grocery_and_Gourmet_Food 0 "$base --num_neg 99 --loss_type ce" ; pool
  one t2-nn99-perhead    SAFA Grocery_and_Gourmet_Food 0 "$base --num_neg 99 --alpha_mode per_head" ; pool
  one t2-nn1-perhead     SAFA Grocery_and_Gourmet_Food 0 "$base --alpha_mode per_head" ; pool
  wait
}

run_tune3() {
  echo "### PHASE tune3: SAFA @ ML_1MTOPK —— lr / alpha 模式 (seed 0)"
  base="--emb_size 64 --num_layers 1 --num_heads 2 --history_max 20 --dropout 0.5 --batch_size 256 --alpha_mode global --l2 1e-5 --focal_tau 6 --omega 5 --gamma 0.7 --num_neg 99"
  one t3-ml-lr1e-4  SAFA ML_1MTOPK 0 "$base --lr 1e-4" ; pool
  one t3-ml-lr5e-4  SAFA ML_1MTOPK 0 "$base --lr 5e-4" ; pool
  one t3-ml-perhead SAFA ML_1MTOPK 0 "$base --lr 1e-4 --alpha_mode per_head" ; pool
  one t3-ml-ce      SAFA ML_1MTOPK 0 "$base --lr 1e-4 --loss_type ce" ; pool
  wait
}

cd $SRC || exit 1
echo "START phase=$PHASE parallel=$PAR  $(date)"
case "$PHASE" in
  tune3)    run_tune3 ;;
  tune2)    run_tune2 ;;
  tune)     run_tune ;;
  main)     run_main ;;
  ablation) run_ablation ;;
  innov)    run_innov ;;
  sens)     run_sens ;;
  all)      run_main; run_ablation; run_innov; run_sens ;;
esac
echo "ALL SUBMITTED, waiting..."
wait
echo "FINISH $(date)"
echo "日志数: $(ls $LOGD/*.txt 2>/dev/null | wc -l)"
