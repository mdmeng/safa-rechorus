#!/bin/bash
# ============================================================================
# run_exp_v2.sh —— SAFA v2 实验调度器
#   用法: bash run_exp_v2.sh <phase> [parallel]
#   phase: v2main | v2innov | v2abl | v2sens | v2pilot | all
#
# 与 v1 的差别（详见 notes/design_v2.md）：
#   1) 所有模型统一 num_neg=99（100 候选），否则 SAFA 与基线不是同一训练协议
#   2) 基线用框架原生 SASRec / TiSASRec（不再用自补 BERT4Rec）
#   3) 创新点 = H1 长度归一化 α + H2 逐序列分支门控 + H3 组合
#   4) 主配置按数据集用 dev 选：Grocery γ=0.1 ω=3；ML-1M γ=0.7 ω=5
#      （Grocery 的两个值来自 v1 sens 的 dev 指标：γ0.1 dev0.3577 > γ0.7 0.3462）
#   5) 全部结论 3 seeds
# ============================================================================
PHASE=${1:-all}
PAR=${2:-5}
RC=${RC:-$HOME/safa-rec/ReChorus}
SRC=$RC/src
P=${VENV:-$HOME/safa-rec/venv}/bin/python
LOGD=$RC/log
export PATH=/usr/lib/wsl/lib:$PATH
mkdir -p $LOGD
DS_ALL="Grocery_and_Gourmet_Food ML_1MTOPK"

pool() { while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done; }

# ---- 每数据集主配置（dev 选择）----
cfg_safa() { # cfg_safa <dataset>
  local ds=$1
  if [ "$ds" = "Grocery_and_Gourmet_Food" ]; then
    echo "--emb_size 64 --num_layers 1 --num_heads 2 --lr 1e-4 --l2 1e-5 --history_max 20 --dropout 0.5 --batch_size 256 --omega 3 --gamma 0.1 --alpha_mode global --focal_tau 6 --num_neg 99 --alpha_pool sum --gamma_mode fixed"
  else
    echo "--emb_size 64 --num_layers 1 --num_heads 2 --lr 1e-4 --l2 1e-5 --history_max 20 --dropout 0.5 --batch_size 256 --omega 5 --gamma 0.7 --alpha_mode global --focal_tau 6 --num_neg 99 --alpha_pool sum --gamma_mode fixed"
  fi
}
m_SASRec()   { echo "--emb_size 64 --num_layers 1 --num_heads 1 --lr 1e-4 --l2 1e-6 --history_max 20 --dropout 0 --num_neg 99"; }
m_TiSASRec() { echo "--emb_size 64 --num_layers 1 --num_heads 1 --lr 1e-4 --l2 1e-6 --history_max 20 --num_neg 99"; }

CODE_FILES="$SRC/models/sequential/SAFA.py $SRC/models/sequential/SASRec.py $SRC/models/sequential/TiSASRec.py $SRC/models/BaseModel.py $SRC/helpers/BaseRunner.py $SRC/helpers/SeqReader.py $SRC/helpers/BaseReader.py $SRC/utils/layers.py $SRC/utils/utils.py $SRC/main.py"
_missing=""; for _f in $CODE_FILES; do [ -f "$_f" ] || _missing="$_missing $_f"; done
[ -n "$_missing" ] && { echo "FATAL: 缺失文件:$_missing"; exit 1; }
CODE_HASH=$(cat $CODE_FILES | md5sum | cut -c1-8)
echo "code_hash=$CODE_HASH"

one() { # one <tag> <model> <dataset> <seed> <extra>
  local tag=$1 model=$2 ds=$3 seed=$4 extra=$5
  local name="${tag}__${ds}__seed${seed}"
  # 缓存键 = 代码hash + 该 run 的参数hash + 数据 pkl 签名
  # （只比 code hash 会在改了 cfg_safa/参数后静默复用旧结果）
  local cfg_hash dsig key
  cfg_hash=$(printf '%s' "$extra" | md5sum | cut -c1-8)
  dsig=$(stat -c '%s-%Y' "$RC/data/$ds/SeqReader.pkl" 2>/dev/null | md5sum | cut -c1-8)
  key="$CODE_HASH-$cfg_hash-$dsig"
  if [ -f "$LOGD/$name.lock" ] && kill -0 "$(cat "$LOGD/$name.lock" 2>/dev/null)" 2>/dev/null; then
    echo "  [skip] $name (lock)"; return
  fi
  if grep -q "Test After Training" "$LOGD/$name.txt" 2>/dev/null && \
     [ "$(cat "$LOGD/$name.hash" 2>/dev/null)" = "$key" ]; then
    echo "  [skip] $name (done)"; return
  fi
  rm -f "$LOGD/$name.txt" "$LOGD/$name.stdout" "$LOGD/$name.hash"
  echo "  [run ] $name"
  (
    echo "$BASHPID" > "$LOGD/$name.lock"
    cd $SRC && timeout 9000 "$P" main.py --model_name "$model" --dataset "$ds" \
      --path ../data/ --gpu 0 --random_seed "$seed" --model_path "../model/$model/$name.pt" \
      --num_workers 1 \
      --epoch 150 --early_stop 10 --check_epoch 5 --test_epoch 0 \
      --metric NDCG,HR --topk 5,10,20 --eval_batch_size 512 \
      --log_file ../log/$name.txt $extra > "$LOGD/$name.stdout" 2>&1
    rc=$?
    echo "$rc" > "$LOGD/$name.rc"
    if [ "$rc" -eq 0 ] && grep -q "Test After Training" "$LOGD/$name.txt" 2>/dev/null; then
      echo "$key" > "$LOGD/$name.hash"
    else
      rm -f "$LOGD/$name.txt" "$LOGD/$name.hash"
      echo "  [FAIL] $name rc=$rc"
    fi
    rm -f "$LOGD/$name.lock"
  ) &
}

# ---------- v2main：SAFA + SASRec + TiSASRec x 2ds x 3seeds（统一 num_neg=99） ----------
run_v2main() {
  echo "### v2main: 3 模型 x 2 数据集 x 3 seed (num_neg=99)"
  for ds in $DS_ALL; do
    for seed in 0 1 2; do
      one SASRec   SASRec   $ds $seed "$(m_SASRec)"         ; pool
      one TiSASRec TiSASRec $ds $seed "$(m_TiSASRec)"       ; pool
      one SAFA     SAFA     $ds $seed "$(cfg_safa $ds)"     ; pool
    done
  done
  wait
}

# ---------- v2innov：H1 / H2 / H3 / 对照 ----------
run_v2innov() {
  echo "### v2innov: H1 长度归一化 alpha / H2 逐序列 gamma 门控 / H3 组合 / ctrl-fixed (3 seed)"
  # 2x2 因子: (sum,fixed)=SAFA 主表; (mean,fixed)=innov-H1; (sum,learned)=innov-H2;
  # (mean,learned)=innov-H3; 另加 fixed alpha=1.5 对照 ctrl-fixed。
  # 注: per-head alpha 在 v1 已做过(与 fixed 1.5 持平)，v2 不再重复 → 省 6 个 run。
  for ds in $DS_ALL; do
    base="$(cfg_safa $ds)"
    for seed in 0 1 2; do
      one innov-H1      SAFA $ds $seed "$base --alpha_pool mean"                     ; pool
      one innov-H2      SAFA $ds $seed "$base --gamma_mode learned"                  ; pool
      one innov-H3      SAFA $ds $seed "$base --alpha_pool mean --gamma_mode learned"; pool
      one ctrl-fixed    SAFA $ds $seed "$base --alpha_mode fixed --alpha_init 1.5"  ; pool
    done
  done
  wait
}

# ---------- v2abl：组件消融（3 seed；full 复用主实验 SAFA） ----------
run_v2abl() {
  echo "### v2abl: 组件消融 (3 seed；full = v2main 的 SAFA；仅 Grocery)"
  for ds in Grocery_and_Gourmet_Food; do
    base="$(cfg_safa $ds)"
    for seed in 0 1 2; do
      one abl-NS-nosparse SAFA $ds $seed "$base --use_sparse 0"    ; pool
      one abl-NE-nofreq   SAFA $ds $seed "$base --use_freq 0"      ; pool
      one abl-NF-ce       SAFA $ds $seed "$base --loss_type ce"    ; pool
      one abl-NN-nofreqe  SAFA $ds $seed "$base --use_freq_emb 0"  ; pool
      one abl-NP-nopos    SAFA $ds $seed "$base --use_pos_emb 0"   ; pool
    done
  done
  wait
}

# ---------- v2abl_ml1m_s0：ML-1M 组件消融 seed0（5 run；full 复用 v2main 的 SAFA） ----------
run_v2abl_ml1m_s0() {
  echo "### v2abl_ml1m_s0: ML-1M 组件消融 seed 0（NS/NE/NF/NN/NP；full = v2main 的 SAFA）"
  for ds in ML_1MTOPK; do
    base="$(cfg_safa $ds)"
    one abl-NS-nosparse SAFA $ds 0 "$base --use_sparse 0"    ; pool
    one abl-NE-nofreq   SAFA $ds 0 "$base --use_freq 0"      ; pool
    one abl-NF-ce       SAFA $ds 0 "$base --loss_type ce"    ; pool
    one abl-NN-nofreqe  SAFA $ds 0 "$base --use_freq_emb 0"  ; pool
    one abl-NP-nopos    SAFA $ds 0 "$base --use_pos_emb 0"   ; pool
  done
  wait
}

# ---------- v2abl_ml1m_nenp_s12：ML-1M 消融 NE/NP 补 seeds 1,2（4 run） ----------
run_v2abl_ml1m_nenp_s12() {
  echo "### v2abl_ml1m_nenp_s12: ML-1M 消融 NE/NP 补 seeds 1,2（4 run）"
  for ds in ML_1MTOPK; do
    base="$(cfg_safa $ds)"
    for seed in 1 2; do
      one abl-NE-nofreq SAFA $ds $seed "$base --use_freq 0"      ; pool
      one abl-NP-nopos   SAFA $ds $seed "$base --use_pos_emb 0"  ; pool
    done
  done
  wait
}

# ---------- v2sens：gamma / omega 敏感性（Grocery，在 v2 主配置附近做） ----------
run_v2sens() {
  echo "### v2sens: gamma / omega 敏感性 (Grocery, 3 seed)"
  local gbase="--emb_size 64 --num_layers 1 --num_heads 2 --lr 1e-4 --l2 1e-5 --history_max 20 --dropout 0.5 --batch_size 256 --alpha_mode global --focal_tau 6 --num_neg 99 --alpha_pool sum --gamma_mode fixed"
  # 注意: γ=0.1(ω=3) 与 ω=3(γ=0.1) 就是主配置本身，已由 v2main 的
  # `SAFA__Grocery_and_Gourmet_Food__seedN` 跑出 3 seeds，这里不重复跑；汇总时
  # 从主表补入这两个点（避免同一配置出现两套"独立"数字被误读）。
  for seed in 0 1 2; do
    for g in 0.3 0.5 0.7 0.9; do
      one "sens-gamma$g" SAFA Grocery_and_Gourmet_Food $seed "$gbase --omega 3 --gamma $g" ; pool
    done
    for w in 1 5 7 9; do
      one "sens-omega$w" SAFA Grocery_and_Gourmet_Food $seed "$gbase --omega $w --gamma 0.1" ; pool
    done
  done
  wait
}

# ---------- v2pilot：快速冒烟（1 seed, Grocery）：验证 H1/H2 预测 ----------
run_v2pilot() {
  echo "### v2pilot: 1-seed Grocery —— 预测核对 (alpha 分布 / 门控分布)"
  local ds=Grocery_and_Gourmet_Food
  local base="$(cfg_safa $ds)"
  one SAFA       SAFA $ds 0 "$base"                                        ; pool
  one innov-H1   SAFA $ds 0 "$base --alpha_pool mean"                      ; pool
  one innov-H2   SAFA $ds 0 "$base --gamma_mode learned"                   ; pool
  one innov-H3   SAFA $ds 0 "$base --alpha_pool mean --gamma_mode learned" ; pool
  one ctrl-fixed SAFA $ds 0 "$base --alpha_mode fixed --alpha_init 1.5"    ; pool
  one SASRec     SASRec $ds 0 "$(m_SASRec)"                                ; pool
  wait
}

cd $SRC || exit 1
echo "START phase=$PHASE parallel=$PAR  $(date)"
case "$PHASE" in
  v2pilot) run_v2pilot ;;
  v2main)  run_v2main ;;
  v2innov) run_v2innov ;;
  v2abl)   run_v2abl ;;
  v2abl_ml1m_s0) run_v2abl_ml1m_s0 ;;
  v2abl_ml1m_nenp_s12) run_v2abl_ml1m_nenp_s12 ;;
  v2sens)  run_v2sens ;;
  all)     run_v2main; run_v2innov; run_v2abl; run_v2sens ;;
esac
echo "ALL SUBMITTED, waiting..."
wait
echo "FINISH $(date)"
