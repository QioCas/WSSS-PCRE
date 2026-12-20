#!/usr/bin/env bash
# Full rerun with the PCRE paper configuration: query decoder 2 layers, tau_low=0.4, lambda2(w_seg2)=1.0.
# baseline -> eval -> PP1/PP2 sweep -> teacher caches -> PP3 full / shrink_only / barrier_only -> eval.
# Every step is skipped when its final output exists, so the script can simply be started again.
set -uo pipefail
trap '' HUP
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
D=$ROOT/experiments/paper_config_20261215
export PYTHON="${PYTHON:-python}"
cd "$ROOT"
exec 9> "$D/.lock"; flock -n 9 || { echo "queue already running"; exit 1; }
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$D/queue.log"; }
die(){ log "STOPPED: $*"; echo "STOPPED: $*" >> "$D/RESULTS.txt"; exit 1; }
wait_gpu(){ local free; while :; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "${free:-0}" -ge "$1" ] && return; log "waiting for GPU memory: free=${free:-?} need=$1 MiB"; sleep 120; done; }
step(){ # step NAME DONE_FILE MIN_FREE_MIB command...
  local n=$1 done_file=$2 mem=$3 t; shift 3
  [ -s "$done_file" ] && { log "SKIP $n (done)"; return 0; }
  for t in 1 2 3; do wait_gpu "$mem"; log "START $n try=$t"; "$@" > "$D/logs/${n}_try$t.log" 2>&1; log "END $n try=$t exit=$?"
    [ -s "$done_file" ] && return 0; sleep 60; done; return 1; }
train_once(){ # NAME SHRINK BARRIER CACHE ; links the final checkpoint/log on success
  local n=$1 ck
  bash train_voc_sam_pcre.sh --query_decoder_layers 2 --prog_low_t 0.4 --w_seg2 1.0 \
    --enable_sam_shrinkage "$2" --enable_sam_crme_barrier "$3" --sam_cache_dir "$4" \
    --work_dir "$D/train/$n" --wandb_name "paper_$n" || return 1
  ck=$(ls -t "$D/train/$n"/*/*/checkpoints/model_iter_20000.pth | head -1) && [ -s "$ck" ] || return 1
  cp "$(dirname "$(dirname "$ck")")/train.log" "$D/final/$n.train.log" && ln -sfn "$ck" "$D/final/$n.pth"; }
evaluate(){ step "eval_$1" "$D/eval/$1/out/$1/metrics.json" 8000 "$PYTHON" "$D/eval_run.py" "$1" "$D/final/$1.pth" "$D/final/$1.train.log" 2 \
  && grep -h "^RESULT" "$D"/logs/eval_$1_try*.log | tail -1 >> "$D/RESULTS.txt"; }
mkdir -p "$D"/{logs,final,eval,train,cache,empty_sam_cache}
CODE="scripts/train_voc_sam_pcre.py train_voc_sam_pcre.sh engine model utils datasets/voc.py datasets/transforms.py tools/infer_voc_checkpoint_pair.py scripts/cache_decoder_teacher.py scripts/cache_representation_targets.py"
[ -d "$D/code_snapshot" ] || { mkdir "$D/code_snapshot"; cp -r --parents $CODE "$D/code_snapshot/"; }
check_code(){ for f in $CODE; do diff -rq -x __pycache__ "$f" "$D/code_snapshot/$f" >> "$D/queue.log" || log "WARNING code changed since queue start: $f"; done; }
log "QUEUE START pid=$$"; check_code

step train_baseline "$D/final/baseline.train.log" 17000 train_once baseline False False "$D/empty_sam_cache" || die "baseline training"
evaluate baseline || die "baseline evaluation"
step sweep_pp1_pp2 "$D/sweep/sweep_results.json" 8000 "$PYTHON" "$D/run_sweep.py" --save_best_masks --out_dir "$D/sweep" \
  --base_masks "$D/eval/baseline/out/baseline/crf/masks" || log "FAILED sweep (continuing)"
[ -s "$D/sweep/sweep_results.json" ] && "$PYTHON" -c "
import json;s=json.load(open('$D/sweep/sweep_results.json'));print('SWEEP',json.dumps({'base':s['base_miou'],'pp1':s['pp1_best'],'pp2':s['pp2_top5'][0]}))" >> "$D/RESULTS.txt"

"$PYTHON" "$D/make_plans.py" "$D/eval/baseline" "$D/cache" || die "cache plans"
step cache_teacher "$D/cache/teacher_crf/summary.json" 10000 "$PYTHON" scripts/cache_decoder_teacher.py --plan "$D/cache/plan_teacher.json" --output "$D/cache/teacher_crf" || die "teacher cache"
step cache_reliable "$D/cache/reliable/summary.json" 10000 "$PYTHON" scripts/cache_representation_targets.py --plan "$D/cache/plan_sam.json" --output "$D/cache/reliable" --kind reliable || die "reliable cache"
step cache_sam "$D/cache/sam/summary.json" 10000 "$PYTHON" scripts/cache_representation_targets.py --plan "$D/cache/plan_sam.json" --output "$D/cache/sam" --kind sam --reliable "$D/cache/reliable" || die "SAM cache"

for cfg in "pp3_full True True" "pp3_shrink_only True False" "pp3_barrier_only False True"; do
  set -- $cfg; check_code
  step "train_$1" "$D/final/$1.train.log" 17000 train_once "$1" "$2" "$3" "$D/cache/sam/labels" || { log "FAILED training $1"; echo "FAILED $1" >> "$D/RESULTS.txt"; continue; }
  evaluate "$1" || { log "FAILED evaluation $1"; echo "FAILED eval $1" >> "$D/RESULTS.txt"; }
done
log "QUEUE DONE"; echo "QUEUE DONE $(date '+%F %T')" >> "$D/RESULTS.txt"
