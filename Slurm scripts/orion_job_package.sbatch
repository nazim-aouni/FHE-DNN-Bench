#!/bin/bash
# "Orion job package": Orion on the Table 2 rows other than ImageNet, i.e. MNIST (MLP,
# LoLA, LeNet), CIFAR-10 (AlexNet, VGG-16, ResNet-20, ReLU and SiLU) and Tiny ImageNet
# (MobileNet, ResNet-18). ResNet-34/50 (ImageNet, keys on disk) are left to
# submit_orion_table2.sh.
#
#   sbatch "Slurm scripts/orion_job_package.sbatch"
#
# This small job (1 CPU, 4 GB) submits one whole-node job per row
# (orion_table2.sbatch) with the row's memory from configs/sweeps/orion-table2.yaml:
#   rows needing <= SMALL_MAX_MEM (96G) -> SMALL_OPTS (default: the c2 reservation,
#                                          28 cores, ~102 GB), the compute partition if refused
#   the others                          -> the compute partition (BIG_OPTS)
# It watches them, resubmits a row that ran out of memory one step up the ladder
# 16G -> 64G -> 128G -> 384G -> 700G -> 1400G (FORCE=1), and with its keys and diagonals on disk
# (ORION_IO_MODE=save, 384G) once the ladder is exhausted or Slurm refuses the memory.
# At the end it aggregates and writes results/aggregated/table2_vs_paper.md.
#
# Rows already recorded in results/raw/orion/ are not submitted again (resubmitting the
# package resumes). RETRY_FAILED=1 resubmits the rows whose record is not "ok";
# FORCE=1 reruns every row. ROWS="t2_vgg16_cifar10_relu t2_resnet18_tiny_silu" limits
# the package to those rows.
#SBATCH --job-name=orion_job_package
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/%x-%j.out
set -o pipefail   # no -u: bash 4.2 calls empty associative arrays unbound
: "${REPO:=${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
: "${ORION_VENV:=$SCRATCH/envs/fhe-orion}"
export REPO ORION_VENV SWEEP=$REPO/configs/sweeps/orion-table2.yaml OUT=${OUT:-$REPO/results/raw}
mkdir -p logs
PY=$ORION_VENV/bin/python
[[ -x $PY ]] || { echo "no Orion environment at $ORION_VENV (setup_orion.sh)" >&2; exit 1; }
read -r -a ladder <<< "${MEM_LADDER:-16G 64G 128G 384G 700G 1400G}"
read -r -a small_opts <<< "${SMALL_OPTS---reservation=c2 --cpus-per-task=28}"
read -r -a big_opts <<< "${BIG_OPTS:-}"
SMALL_MAX_MEM=${SMALL_MAX_MEM:-96}
err=$(mktemp)
log() { echo "[$(date '+%F %T')] $*"; }
step_of() {  # first ladder step with at least this much memory
    local i want=$(_gib "$1")
    for i in "${!ladder[@]}"; do (( $(_gib "${ladder[$i]}") >= want )) && { echo "$i"; return; }; done
    echo $(( ${#ladder[@]} - 1 ))
}
_gib() { local v=${1%[GgTt]}; [[ $1 == *[Tt] ]] && echo $((v * 1024)) || echo "$v"; }
status_of() {
    "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" "$OUT/orion/$1.json" 2>/dev/null || echo none
}

# submit <idx> <bench> <ladder step> <io mode> <force>: prints "<job id> <mem> <io>".
# Small rows try the small nodes first; a refused request steps down the ladder, and
# below 384G the row goes to disk mode at 384G.
submit() {
    local idx=$1 bench=$2 s=$3 io=$4 force=$5 id place
    while :; do
        MEM=${ladder[$s]}
        place=("${big_opts[@]}")
        (( $(_gib "$MEM") <= SMALL_MAX_MEM )) && place=("${small_opts[@]}")
        for try in 1 2; do
            if id=$(sbatch --parsable --export=ALL,INDEX="$idx",ORION_IO_MODE="$io",FORCE="$force" \
                    --mem="$MEM" "${place[@]}" --job-name="orion-t2-$bench" \
                    "Slurm scripts/orion_table2.sbatch" 2>"$err"); then
                echo "$id $MEM ${io:--}"; return 0
            fi
            log "  $bench: --mem=$MEM ${place[*]} refused: $(tr '\n' ' ' < "$err")" >&2
            place=("${big_opts[@]}")      # small nodes refused: try the compute partition
        done
        if [[ -z $io && $(_gib "$MEM") -gt 384 ]]; then
            io=save; s=$(step_of 384G)    # no node that large: keys on disk, 384G
        elif (( s > 0 )); then
            s=$((s - 1))
        else
            return 1
        fi
    done
}

# merge_ladder <mem...>: add the rows' own requests to the ladder (sorted, unique), so
# each row starts at exactly its request and steps up from there.
merge_ladder() {
    local m all=("${ladder[@]}" "$@")
    mapfile -t ladder < <(for m in "${all[@]}"; do echo "$(_gib "$m") $m"; done | sort -n -u -k1,1 | awk '{print $2}')
}
# shellcheck disable=SC2046
merge_ladder $("$PY" -c 'import sys, yaml; print(*set(yaml.safe_load(open(sys.argv[1])).get("slurm_mem", {}).values()))' "$SWEEP")
log "memory ladder: ${ladder[*]}"
declare -A job step name iom
mapfile -t runs < <("$PY" scripts/run_all.py --sweep "$SWEEP" --dry-run 2>/dev/null)
for idx in "${!runs[@]}"; do
    run_id=${runs[$idx]}
    bench=${run_id#orion__}; bench=${bench%%__*}
    [[ $bench == *imagenet* ]] && continue
    [[ -n ${ROWS:-} && " $ROWS " != *" $bench "* ]] && continue
    st=$(status_of "$run_id")
    force=${FORCE:-}
    if [[ $st != none && -z $force ]]; then
        if [[ $st == ok || -z ${RETRY_FAILED:-} ]]; then
            log "  $bench: recorded ($st), not submitted"; continue
        fi
        force=1
    fi
    mem=$("$PY" -c 'import sys, yaml
m = yaml.safe_load(open(sys.argv[1])).get("slurm_mem", {})
print(m.get(sys.argv[2], m.get("default", "384G")))' "$SWEEP" "$bench")
    if out=$(submit "$idx" "$bench" "$(step_of "$mem")" "" "$force"); then
        read -r id MEM io <<< "$out"
        job[$id]=$idx; step[$id]=$(step_of "$MEM"); name[$id]=$bench; iom[$id]=${io#-}
        log "  $(printf '%-26s --mem=%-5s %-4s job %s' "$bench" "$MEM" "${io#-}" "$id")"
    else
        log "  $bench: not submitted"
    fi
done
log "orion job package: ${#job[@]} row jobs submitted"

while (( ${#job[@]} > 0 )); do
    sleep 600
    for id in "${!job[@]}"; do
        squeue -h -j "$id" 2>/dev/null | grep -q . && continue
        state=$(sacct -n -X -j "$id" -o State%30 2>/dev/null | head -1 | tr -d ' ')
        idx=${job[$id]}; s=${step[$id]}; bench=${name[$id]}; io=${iom[$id]}
        unset "job[$id]" "step[$id]" "name[$id]" "iom[$id]"
        st=$(status_of "${runs[$idx]}")
        if [[ $state == OUT_OF_MEMORY* || $st == oom ]]; then
            next=$((s + 1)) nio=$io
            if (( next >= ${#ladder[@]} )) && [[ -z $io ]]; then
                next=$(step_of 384G) nio=save
            fi
            if (( next < ${#ladder[@]} )) && { (( next > s )) || [[ $nio != "$io" ]]; } &&
               out=$(submit "$idx" "$bench" "$next" "$nio" 1); then
                read -r nid MEM nio <<< "$out"
                job[$nid]=$idx; step[$nid]=$(step_of "$MEM"); name[$nid]=$bench; iom[$nid]=${nio#-}
                log "  $bench: job $id ran out of memory; resubmitted --mem=$MEM ${nio#-} as $nid"
                continue
            fi
        fi
        log "  $bench: job $id ended $state, record status: $st"
    done
done
log "all row jobs ended"
source "$ORION_VENV/bin/activate"
python scripts/aggregate.py --raw "$OUT" || true
python scripts/compare_table2.py --raw "$OUT/orion" || true
log "orion job package done: results/aggregated/table2_vs_paper.md"
