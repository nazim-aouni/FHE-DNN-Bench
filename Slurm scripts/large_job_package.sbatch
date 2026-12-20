#!/bin/bash
# "Large job package": the Table 2 rows that need more than the c2 nodes' ~102 GB
# (CIFAR-10, Tiny ImageNet, ImageNet) on Orion, Orbit, ANT-ACE and Fhelipe.
#
#   sbatch "Slurm scripts/large_job_package.sbatch"
#
# This small job (1 CPU, 4 GB) submits one whole-node job per (compiler, row), in the
# priority order Orion, Orbit, ANT-ACE, Fhelipe (longest rows first within each):
#   - Orion: the 10 non-MNIST rows of configs/sweeps/orion-table2.yaml that have no record
#     yet in results/raw/orion/ (orion_table2.sbatch, the sweep's memory; a row Slurm
#     cannot place above 384G, or that runs out of memory at the top of the ladder, is
#     rerun with keys on disk, ORION_IO_MODE=save, at 384G);
#   - ANT-ACE, Fhelipe, Orbit: configs/sweeps/table2-others-large.yaml (table2_job.sbatch).
# ImageNet rows (ResNet-34/50, a single inference each) ask for IMAGENET_MEM (1000G) on
# every compiler. The package watches the jobs, resubmits a row that ran out of memory one
# step up the ladder below (and a request Slurm refuses one step down), and at the end
# aggregates the results and writes results/aggregated/table2_compilers.md.
# Rows a compiler does not support are not submitted: they get an "unsupported" record
# with the reason (shown as a remark in table2_compilers.md). Records already
# in results/raw/<compiler>/ are skipped, so resubmitting the package resumes.
# Env: COMPILERS (default "orion ant_ace fhelipe": Orbit is run separately, only
#      with COMPILERS=orbit, once a full Gurobi licence is set up), FORCE=1 (rerun recorded rows),
#      RETRY_FAILED=1 (resubmit rows whose record is not "ok"),
#      BIG_OPTS (extra sbatch options for the row jobs), MEM_LADDER, IMAGENET_MEM.
#SBATCH --job-name=large_job_package
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/%x-%j.out
set -o pipefail   # no -u: bash 4.2 calls empty associative arrays unbound
: "${REPO:=${SLURM_SUBMIT_DIR:-$PWD}}"
: "${COMPILERS:=orion ant_ace fhelipe}"   # Orbit only when asked for explicitly
cd "$REPO"
export REPO SWEEP=$REPO/configs/sweeps/table2-others-large.yaml OUT=${OUT:-$REPO/results/raw}
ORION_SWEEP=$REPO/configs/sweeps/orion-table2.yaml
IMAGENET_MEM=${IMAGENET_MEM:-1000G}             # ResNet-34/50, every compiler
PRIORITY=(orion orbit ant_ace fhelipe)   # submission order
mkdir -p logs
PY=${LIST_PY:-$SCRATCH/envs/fhe-orion/bin/python}
read -r -a ladder <<< "${MEM_LADDER:-64G 128G 384G 700G 1400G}"
read -r -a big <<< "${BIG_OPTS:-}"
err=$(mktemp)
log() { echo "[$(date '+%F %T')] $*"; }

step_of() {  # first ladder step with at least this much memory
    local i want=$(_gib "$1")
    for i in "${!ladder[@]}"; do (( $(_gib "${ladder[$i]}") >= want )) && { echo "$i"; return; }; done
    echo $(( ${#ladder[@]} - 1 ))
}
_gib() { local v=${1%[GgTt]}; [[ $1 == *[Tt] ]] && echo $((v * 1024)) || echo "$v"; }

# submit <kind> <idx> <comp> <label> <ladder step> [force] [lowest step] [io]: prints
# "<job id> <mem> <io>", stepping down the ladder (not below the lowest step) while Slurm
# refuses the request. kind: orion (orion_table2.sbatch), fdb (fhe-dnn-bench harness job,
# table2_job.sbatch).
# force=1 reruns a recorded row. io=save (Orion only) keeps keys and diagonals on disk;
# an Orion request refused above 384G goes to disk mode at 384G.
submit() {
    local kind=$1 idx=$2 comp=$3 label=$4 s=$5 force=${6:-${FORCE:-}} floor=${7:-0} io=${8:-} id
    [[ $io == - ]] && io=
    while (( s >= floor )); do
        MEM=${ladder[$s]}
        case $kind in
        orion)
            id=$(sbatch --parsable --mem="$MEM" "${big[@]}" --job-name="t2l-orion-$label" \
                --export=ALL,SWEEP="$ORION_SWEEP",INDEX="$idx",ORION_IO_MODE="$io",FORCE="$force" \
                "Slurm scripts/orion_table2.sbatch" 2>"$err") ;;
        *)
            id=$(sbatch --parsable --mem="$MEM" "${big[@]}" --job-name="t2l-$comp-$label" \
                --export=ALL,COMPILER="$comp",INDEX="$idx",FORCE="$force" \
                "Slurm scripts/table2_job.sbatch" 2>"$err") ;;
        esac
        if [[ -n $id ]]; then echo "$id $MEM ${io:--}"; return 0; fi
        log "  $comp $label: --mem=$MEM ${io} refused: $(tr '\n' ' ' < "$err")" >&2
        if [[ $kind == orion && -z $io && $(_gib "$MEM") -gt 384 ]]; then
            io=save; s=$(step_of 384G); floor=0     # no node that large: keys on disk, 384G
        else
            s=$((s - 1))
        fi
    done
    return 1
}

# merge_ladder <mem...>: add the rows' own requests to the ladder (sorted, unique), so
# each row starts at exactly its request and steps up from there.
merge_ladder() {
    local m all=("${ladder[@]}" "$@")
    mapfile -t ladder < <(for m in "${all[@]}"; do echo "$(_gib "$m") $m"; done | sort -n -u -k1,1 | awk '{print $2}')
}
# One line per job: kind, index, compiler, label, memory, record file; sorted by the
# PRIORITY order (stable, so each compiler keeps its longest-first row order).
want() { [[ -z ${COMPILERS:-} || " $COMPILERS " == *" $1 "* ]]; }
jobs_list=$(
    if want orion; then
        "$PY" scripts/run_all.py --sweep "$ORION_SWEEP" --dry-run 2>/dev/null |
            "$PY" -c '
import sys, yaml
mem = yaml.safe_load(open(sys.argv[1])).get("slurm_mem", {})
small = {"t2_mlp_mnist", "t2_lola_mnist", "t2_lenet5_mnist"}
for idx, run_id in enumerate(l.strip() for l in sys.stdin):
    bench = run_id.split("__")[1]
    if run_id and bench not in small:
        m = mem.get(bench, mem.get("default", "384G"))
        print(f"orion\t{idx}\torion\t{bench}\t{m}\t{sys.argv[2]}/orion/{run_id}.json")
' "$ORION_SWEEP" "$OUT"
    fi
    "$PY" scripts/list_jobs.py "$SWEEP" --record-unsupported "$OUT" |
        awk -F'\t' -v out="$OUT" '{print "fdb\t" $1 "\t" $3 "\t" $4 "\t" $5 "\t" out "/" $3 "/" $2 ".json"}'
)
jobs_list=$(awk -F'\t' -v OFS='\t' -v im="$IMAGENET_MEM" -v pr="${PRIORITY[*]}" '
    BEGIN { n = split(pr, p, " "); for (i = 1; i <= n; i++) rank[p[i]] = i }
    NF { if ($4 ~ /imagenet/) $5 = im; print (($3 in rank) ? rank[$3] : 99), $0 }' <<< "$jobs_list" |
    sort -s -n -k1,1 | cut -f2-)
# shellcheck disable=SC2046
merge_ladder $(cut -f5 <<< "$jobs_list" | sort -u)
log "memory ladder: ${ladder[*]}"
status_of() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" "$1" 2>/dev/null || echo none; }
declare -A job step row kindof recof iom
while IFS=$'\t' read -r kind idx comp label mem rec; do
    [[ -n $idx ]] || continue
    want "$comp" || continue
    # A recorded row is not submitted again (its job would only skip it). RETRY_FAILED=1
    # resubmits rows whose record is not "ok"; FORCE=1 reruns everything.
    force=${FORCE:-}
    st=$(status_of "$rec")
    if [[ $st != none && -z $force ]]; then
        if [[ $st == ok || -z ${RETRY_FAILED:-} ]]; then
            log "  $comp $label: recorded ($st), not submitted"; continue
        fi
        force=1
    fi
    s=$(step_of "$mem")
    if out=$(submit "$kind" "$idx" "$comp" "$label" "$s" "$force"); then
        read -r id MEM io <<< "$out"
        job[$id]=$idx; step[$id]=$(step_of "$MEM"); row[$id]="$comp $label"; kindof[$id]=$kind
        recof[$id]=$rec; iom[$id]=$io
        log "  $(printf '%-8s %-34s --mem=%-5s %-4s job %s' "$comp" "$label" "$MEM" "${io#-}" "$id")"
    else
        log "  $comp $label: not submitted"
    fi
done <<< "$jobs_list"
log "large job package: ${#job[@]} row jobs submitted"

# Watch: a row that ran out of memory (Slurm state OUT_OF_MEMORY, or a record with status
# "oom" when the run was killed) is resubmitted one ladder step up, with FORCE=1.
while (( ${#job[@]} > 0 )); do
    sleep 600
    for id in "${!job[@]}"; do
        squeue -h -j "$id" 2>/dev/null | grep -q . && continue
        state=$(sacct -n -X -j "$id" -o State%30 2>/dev/null | head -1 | tr -d ' ')
        read -r comp label <<< "${row[$id]}"
        idx=${job[$id]}; s=${step[$id]}; kind=${kindof[$id]}; rec=${recof[$id]}; io=${iom[$id]}
        unset "job[$id]" "step[$id]" "row[$id]" "kindof[$id]" "recof[$id]" "iom[$id]"
        status=$(status_of "$rec")
        if [[ $state == OUT_OF_MEMORY* || $status == oom ]]; then
            next=$((s + 1)) nio=$io
            # Orion at the top of the ladder: once more with keys on disk, at 384G.
            if (( next >= ${#ladder[@]} )) && [[ $kind == orion && $io == - ]]; then
                next=$(step_of 384G) nio=save
            fi
            if (( next < ${#ladder[@]} )) && { (( next > s )) || [[ $nio != "$io" ]]; } &&
               out=$(submit "$kind" "$idx" "$comp" "$label" "$next" 1 "$next" "$nio"); then
                read -r nid MEM nio <<< "$out"
                job[$nid]=$idx; step[$nid]=$(step_of "$MEM"); row[$nid]="$comp $label"
                kindof[$nid]=$kind; recof[$nid]=$rec; iom[$nid]=$nio
                log "  $comp $label: job $id ran out of memory; resubmitted with --mem=$MEM ${nio#-} as $nid"
                continue
            fi
        fi
        log "  $comp $label: job $id ended $state, record status: $status"
    done
done
log "all row jobs ended"
source "$SCRATCH/envs/fhe-orion/bin/activate"
python scripts/aggregate.py --raw "$OUT" || true
python scripts/compare_table2.py --raw "$OUT/orion" --all-compilers || true
log "large job package done: results/aggregated/table2_compilers.md"
