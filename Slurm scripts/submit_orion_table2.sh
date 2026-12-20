#!/bin/bash
# Submit Table 2 of the Orion paper on Jubail: one job per row, each with the memory
# given in the sweep (slurm_mem), then the aggregation once every row has ended.
# Run setup_orion.sh once before the first submission (it also downloads the datasets
# and the torchvision weights). The networks with trained weights need them first:
# submit_train_table2.sh (or THEN_INFERENCE=1 there, which calls this script for you).
#
#   bash "Slurm scripts/submit_orion_table2.sh"
#   INDICES="5 9" bash "Slurm scripts/submit_orion_table2.sh"     # chosen rows only
#   MEM=900G INDICES=2 bash "Slurm scripts/submit_orion_table2.sh" # override the memory
# A row whose memory request Slurm refuses (no node that large) is resubmitted with its
# keys and diagonals on disk and --mem=384G.
#   CONSTRAINT=<feature> INDICES=2 bash "Slurm scripts/submit_orion_table2.sh"
#   FORCE=1 ORION_IO_MODE=save MEM=384G INDICES=4 bash "Slurm scripts/submit_orion_table2.sh"
#       rerun a row that ran out of memory, with its keys and diagonals on disk
#       (node features: sinfo -o "%20N %m %f")
#   SMALL_MAX_MEM=96 SMALL_OPTS="--reservation=dalma --cpus-per-task=24" \
#       bash "Slurm scripts/submit_orion_table2.sh"
#       rows needing <= 96 GiB go to the small nodes, the others to the compute partition
# List the rows and their indices with:
#   python scripts/run_all.py --sweep configs/sweeps/orion-table2.yaml --dry-run
set -euo pipefail
cd "$(dirname "$0")/.."
export REPO=$PWD
export ORION_VENV=${ORION_VENV:-$SCRATCH/envs/fhe-orion}
export SWEEP=${SWEEP:-$REPO/configs/sweeps/orion-table2.yaml}
export OUT=${OUT:-$REPO/results/raw}
PY=$ORION_VENV/bin/python
[[ -x $PY ]] || {
    echo "no Orion environment at $ORION_VENV: run 'bash \"Slurm scripts/setup_orion.sh\"'" >&2
    exit 1
}
mkdir -p logs

# Records of the earlier Orion sweeps (translated graphs, other profiles) are moved
# aside once, so the aggregated tables hold Table 2 only.
archive=$OUT/orion/archive-pre-table2
if [[ -d $OUT/orion && ! -d $archive ]]; then
    mkdir -p "$archive"
    find "$OUT/orion" -maxdepth 1 -name '*.json' ! -name 'orion__t2_*' -exec mv {} "$archive/" \;
    if [[ -f $OUT/orion/results.jsonl ]]; then
        grep -v '"run_id": *"orion__t2_' "$OUT/orion/results.jsonl" > "$archive/results.jsonl" || true
        grep '"run_id": *"orion__t2_' "$OUT/orion/results.jsonl" > "$OUT/orion/results.jsonl.t2" || true
        mv "$OUT/orion/results.jsonl.t2" "$OUT/orion/results.jsonl"
    fi
    echo "earlier Orion records moved to $archive"
fi

# Records made with other weights (e.g. untrained, before training) are moved aside so
# that their rows run again with the current weights.
"$PY" scripts/train_table2.py --archive-stale "$OUT/orion"

# TRAIN_JOB=<array job id> (set by submit_train_table2.sh THEN_INFERENCE=1): each row
# with trained weights waits for its own training task; the other rows start at once.
declare -A train_task=()
if [[ -n ${TRAIN_JOB:-} ]]; then
    while IFS=$'\t' read -r idx sid; do train_task[$sid]=$idx; done \
        < <("$PY" scripts/train_table2.py --list)
fi

count=$("$PY" scripts/run_all.py --sweep "$SWEEP" --count)
mapfile -t benches < <("$PY" scripts/run_all.py --sweep "$SWEEP" --dry-run)
mem_of() {  # the sweep's slurm_mem for a benchmark id
    "$PY" -c 'import sys, yaml
m = yaml.safe_load(open(sys.argv[1])).get("slurm_mem", {})
print(m.get(sys.argv[2], m.get("default", "400G")))' "$SWEEP" "$1"
}
extra=()
[[ -n ${CONSTRAINT:-} ]] && extra+=(--constraint="$CONSTRAINT")
# Placement. Rows needing at most SMALL_MAX_MEM GiB go where SMALL_OPTS says (e.g. a
# reservation of smaller nodes); the others, and any small row Slurm refuses there,
# go where BIG_OPTS says (default: the compute partition of orion_table2.sbatch).
#   SMALL_MAX_MEM=96 SMALL_OPTS="--reservation=dalma --cpus-per-task=24" BIG_OPTS=""
read -r -a small_opts <<< "${SMALL_OPTS:-}"
read -r -a big_opts <<< "${BIG_OPTS:-}"
gib() {  # "64G" -> 64, "1T" -> 1024, "500M" -> 0
    local v=${1%[GgTtMm]} u=${1: -1}
    case $u in T|t) echo $((v * 1024));; M|m) echo $((v / 1024));; *) echo "$v";; esac
}
err=$(mktemp)
trap 'rm -f "$err"' EXIT

ids=()
for i in ${INDICES:-$(seq 0 $((count - 1)))}; do
    run_id=${benches[$i]}
    bench=${run_id#orion__}; bench=${bench%%__*}
    mem=${MEM:-$(mem_of "$bench")}
    io=${ORION_IO_MODE:-}
    after=()
    if [[ -n ${TRAIN_JOB:-} && -n ${train_task[$bench]:-} ]]; then
        after=(--dependency="afterok:${TRAIN_JOB}_${train_task[$bench]}")
    fi
    where=big place=("${big_opts[@]}")
    if [[ -n ${SMALL_MAX_MEM:-} && $(gib "$mem") -le $SMALL_MAX_MEM ]]; then
        where=small place=("${small_opts[@]}")
    fi
    submit() {
        sbatch --parsable --export=ALL,INDEX="$i",ORION_IO_MODE="$io" --mem="$mem" \
            "${extra[@]}" "${place[@]}" "${after[@]}" --job-name="orion-t2-$i" \
            "Slurm scripts/orion_table2.sbatch" 2>"$err"
    }
    if ! id=$(submit); then
        echo "  row $i: sbatch refused ($where): $(tr '\n' ' ' < "$err")"
        if [[ $where == small ]]; then
            where=big place=("${big_opts[@]}")
            echo "  row $i: trying the big nodes instead"
        else
            # No node offers that much memory: keep keys and diagonals on disk instead
            # (Orion's mechanism for large networks; the load time is recorded apart).
            mem=384G io=save
            echo "  row $i: submitting it with keys on disk, --mem=384G"
        fi
        if ! id=$(submit); then
            echo "  row $i: sbatch refused again: $(cat "$err")" >&2
            exit 1
        fi
    fi
    ids+=("$id")
    printf '  row %2d  %-28s %-5s --mem=%-5s %-5s job %s %s\n' "$i" "$bench" "$where" "$mem" \
        "${io:+disk}" "$id" "${after[*]:+(after training task ${train_task[$bench]})}"
done

[[ ${#ids[@]} -gt 0 ]] || { echo "nothing submitted" >&2; exit 1; }
# Tables and plots from every record, once all the rows above have ended.
dep=$(IFS=:; echo "${ids[*]}")
agg_id=$(sbatch --parsable --export=ALL --dependency="afterany:$dep" \
    --job-name=orion-aggregate --partition=compute --ntasks=1 --cpus-per-task=4 \
    --time=01:00:00 --output=logs/%x-%j.out \
    --wrap="source '$ORION_VENV/bin/activate' && cd '$REPO' && python scripts/aggregate.py --raw '$OUT'")
echo "orion-table2: ${#ids[@]} rows submitted, aggregate job $agg_id"
echo "watch:   squeue -u ${USER:-$(whoami)}"
echo "results: tail -f $OUT/orion/results.jsonl      logs: $REPO/logs/"
