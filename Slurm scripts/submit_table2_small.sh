#!/bin/bash
# Table 2 MNIST rows (MLP, LoLA, LeNet) on ANT-ACE, Fhelipe and Orbit, on the c2
# reservation's nodes (28 cores, ~102 GB each): one job per runnable (compiler, row);
# rows a compiler does not support are skipped and listed.
#   bash "Slurm scripts/submit_table2_small.sh"
#   SMALL_OPTS="--reservation=c2 --cpus-per-task=28"   (default; from the Table 2 run log)
#   COMPILERS="ant_ace fhelipe"  only these compilers;  FORCE=1  rerun recorded rows
#   RETRY_FAILED=1  resubmit rows whose record is not "ok"
set -euo pipefail
cd "$(dirname "$0")/.."
export REPO=$PWD SWEEP=$PWD/configs/sweeps/table2-others-small.yaml OUT=${OUT:-$PWD/results/raw}
read -r -a opts <<< "${SMALL_OPTS---reservation=c2 --cpus-per-task=28}"
mkdir -p logs
PY=${LIST_PY:-$SCRATCH/envs/fhe-orion/bin/python}
ids=()
while IFS=$'\t' read -r idx run_id comp bench mem; do
    [[ -n ${COMPILERS:-} && " $COMPILERS " != *" $comp "* ]] && continue
    force=${FORCE:-}
    st=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" \
        "$OUT/$comp/$run_id.json" 2>/dev/null || echo none)
    if [[ $st != none && -z $force ]]; then
        if [[ $st == ok || -z ${RETRY_FAILED:-} ]]; then
            printf '  %-8s %-18s recorded (%s), not submitted\n' "$comp" "$bench" "$st"; continue
        fi
        force=1
    fi
    id=$(sbatch --parsable --export=ALL,COMPILER="$comp",INDEX="$idx",FORCE="$force" --mem="$mem" "${opts[@]}" \
        --job-name="t2s-$comp-$bench" "Slurm scripts/table2_job.sbatch")
    ids+=("$id")
    printf '  %-8s %-18s --mem=%-5s job %s\n' "$comp" "$bench" "$mem" "$id"
done < <("$PY" scripts/list_jobs.py "$SWEEP" --record-unsupported "$OUT")
echo "${#ids[@]} jobs submitted. Watch: squeue --me; results: $OUT/<compiler>/results.jsonl"
