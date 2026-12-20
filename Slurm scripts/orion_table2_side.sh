#!/bin/bash
# Run one Table 2 row in a side results folder (e.g. on the c2 reservation, alongside a
# queued job for the same row), and copy its record into the main results only if it
# succeeded and the row is not already recorded there. An OOM stays in the side folder,
# so it never makes the queued job skip the row. Env: INDEX, SIDE_OUT, MAIN_OUT.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
OUT=$SIDE_OUT bash "Slurm scripts/orion_table2.sbatch"
source "${ORION_VENV:-$SCRATCH/envs/fhe-orion}/bin/activate"
run_id=$(python scripts/run_all.py --sweep configs/sweeps/orion-table2.yaml --index "$INDEX" --dry-run | tail -1)
python - "$SIDE_OUT/orion" "$MAIN_OUT/orion" "$run_id" <<'PY'
import json, shutil, sys
from pathlib import Path
side, main, rid = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
rec = side / f"{rid}.json"
status = json.loads(rec.read_text()).get("status") if rec.exists() else None
print(f"side result for {rid}: {status}")
if status == "ok" and not (main / f"{rid}.json").exists():
    shutil.copy2(rec, main / rec.name)
    lines = [l for l in (side / "results.jsonl").read_text().splitlines() if rid in l]
    with open(main / "results.jsonl", "a") as f:
        f.write(lines[-1] + "\n")
    print("copied into main results")
PY
