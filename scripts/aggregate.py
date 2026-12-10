#!/usr/bin/env python3
"""Aggregate RunRecords into tables and plots.

Outputs (results/aggregated/):
    runs.parquet          one row per record, nested fields flattened
    summary.csv           headline metrics per configuration
    support_matrix.csv    compiler x benchmark status (support.yaml + observed runs)
    plots/*.png           latency (native, normalized), op-count stacks, Pareto fronts,
                          depth / resolution scaling, support matrix
Plots and tables are generated from the records only, never from live runs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import typer
from _cli import setup_logging

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.registry import load_registry
from fhe_dnn_bench.spec import iter_specs
from fhe_dnn_bench.support import load_support

log = logging.getLogger("aggregate")
app = typer.Typer(add_completion=False, help=__doc__)

OP_COLUMNS = [
    "rot",
    "ctct_mul",
    "ptct_mul",
    "scalar_mul",
    "add",
    "rescale",
    "relin",
    "mod_drop",
    "bts",
]
SUMMARY_COLUMNS = [
    "benchmark", "variant", "track", "scheme", "compiler", "backend", "params_mode",
    "param_profile",
    "threads", "status", "latency_s.median", "latency_s.iqr", "amortized_s", "normalized_cost_s",
    "precision_bits", "rel_precision_bits", "acc_delta_pp", "rot_keys", "key_mib", "peak_ram_mib",
    "compile_s",
    "params.N", "params.logQP", "params.sec_verdict",
]  # fmt: skip


def load_records(raw_dir: Path) -> pd.DataFrame:
    # <raw>/<compiler>/<run_id>.json, plus records from the older flat layout.
    rows = [json.loads(p.read_text()) for p in sorted(raw_dir.rglob("*.json"))]
    if not rows:
        return pd.DataFrame()
    df = pd.json_normalize(rows, sep=".")
    df["variant"] = [json.dumps(r.get("variant") or {}, sort_keys=True) for r in rows]
    return df


def support_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Declared support, overridden by the best observed outcome."""
    benches = [s.id for s in iter_specs()]
    table = {}
    for entry in load_registry().compilers:
        support = load_support(REPO_ROOT / "compilers" / entry.name / "support.yaml")
        col = {b: support.lookup(b).status.value for b in benches}
        if not df.empty:
            ran = df[df["compiler"] == entry.name]
            for bench, group in ran.groupby("benchmark"):
                statuses = set(group["status"])
                col[bench] = "ok" if "ok" in statuses else sorted(statuses)[0]
        table[entry.name] = col
    return pd.DataFrame(table).rename_axis("benchmark")


def _savefig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    log.info("wrote %s", path)


def plot_all(df: pd.DataFrame, matrix: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = out / "plots"
    ok = df[df["status"] == "ok"] if not df.empty else df
    if "params.sec_verdict" in ok:
        # Runs proven insecure stay in the tables but never in comparisons.
        ok = ok[ok["params.sec_verdict"] != "insecure"]
    base = ok[ok["variant"] == "{}"] if not ok.empty else ok

    # Latency per benchmark, native and normalized, one figure per parameter profile.
    for col, label, name in (
        ("latency_s.median", "latency (s, native backend)", "latency_native"),
        ("normalized_cost_s", "normalized cost (s, reference backend)", "latency_normalized"),
    ):
        if col not in base or not base[col].notna().any():
            continue
        # Schemes are separate tracks (DESIGN.md A6) and never share a plot.
        keys = [base["scheme"].fillna("ckks"), base["param_profile"].fillna("auto")]
        for (scheme, prof), group in base.groupby(keys):
            pivot = group.pivot_table(
                index="benchmark", columns="compiler", values=col, aggfunc="min"
            )
            if pivot.empty:
                continue
            fig, ax = plt.subplots(figsize=(8, 4))
            pivot.plot.bar(ax=ax, logy=True)
            ax.set_ylabel(label)
            ax.set_xlabel("")
            ax.set_title(f"{scheme.upper()}, params: {prof}")
            _savefig(fig, plots / f"{name}_{scheme}_{prof}.png")
            plt.close(fig)

    # Op-count stacks per compiler, one figure per benchmark.
    op_cols = [f"ops.{c}" for c in OP_COLUMNS if f"ops.{c}" in base]
    groups = base.groupby("benchmark") if op_cols else []
    for bench, group in groups:
        stack = group.groupby("compiler")[op_cols].min().rename(columns=lambda c: c[4:])
        fig, ax = plt.subplots(figsize=(6, 4))
        stack.plot.bar(stacked=True, ax=ax, logy=False)
        ax.set_ylabel("operations per sample")
        ax.set_title(bench)
        _savefig(fig, plots / f"ops_{bench}.png")
        plt.close(fig)

    # Pareto views: latency vs precision, latency vs key memory.
    for y, ylabel, name in (
        ("precision_bits", "precision (bits)", "pareto_latency_precision"),
        ("key_mib", "key memory (MiB)", "pareto_latency_keys"),
    ):
        if y in ok and ok[y].notna().any():
            fig, ax = plt.subplots(figsize=(6, 4))
            for compiler, group in ok.groupby("compiler"):
                ax.scatter(group["latency_s.median"], group[y], label=compiler)
            ax.set_xscale("log")
            ax.set_xlabel("latency (s)")
            ax.set_ylabel(ylabel)
            ax.legend()
            _savefig(fig, plots / f"{name}.png")
            plt.close(fig)

    # Scaling curves along one variant axis.
    for axis in ("depth", "resolution"):
        rows = []
        for _, r in ok.iterrows():
            v = json.loads(r["variant"])
            if axis in v or r["variant"] == "{}":
                rows.append({**r.to_dict(), axis: v.get(axis)})
        scaled = pd.DataFrame(rows)
        if not scaled.empty and scaled[axis].notna().sum() > 1:
            fig, ax = plt.subplots(figsize=(6, 4))
            for (bench, compiler), g in scaled.dropna(subset=[axis]).groupby(
                ["benchmark", "compiler"]
            ):
                g = g.sort_values(axis)
                ax.plot(g[axis], g["latency_s.median"], marker="o", label=f"{compiler} / {bench}")
            ax.set_xlabel(axis)
            ax.set_ylabel("latency (s)")
            ax.set_yscale("log")
            ax.legend(fontsize=7)
            _savefig(fig, plots / f"scaling_{axis}.png")
            plt.close(fig)

    # Support matrix heat map.
    if not matrix.empty:
        codes = {"ok": 4, "supported": 3, "partial": 2, "planned": 1, "unsupported": 0}
        numeric = matrix.apply(lambda col: col.map(lambda s: codes.get(s, -1)))
        fig, ax = plt.subplots(figsize=(1.2 * len(matrix.columns) + 3, 0.3 * len(matrix) + 1.5))
        ax.imshow(numeric.values, cmap="RdYlGn", vmin=-1, vmax=4, aspect="auto")
        ax.set_xticks(range(len(matrix.columns)), matrix.columns)
        ax.set_yticks(range(len(matrix.index)), matrix.index, fontsize=7)
        for i in range(len(matrix.index)):
            for j in range(len(matrix.columns)):
                ax.text(j, i, matrix.iat[i, j], ha="center", va="center", fontsize=6)
        _savefig(fig, plots / "support_matrix.png")
        plt.close(fig)


def aggregate(raw_dir: Path, out_dir: Path, plots: bool = True) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_records(raw_dir)
    matrix = support_matrix(df)
    matrix.to_csv(out_dir / "support_matrix.csv")
    if df.empty:
        log.warning("no records in %s", raw_dir)
    else:
        df.to_parquet(out_dir / "runs.parquet", index=False)
        cols = [c for c in SUMMARY_COLUMNS if c in df]
        df[cols].sort_values(cols[:8]).to_csv(out_dir / "summary.csv", index=False)
        log.info("aggregated %d records", len(df))
    if plots:
        plot_all(df, matrix, out_dir)
    return df


@app.command()
def main(
    raw: Path = typer.Option(REPO_ROOT / "results" / "raw", help="Folder of RunRecord JSON files."),
    out: Path = typer.Option(REPO_ROOT / "results" / "aggregated"),
    plots: bool = typer.Option(True, "--plots/--no-plots"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    setup_logging(verbose)
    aggregate(raw, out, plots)


if __name__ == "__main__":
    app()
