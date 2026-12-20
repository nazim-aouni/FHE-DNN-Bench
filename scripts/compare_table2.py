#!/usr/bin/env python3
"""Our Orion Table 2 results next to the paper's (benchmarks/orion_table2/*.yaml `published`).

Reads results/raw/orion/orion__t2_*.json (the latest record per row) and writes a
markdown table to stdout and to results/aggregated/table2_vs_paper.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.spec import Category, iter_specs

app = typer.Typer(add_completion=False, help=__doc__)


def _fmt(x: float | None, nd: int = 1) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _time(s: float | None) -> str:
    if s is None:
        return "–"
    if s >= 3600:
        return f"{s / 3600:.2f} h"
    if s >= 60:
        return f"{s / 60:.1f} min"
    return f"{s:.2f} s"


COMPILERS = ("orion", "ant_ace", "fhelipe", "orbit")


def _latest(raw: Path, compiler: str) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for f in raw.glob(f"{compiler}__t2_*.json"):
        rec = json.loads(f.read_text())
        b = rec["benchmark"]
        if b not in latest or rec["timestamp"] > latest[b]["timestamp"]:
            latest[b] = rec
    return latest


def _matrix(raw_root: Path) -> str:
    """Latency (median) and precision per row and compiler, next to the paper's Orion time.

    Rows a compiler was not run on (unsupported) show "not run" and their reason in the
    remarks below the table.
    """
    data = {c: _latest(raw_root / c, c) for c in COMPILERS}
    cols = list(data)
    head = "| Row | Paper (Orion) | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 2)
    lines, remarks = [head], []
    for spec in sorted(
        (s for s in iter_specs() if s.category is Category.ORION_TABLE2), key=lambda s: s.id
    ):
        cells = []
        for c in cols:
            rec = data[c].get(spec.id)
            if rec is None:
                cells.append("–")
            elif rec["status"] == "unsupported":
                remarks.append((c, spec.id, _reason(rec.get("error") or "")))
                cells.append(f"not run [{len(remarks)}]")
            elif rec["status"] != "ok":
                remarks.append((c, spec.id, rec["status"] + ": " + (rec.get("error") or "")[:300]))
                cells.append(f"{rec['status']} [{len(remarks)}]")
            else:
                lat = (rec.get("latency_s") or {}).get("median")
                prec = rec.get("mean_precision_bits")
                cells.append(f"{_time(lat)} ({_fmt(prec)} b)")
        lines.append(
            f"| {spec.id} | {_time(spec.published.get('latency_s'))} | " + " | ".join(cells) + " |"
        )
    text = (
        "\n".join(lines) + "\n\nCells: median latency (mean precision bits); – = no record yet.\n"
    )
    if remarks:
        text += (
            "\n### Remarks\n\n"
            + "\n".join(f"{i}. **{c}, {b}**: {r}" for i, (c, b, r) in enumerate(remarks, 1))
            + "\n"
        )
    return text


def _reason(error: str) -> str:
    """'orbit: t2_x is unsupported: <reason>' -> '<reason>'."""
    marker = "is unsupported: "
    return error.split(marker, 1)[1] if marker in error else error


@app.command()
def main(
    raw: Path = typer.Option(REPO_ROOT / "results" / "raw" / "orion"),
    out: Path = typer.Option(REPO_ROOT / "results" / "aggregated" / "table2_vs_paper.md"),
    all_compilers: bool = typer.Option(
        False, help="Also write table2_compilers.md: latency and precision per compiler."
    ),
) -> None:
    if all_compilers:
        text = _matrix(raw.parent)
        dest = out.with_name("table2_compilers.md")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
        typer.echo(text)
        typer.echo(f"written to {dest}")
    latest: dict[str, dict] = {}
    for f in raw.glob("orion__t2_*.json"):
        rec = json.loads(f.read_text())
        b = rec["benchmark"]
        if b not in latest or rec["timestamp"] > latest[b]["timestamp"]:
            latest[b] = rec

    head = (
        "| Row | Status | Time (ours) | Time excl. I/O | Time (paper) | Ratio | Rots ours/paper "
        "| Boots ours/paper | Depth ours/paper | Prec. bits ours/paper | Clear acc. ours/paper "
        "| Weights | CPU |\n|" + "---|" * 13
    )
    lines = [head]
    for spec in sorted(
        (s for s in iter_specs() if s.category is Category.ORION_TABLE2), key=lambda s: s.id
    ):
        pub = spec.published
        rec = latest.get(spec.id)
        if rec is None:
            lines.append(f"| {spec.id} | not run |" + " |" * 11)
            continue
        extra = rec.get("extra") or {}
        art = extra.get("artifact") or {}
        weights = art.get("weights") or {}
        lat = (rec.get("latency_s") or {}).get("median")
        excl = (extra.get("latency_excl_io_s") or {}).get("median")
        ratio = f"{lat / pub['latency_s']:.2f}×" if lat and pub.get("latency_s") else "–"
        lines.append(
            "| "
            + " | ".join(
                [
                    spec.id,
                    rec["status"],
                    _time(lat),
                    _time(excl),
                    _time(pub.get("latency_s")),
                    ratio,
                    f"{_fmt(extra.get('rotations_lt'))} / {_fmt(pub.get('rotations'))}",
                    f"{_fmt(art.get('bootstraps_placed'))} / {_fmt(pub.get('bootstraps'))}",
                    f"{_fmt(art.get('depth_main_path'))} / {_fmt(pub.get('depth'))}",
                    f"{_fmt(rec.get('mean_precision_bits'))} / "
                    f"{_fmt(pub.get('mean_precision_bits'))}",
                    f"{_fmt(weights.get('accuracy_pct'), 2)} / "
                    f"{_fmt(pub.get('accuracy_clear_pct'), 2)}",
                    weights.get("source", "–"),
                    (rec.get("hw") or {}).get("cpu", "–"),
                ]
            )
            + " |"
        )
    text = "\n".join(lines) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    typer.echo(text)
    typer.echo(f"written to {out}")


if __name__ == "__main__":
    app()
