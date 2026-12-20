#!/usr/bin/env python3
"""Weights for the Orion Table 2 specs (benchmarks/orion_table2), in cleartext.

* ``--spec ID`` (or ``--all``): train the spec's network with Orion's own training loop
  (``orion.core.utils.train``: SGD with momentum, cosine learning rate, best test
  accuracy kept) on its dataset, with the spec's activation already in place. Writes
  ``data/weights/<ID>.pt`` with the test accuracy. Meant for a GPU node.
* ``--fetch-torchvision``: download torchvision's pretrained ImageNet weights for the
  specs that declare them (ResNet-34/50) and store them under Orion's layer names.
  Needs internet (a login node), no GPU.

Training never touches FHE: Orion's ReLU/SiLU layers evaluate the exact function in
cleartext, so the network is trained exactly as it is later evaluated in PyTorch.
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import typer
from _cli import LOG_DIR, setup_logging

from fhe_dnn_bench.models import orion_native
from fhe_dnn_bench.spec import Category, find_spec, iter_specs

log = logging.getLogger("train_table2")
app = typer.Typer(add_completion=False, help=__doc__)

#: A run that ends below this many times the chance accuracy is reported as failed.
MIN_ACCURACY_OVER_CHANCE = 3.0
CLASSES = {"mnist": 10, "cifar10": 10, "tiny_imagenet": 200}


def table2_specs(source: str) -> list:
    # Longest trainings first, so they start first when GPUs are scarce.
    order = {"tiny_imagenet": 0, "cifar10": 1, "mnist": 2}
    specs = [
        s
        for s in iter_specs()
        if s.category is Category.ORION_TABLE2 and orion_native.weights_source(s) == source
    ]
    return sorted(specs, key=lambda s: (order.get(s.inputs_generator.dataset, 9), s.id))


def _loaders(dataset: str, batch_size: int, workers: int) -> tuple:
    """Orion's own datasets and transforms, reloaded with worker processes for speed."""
    from torch.utils.data import DataLoader

    train, test = orion_native._loaders(dataset, batch_size=batch_size)
    kw = {"batch_size": batch_size, "num_workers": workers, "pin_memory": True}
    if workers:
        kw["persistent_workers"] = True
    return (
        DataLoader(train.dataset, shuffle=True, drop_last=False, **kw),
        DataLoader(test.dataset, shuffle=False, **kw),
    )


def train_one(spec_id: str, device: str, workers: int, epochs: int | None, force: bool) -> float:
    import torch
    from orion.core import utils as orion_utils

    spec = find_spec(spec_id)
    if orion_native.weights_source(spec) != "trained":
        raise typer.BadParameter(f"{spec_id} does not declare trained weights")
    out = orion_native.weights_path(spec)
    if out.exists() and not force:
        meta = orion_native.load_weights_file(spec)["meta"]
        log.info(
            "%s: already trained (%.2f%%), %s; --force to retrain",
            spec_id,
            meta.get("accuracy_pct", float("nan")),
            out,
        )
        return float(meta.get("accuracy_pct") or 0.0)

    cfg = dict(spec.torch_model["weights"].get("train", {}))
    epochs = epochs or int(cfg.get("epochs", 200))
    lr = float(cfg.get("lr", 0.1))
    batch = int(cfg.get("batch_size", 128))
    momentum = float(cfg.get("momentum", 0.9))
    weight_decay = float(cfg.get("weight_decay", 5e-4))
    dataset = spec.inputs_generator.dataset

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("no CUDA device visible (wrong node, or a CPU-only PyTorch)")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(spec.inputs_generator.seed)

    net = orion_native.build_network(spec, pretrained=False)  # seeded init, spec's activation
    train_loader, test_loader = _loaders(dataset, batch, workers)
    ckpt = out.with_suffix(".ckpt")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    log.info(
        "%s: %s on %s, %d epochs, lr %g, batch %d, %d train / %d test images",
        spec_id,
        spec.torch_model["model"],
        device,
        epochs,
        lr,
        batch,
        len(train_loader.dataset),
        len(test_loader.dataset),
    )
    start = time.monotonic()
    orion_utils.train(
        net,
        train_loader,
        test_loader,
        epochs,
        lr,
        momentum,
        weight_decay,
        device=device,
        save_path=str(ckpt),
    )
    hours = (time.monotonic() - start) / 3600
    if not ckpt.exists():
        raise RuntimeError(f"{spec_id}: training saved no checkpoint (accuracy stayed at 0?)")
    best = torch.load(ckpt, map_location="cpu", weights_only=False)
    acc = float(best["acc"])
    meta = {
        "source": "trained",
        "accuracy_pct": acc,
        "best_epoch": int(best["epoch"]) + 1,
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "dataset": dataset,
        "train_hours": round(hours, 3),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "torch": torch.__version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    orion_native.save_weights_file(spec, best["model_state_dict"], meta)
    ckpt.unlink()
    chance = 100.0 / CLASSES[dataset]
    paper = spec.published.get("accuracy_clear_pct")
    log.info(
        "%s: test accuracy %.2f%% (paper: %s%%) after %.2f h -> %s", spec_id, acc, paper, hours, out
    )
    if acc < MIN_ACCURACY_OVER_CHANCE * chance:
        raise RuntimeError(
            f"{spec_id}: accuracy {acc:.2f}% is near chance; training diverged? "
            f"Retry with a lower learning rate (spec torch_model.weights.train.lr)"
        )
    return acc


def archive_stale(results_dir: Path) -> list[str]:
    """Move Table 2 records made with other weights than the current ones aside.

    A record of a spec that declares weights is stale if the weights file is missing
    (so the record used the untrained network) or newer than the record (retrained).
    Stale records go to <results_dir>/archive-other-weights/, so the next submission
    runs them again with the current weights; results.jsonl is rewritten without them.
    """
    import json
    import shutil

    moved = []
    archive = results_dir / "archive-other-weights"
    for f in sorted(results_dir.glob("orion__t2_*.json")):
        rec = json.loads(f.read_text())
        try:
            spec = find_spec(rec["benchmark"])
        except Exception:
            continue
        if not orion_native.weights_source(spec):
            continue
        weights = orion_native.weights_path(spec)
        made = datetime.fromisoformat(rec["timestamp"]).timestamp()
        if weights.exists() and made >= weights.stat().st_mtime:
            continue
        archive.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), archive / f.name)
        moved.append(rec["run_id"])
    jsonl = results_dir / "results.jsonl"
    if moved and jsonl.exists():
        keep, gone = [], []
        for line in jsonl.read_text().splitlines():
            if line.strip():
                (gone if json.loads(line).get("run_id") in moved else keep).append(line)
        with open(archive / "results.jsonl", "a") as fh:
            fh.writelines(x + "\n" for x in gone)
        jsonl.write_text("".join(x + "\n" for x in keep))
    return moved


@app.command()
def main(
    spec: list[str] = typer.Option(None, "--spec", help="Spec id to train (repeatable)."),
    all_: bool = typer.Option(False, "--all", help="Every Table 2 spec with trained weights."),
    index: int = typer.Option(None, help="Train only the spec at this position of --list."),
    list_: bool = typer.Option(False, "--list", help="Print the specs to train and exit."),
    fetch_torchvision: bool = typer.Option(False, help="Fetch the torchvision ImageNet weights."),
    archive_stale_in: Path = typer.Option(
        None, "--archive-stale", help="Move records made with other weights aside, then exit."
    ),
    device: str = typer.Option("cuda", help="cuda or cpu."),
    workers: int = typer.Option(8, help="Data-loading worker processes."),
    epochs: int = typer.Option(None, help="Override the spec's number of epochs (tests)."),
    force: bool = typer.Option(False, help="Retrain even if the weights file exists."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    setup_logging(verbose, LOG_DIR / f"train_table2-{datetime.now():%Y%m%d-%H%M%S}.log")
    trainable = [s.id for s in table2_specs("trained")]
    if archive_stale_in is not None:
        moved = archive_stale(archive_stale_in)
        if moved:
            log.info(
                "moved %d records made with other weights to %s",
                len(moved),
                archive_stale_in / "archive-other-weights",
            )
        return
    if list_:
        for i, sid in enumerate(trainable):
            typer.echo(f"{i}\t{sid}")
        return
    if fetch_torchvision:
        for s in table2_specs("torchvision"):
            path = orion_native.weights_path(s)
            if path.exists() and not force:
                log.info("%s: %s already there", s.id, path)
                continue
            log.info(
                "%s: %s -> %s",
                s.id,
                s.torch_model["weights"]["name"],
                orion_native.fetch_torchvision(s),
            )
        if not (spec or all_ or index is not None):
            return
    ids = list(spec or [])
    if all_:
        ids = trainable
    if index is not None:
        if not 0 <= index < len(trainable):
            raise typer.BadParameter(f"--index {index}: there are {len(trainable)} specs")
        ids = [trainable[index]]
    if not ids:
        raise typer.BadParameter("give --spec, --all, --index or --fetch-torchvision")
    failed = []
    for sid in ids:
        try:
            train_one(sid, device, workers, epochs, force)
        except Exception as exc:  # report every spec, then fail
            log.error("%s: %s", sid, exc)
            failed.append(sid)
    if failed:
        log.error("failed: %s", failed)
        sys.exit(1)


if __name__ == "__main__":
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
    app()
