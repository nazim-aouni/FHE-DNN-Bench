#!/usr/bin/env python3
"""Scan upstream compiler sources for example/benchmark workloads (build step 5).

Looks in examples/, benchmarks/, tests/ and model folders of every pinned
submodule, classifies files by workload keyword and writes a deduplicated
inventory. The inventory is an input to writing specs; it does not create them.
"""

from __future__ import annotations

import csv
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import typer

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.registry import load_registry

log = logging.getLogger("harvest")
app = typer.Typer(add_completion=False)

SCAN_DIRS = (
    "examples",
    "example",
    "benchmarks",
    "benchmark",
    "tests",
    "test",
    "models",
    "model",
    "fheapps",
)
# Compiler-internal unit tests (pass/dialect tests) are not workloads.
EXCLUDE_PARTS = ("tests/Dialect/", "tests/Transforms/", "tests/Emitter/", "tests/Regression/")
EXTENSIONS = {
    ".py",
    ".mlir",
    ".onnx",
    ".yml",
    ".yaml",
    ".cxx",
    ".cc",
    ".cpp",
    ".go",
    ".sh",
    ".toml",
}

# Ordered: first match wins. (pattern, benchmark key, category)
RULES: list[tuple[str, str, str]] = [
    (r"resnet[_-]?(20|32|44|56|110)\b|resnet(20|32|44|56|110)", "resnet_cifar", "cnn"),
    (r"resnet[_-]?(18|34|50)", "resnet_imagenet_family", "cnn"),
    (r"resnet", "resnet_cifar", "cnn"),
    (r"mobilenet", "mobilenet", "cnn"),  # before lenet: "mobilenet" contains "lenet"
    (r"lenet", "lenet5", "cnn"),
    (r"lola", "lola", "cnn"),
    (r"cryptonets?", "cryptonets", "cnn"),
    (r"alexnet", "alexnet", "cnn"),
    (r"vgg", "vgg", "cnn"),
    (r"squeezenet", "squeezenet", "cnn"),
    (r"convnext", "convnext", "cnn"),
    (r"yolo", "yolo", "cnn"),
    (r"\bvit\b|vit[_-]tiny", "vit_tiny", "transformer"),
    (r"swin", "swin_tiny", "transformer"),
    (r"(?<![a-z])bert", "bert_tiny", "transformer"),
    (r"llama|attention|\bmha\b|transformer", "attention_block", "transformer"),
    (r"\brnn\b|lstm|gru|imdb", "rnn", "rnn"),
    (r"logreg|logistic", "logreg", "general_ml"),
    (r"helrm|dlrm|criteo", "helrm_criteo", "general_ml"),
    (r"\bmlp\b|mnist", "mlp_mnist", "general_ml"),
    (r"bootstrap", "bootstrap", "kernels"),
    (r"conv[_-]?[12]d|conv_\d|convolution", "conv2d", "kernels"),
    (r"matvec|gemv", "matvec", "kernels"),
    (r"matmul|gemm", "matmul", "kernels"),
    (r"relu", "relu_approx", "kernels"),
    (r"sigmoid|gelu|softmax|elu|silu", "activation_approx", "kernels"),
    (r"dot[_-]?product", "dot_product", "smoke"),
]
_COMPILED = [(re.compile(p, re.IGNORECASE), key, cat) for p, key, cat in RULES]


@dataclass(frozen=True)
class Hit:
    compiler: str
    path: str
    benchmark: str
    category: str


def classify(rel_path: str) -> tuple[str, str] | None:
    for pattern, key, category in _COMPILED:
        if pattern.search(rel_path):
            return key, category
    return None


def scan(compiler: str, src: Path) -> list[Hit]:
    hits: list[Hit] = []
    for path in src.rglob("*"):
        if not path.is_file() or path.suffix not in EXTENSIONS:
            continue
        rel = path.relative_to(src).as_posix()
        if not any(f"/{d}/" in f"/{rel}" for d in SCAN_DIRS) or "/.git/" in f"/{rel}":
            continue
        if any(part in rel for part in EXCLUDE_PARTS):
            continue
        match = classify(rel)
        if match:
            hits.append(Hit(compiler, rel, *match))
    return hits


@app.command()
def main(
    src_root: Path = typer.Option(
        REPO_ROOT / "compilers", help="Folder holding <compiler>/src (or <compiler>/ with --flat)."
    ),
    flat: bool = typer.Option(
        False, help="Sources are at <src_root>/<compiler> instead of .../src."
    ),
    out: Path = typer.Option(REPO_ROOT / "benchmarks" / "harvest.csv", help="Inventory CSV."),
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    all_hits: list[Hit] = []
    for entry in load_registry().compilers:
        src = src_root / entry.name if flat else src_root / entry.name / "src"
        if not src.is_dir() or not any(src.iterdir()):
            log.warning("%s: no sources at %s (run `git submodule update --init`)", entry.name, src)
            continue
        hits = scan(entry.name, src)
        log.info("%s: %d candidate files", entry.name, len(hits))
        all_hits.extend(hits)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["category", "benchmark", "compiler", "path"])
        for h in sorted(all_hits, key=lambda h: (h.category, h.benchmark, h.compiler, h.path)):
            writer.writerow([h.category, h.benchmark, h.compiler, h.path])

    by_bench: dict[tuple[str, str], set[str]] = defaultdict(set)
    for h in all_hits:
        by_bench[(h.category, h.benchmark)].add(h.compiler)
    for (category, bench), compilers in sorted(by_bench.items()):
        typer.echo(f"{category:12s} {bench:24s} {', '.join(sorted(compilers))}")
    log.info("wrote %s (%d files, %d distinct workloads)", out, len(all_hits), len(by_bench))


if __name__ == "__main__":
    app()
