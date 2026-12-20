"""Benchmark specifications (benchmarks/<category>/<id>.yaml).

A spec is the single source of truth for a benchmark: architecture summary,
shared weights, reference outputs and pass criteria. Implementations live in
compilers/<name>/benchmarks/<category>/<id>/.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fhe_dnn_bench import REPO_ROOT

BENCHMARKS_DIR = REPO_ROOT / "benchmarks"


class Category(str, Enum):
    SMOKE = "smoke"
    GENERAL_ML = "general_ml"
    CNN = "cnn"
    RNN = "rnn"
    TRANSFORMER = "transformer"
    KERNELS = "kernels"
    #: The 13 configurations of Table 2 of the Orion paper (ASPLOS 2025).
    ORION_TABLE2 = "orion_table2"


class Track(str, Enum):
    FIXED_MODEL = "fixed-model"
    OPEN = "open"


class Activation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = Field(description="relu | square | poly | composite_minimax | sigmoid | gelu | ...")
    degree: int | list[int] | None = None
    approximation: str | None = Field(default=None, description="Fixed-model track polynomial")
    coefficients: list[float] | None = None
    domain: tuple[float, float] | None = None


class Layer(BaseModel):
    model_config = ConfigDict(extra="allow")

    op: str
    name: str | None = None


class WeightGenerator(BaseModel):
    """Deterministic, library-independent generator for tiny benchmarks."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["splitmix64_uniform"] = "splitmix64_uniform"
    seed: int
    scale: Literal["fan_in"] | float = "fan_in"


class InputGenerator(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["splitmix64_uniform"] = "splitmix64_uniform"
    seed: int
    low: float = -1.0
    high: float = 1.0
    count: int = 1


class DatasetInputs(BaseModel):
    """Real test images (or a seeded synthetic image where the dataset is not public)."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["dataset"] = "dataset"
    dataset: Literal["mnist", "cifar10", "tiny_imagenet", "synthetic"]
    #: First test-set index used; samples are consecutive and unshuffled.
    index: int = 0
    count: int = 1
    #: Seed for the network's initialization (torch.manual_seed) and synthetic images.
    seed: int = 42


class PassCriterion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_precision_bits: float | None = None
    max_accuracy_drop_pp: float | None = None
    #: Per-scheme override, e.g. quantized TFHE pipelines are judged separately from CKKS.
    min_precision_bits_by_scheme: dict[str, float] = Field(default_factory=dict)

    def precision_threshold(self, scheme: str) -> float | None:
        return self.min_precision_bits_by_scheme.get(scheme, self.min_precision_bits)


class BenchSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    category: Category
    description: str
    dataset: str | None = None
    input_shape: list[int]
    output_shape: list[int] | None = None
    layers: list[Layer] = Field(default_factory=list)
    #: Model-graph builder (fhe_dnn_bench.models.zoo) and its fixed arguments.
    architecture: dict[str, Any] | None = None
    activation: Activation | None = None
    variants: dict[str, list[Any]] = Field(default_factory=dict)
    base_variant: dict[str, Any] = Field(default_factory=dict)
    schemes: list[str] = Field(default_factory=lambda: ["ckks"], min_length=1)
    bootstrapping: bool = False
    default_profile: str | None = None
    track: Track = Track.FIXED_MODEL
    weights_url: str | None = None
    weights_sha256: str | None = None
    weights_generator: WeightGenerator | None = None
    inputs_generator: InputGenerator | DatasetInputs | None = Field(
        default=None, discriminator="kind"
    )
    #: A network taken as is from a compiler's model zoo, e.g.
    #: {source: orion, model: ResNet20, args: {dataset: cifar10}, activation: relu, fit: input}.
    torch_model: dict[str, Any] | None = None
    #: Per-benchmark overrides of the sweep's run protocol (runs, warmup, max_runs, min_time_s).
    protocol: dict[str, Any] | None = None
    #: Compiler-specific settings, keyed by compiler name (e.g. orion: {io_mode: save}).
    compiler_options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    reference_outputs_url: str | None = None
    reference_outputs_sha256: str | None = None
    accuracy_plaintext: float | None = None
    #: Figures published for this configuration by its source (e.g. Table 2 of a paper).
    published: dict[str, Any] = Field(default_factory=dict)
    pass_criteria: PassCriterion = Field(default_factory=PassCriterion)
    sources: list[str] = Field(default_factory=list)
    status: Literal["ready", "weights_pending", "draft"] = "draft"
    notes: str | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> BenchSpec:
        if self.weights_url and not self.weights_sha256:
            raise ValueError(f"{self.id}: weights_url requires weights_sha256")
        if self.reference_outputs_url and not self.reference_outputs_sha256:
            raise ValueError(f"{self.id}: reference_outputs_url requires reference_outputs_sha256")
        unknown = set(self.base_variant) - set(self.variants)
        if unknown:
            raise ValueError(f"{self.id}: base_variant keys {sorted(unknown)} not in variants")
        return self

    @property
    def path_key(self) -> str:
        return f"{self.category.value}/{self.id}"

    def variant_points(self) -> list[dict[str, Any]]:
        """One-factor-at-a-time expansion around the base point (no full factorial)."""
        base = dict(self.base_variant)
        points = [base]
        for axis, values in self.variants.items():
            for value in values:
                if value == base.get(axis):
                    continue
                points.append({**base, axis: value})
        return points


def load_spec(path: Path) -> BenchSpec:
    with path.open() as fh:
        spec = BenchSpec.model_validate(yaml.safe_load(fh))
    if path.parent.name != spec.category.value or path.stem != spec.id:
        raise ValueError(f"{path}: file location does not match id/category ({spec.path_key})")
    return spec


def iter_specs(directory: Path = BENCHMARKS_DIR) -> list[BenchSpec]:
    return [load_spec(p) for p in sorted(directory.glob("*/*.yaml"))]


def find_spec(bench_id: str, directory: Path = BENCHMARKS_DIR) -> BenchSpec:
    matches = list(directory.glob(f"*/{bench_id}.yaml"))
    if not matches:
        raise FileNotFoundError(f"no benchmark spec with id '{bench_id}'")
    if len(matches) > 1:
        raise ValueError(f"benchmark id '{bench_id}' is not unique: {matches}")
    return load_spec(matches[0])
