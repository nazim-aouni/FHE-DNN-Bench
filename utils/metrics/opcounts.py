"""Homomorphic operation counts, collected dynamically and statically.

Dynamic counts come from a counting proxy around a backend evaluator object.
Static counts come from parsing the IR or code a compiler emits. The two are
cross-checked; disagreement is reported, not silently resolved.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Op(str, Enum):
    ROTATE = "rot"
    CTCT_MUL = "ctct_mul"
    PTCT_MUL = "ptct_mul"
    SCALAR_MUL = "scalar_mul"
    ADD = "add"
    RESCALE = "rescale"
    RELINEARIZE = "relin"
    KEY_SWITCH = "ks"
    MOD_DROP = "mod_drop"
    BOOTSTRAP = "bts"
    PBS = "pbs"  # TFHE programmable bootstrapping


@dataclass
class OpCounts:
    """Total counts plus an optional per-layer breakdown."""

    total: Counter[str] = field(default_factory=Counter)
    per_layer: dict[str, Counter[str]] = field(default_factory=dict)
    levels_consumed: int | None = None
    source: str = "unknown"

    def add(self, op: Op | str, n: int = 1, layer: str | None = None) -> None:
        key = op.value if isinstance(op, Op) else op
        self.total[key] += n
        if layer is not None:
            self.per_layer.setdefault(layer, Counter())[key] += n

    def as_dict(self) -> dict[str, int]:
        """All standard ops (zero-filled) plus any driver-specific keys."""
        out = {op.value: int(self.total.get(op.value, 0)) for op in Op}
        out.update({k: int(v) for k, v in self.total.items() if k not in out})
        return out

    def derived_key_switches(self) -> int:
        """Key switches implied by rotations and relinearizations when not counted directly."""
        if self.total.get(Op.KEY_SWITCH.value):
            return int(self.total[Op.KEY_SWITCH.value])
        return int(self.total.get(Op.ROTATE.value, 0) + self.total.get(Op.RELINEARIZE.value, 0))


OpSpec = Op | str | tuple[Op | str, ...]
Rule = OpSpec | Callable[..., OpSpec | None]


class CountingProxy:
    """Wrap an evaluator object and count calls to selected methods.

    `method_map` maps method names to an `Op`, a tuple of `Op`s (a call that
    implies several primitives, e.g. mul+relin+rescale), or a callable that
    receives the call arguments and returns either of those (or None).
    """

    def __init__(
        self,
        target: Any,
        method_map: Mapping[str, Rule],
        counts: OpCounts | None = None,
    ) -> None:
        self._target = target
        self._map = dict(method_map)
        self.counts = counts or OpCounts(source="dynamic")
        self.layer: str | None = None

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._target, name)
        rule = self._map.get(name)
        if rule is None or not callable(attr):
            return attr

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            ops = rule(*args, **kwargs) if callable(rule) and not isinstance(rule, Op) else rule
            if isinstance(ops, (Op, str)):
                ops = (ops,)
            for op in ops or ():
                self.counts.add(op, layer=self.layer)
            return attr(*args, **kwargs)

        return wrapped


# --- Static parsers ---------------------------------------------------------

# HEIR lattigo dialect (textual MLIR after --scheme-to-lattigo). Types are often
# aliased (`!ct`, `!pt`), so plaintext operands are recognised by either spelling.
_LATTIGO_OP = re.compile(r"lattigo\.(ckks|rlwe)\.(\w+)(.*)$")
_PLAINTEXT_OPERAND = re.compile(r"!pt\b|plaintext")
_LATTIGO_SIMPLE = {
    "rotate_new": Op.ROTATE,
    "rotate": Op.ROTATE,
    "add_new": Op.ADD,
    "add": Op.ADD,
    "sub_new": Op.ADD,
    "sub": Op.ADD,
    "rescale_new": Op.RESCALE,
    "rescale": Op.RESCALE,
    "relinearize_new": Op.RELINEARIZE,
    "relinearize": Op.RELINEARIZE,
    "bootstrap": Op.BOOTSTRAP,
    "drop_level_new": Op.MOD_DROP,
    "drop_level": Op.MOD_DROP,
}


def count_lattigo_mlir(text: str) -> OpCounts:
    counts = OpCounts(source="static:heir-lattigo-mlir")
    for line in text.splitlines():
        match = _LATTIGO_OP.search(line)
        if not match:
            continue
        _, name, rest = match.groups()
        if name in ("mul_new", "mul"):
            counts.add(Op.PTCT_MUL if _PLAINTEXT_OPERAND.search(rest) else Op.CTCT_MUL)
        elif name in _LATTIGO_SIMPLE:
            counts.add(_LATTIGO_SIMPLE[name])
    return counts


# Fhelipe ciphertext program (rt.df): one homomorphic op per line.
_FHELIPE_OPS = {
    "RotateC": Op.ROTATE,
    "HackRotateC": Op.ROTATE,
    "MulCC": Op.CTCT_MUL,
    "MulCP": Op.PTCT_MUL,
    "MulCS": Op.SCALAR_MUL,
    "AddCC": Op.ADD,
    "AddCP": Op.ADD,
    "AddCS": Op.ADD,
    "RescaleC": Op.RESCALE,
    "ModDownC": Op.MOD_DROP,
    "BootstrapC": Op.BOOTSTRAP,
}
_FHELIPE_TOKEN = re.compile(r"\b(" + "|".join(sorted(_FHELIPE_OPS, key=len, reverse=True)) + r")\b")


def count_fhelipe_df(text: str) -> OpCounts:
    counts = OpCounts(source="static:fhelipe-rt.df")
    for line in text.splitlines():
        match = _FHELIPE_TOKEN.search(line)
        if match:
            op = _FHELIPE_OPS[match.group(1)]
            counts.add(op)
            if op is Op.CTCT_MUL:
                # Fhelipe relinearizes inside MulCC.
                counts.add(Op.RELINEARIZE)
    return counts


# ANT-ACE generated C. P2C emits polynomial-level code, so ciphertext ops appear
# either as runtime calls (Rotate_ciph, ...) or as generated wrappers (Rotate, Rescale).
_ACE_CALLS = {
    "Rotate_ciph": Op.ROTATE,
    "Rotate": Op.ROTATE,
    "Mul_ciph": Op.CTCT_MUL,
    "Mul_plain": Op.PTCT_MUL,
    "Mul_scalar": Op.SCALAR_MUL,
    "Add_ciph": Op.ADD,
    "Add_plain": Op.ADD,
    "Add_scalar": Op.ADD,
    "Sub_ciph": Op.ADD,
    "Rescale_ciph": Op.RESCALE,
    "Rescale": Op.RESCALE,
    "Relin": Op.RELINEARIZE,
    "Mod_switch": Op.MOD_DROP,
    "Bootstrap": Op.BOOTSTRAP,
}
_ACE_TOKEN = re.compile(r"\b(" + "|".join(sorted(_ACE_CALLS, key=len, reverse=True)) + r")\s*\(")
_C_DEFINITION = re.compile(r"^\s*[A-Za-z_][\w\s\*]*\s\**[A-Za-z_]\w*\s*\([^;]*\)\s*\{?\s*$")


def count_ant_ace_c(text: str) -> OpCounts:
    """Count call sites, skipping function definitions.

    Calls inside loops are counted once, so totals are a lower bound.
    """
    counts = OpCounts(source="static:ant-ace-c (call sites)")
    for line in text.splitlines():
        if _C_DEFINITION.match(line):
            continue
        for match in _ACE_TOKEN.finditer(line):
            counts.add(_ACE_CALLS[match.group(1)])
    return counts


# EVA compiled program, exported with Program.to_DOT(): one node per operation.
_EVA_NODE = re.compile(r'^(\w+) \[label="([^"]+)"\]', re.M)
_EVA_EDGE = re.compile(r"^(\w+) -> (\w+) \[", re.M)
_EVA_PLAIN_SOURCES = ("Encode", "Constant", "Input : Plain")
_EVA_SIMPLE = {
    "Add": Op.ADD,
    "Sub": Op.ADD,
    "Relinearize": Op.RELINEARIZE,
    "ModSwitch": Op.MOD_DROP,
}


def count_eva_dot(text: str) -> OpCounts:
    counts = OpCounts(source="static:eva-dot")
    labels = dict(_EVA_NODE.findall(text))
    operands: dict[str, list[str]] = {}
    for src, dst in _EVA_EDGE.findall(text):
        operands.setdefault(dst, []).append(src)
    for node, label in labels.items():
        if label == "Mul":
            plain = any(
                labels.get(o, "").startswith(_EVA_PLAIN_SOURCES) for o in operands.get(node, [])
            )
            counts.add(Op.PTCT_MUL if plain else Op.CTCT_MUL)
        elif label.startswith(("RotateLeftConst", "RotateRightConst")):
            counts.add(Op.ROTATE)
        elif label.startswith("Rescale"):
            counts.add(Op.RESCALE)
        elif label in _EVA_SIMPLE:
            counts.add(_EVA_SIMPLE[label])
    return counts


# Hecate optimized program (hecate-opt output): CKKS-dialect ops in generic form,
# e.g. `"ckks.mulcp"(...)`. The SEAL HEVM relinearizes after every ct x ct multiply.
_HECATE_OP = re.compile(r'"ckks\.(\w+)"\(')
_HECATE_MAP = {
    "mulcc": (Op.CTCT_MUL, Op.RELINEARIZE),
    "mulcp": (Op.PTCT_MUL,),
    "rotatec": (Op.ROTATE,),
    "rescalec": (Op.RESCALE,),
    "modswitchc": (Op.MOD_DROP,),
    "bootstrapc": (Op.BOOTSTRAP,),
    "addcc": (Op.ADD,),
    "addcp": (Op.ADD,),
    "upscalec": (Op.SCALAR_MUL,),
}


def count_hecate_mlir(text: str) -> OpCounts:
    counts = OpCounts(source="static:hecate-mlir")
    for name in _HECATE_OP.findall(text):
        for op in _HECATE_MAP.get(name, ()):
            counts.add(op)
    return counts


# --- Cross-check --------------------------------------------------------------


@dataclass(frozen=True)
class CrossCheck:
    agree: bool
    mismatches: dict[str, tuple[int, int]]
    compared: tuple[str, ...]


def cross_check(
    dynamic: OpCounts,
    static: OpCounts,
    ops: Iterable[Op] = (Op.ROTATE, Op.CTCT_MUL, Op.PTCT_MUL, Op.RESCALE, Op.BOOTSTRAP),
    rel_tol: float = 0.0,
) -> CrossCheck:
    """Compare op totals; `rel_tol` allows for ops a parser cannot attribute exactly."""
    mismatches: dict[str, tuple[int, int]] = {}
    keys = tuple(op.value for op in ops)
    for key in keys:
        d, s = int(dynamic.total.get(key, 0)), int(static.total.get(key, 0))
        if abs(d - s) > rel_tol * max(d, s, 1):
            mismatches[key] = (d, s)
    return CrossCheck(agree=not mismatches, mismatches=mismatches, compared=keys)
