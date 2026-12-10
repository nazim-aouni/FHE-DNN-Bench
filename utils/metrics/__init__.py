"""Metric definitions. Formulas are documented in METRICS.md."""

from fhe_dnn_bench.metrics.keys import KeyInventory, key_memory_mib, switching_key_bytes
from fhe_dnn_bench.metrics.normalized import NormalizedCost, normalized_cost
from fhe_dnn_bench.metrics.opcounts import Op, OpCounts, cross_check
from fhe_dnn_bench.metrics.precision import PrecisionReport, precision_bits
from fhe_dnn_bench.metrics.schema import RunRecord, make_run_id
from fhe_dnn_bench.metrics.security import SecurityEstimate, estimate
from fhe_dnn_bench.metrics.timing import TimingSummary, amortized, summarize

__all__ = [
    "KeyInventory",
    "NormalizedCost",
    "Op",
    "OpCounts",
    "PrecisionReport",
    "RunRecord",
    "SecurityEstimate",
    "TimingSummary",
    "amortized",
    "cross_check",
    "estimate",
    "key_memory_mib",
    "make_run_id",
    "normalized_cost",
    "precision_bits",
    "summarize",
    "switching_key_bytes",
]
