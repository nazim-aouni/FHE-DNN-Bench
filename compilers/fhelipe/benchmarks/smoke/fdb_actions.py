"""Fhelipe app actions that feed the shared spec weights/inputs and export decrypted outputs.

Imported by the per-benchmark apps; runs inside Fhelipe's Python environment
where both `tensorfhe` and `fhe_dnn_bench` are installed.
"""

from __future__ import annotations

import json

import tensorfhe as tfhe
import torch
from tensorfhe.app.actions import PopulateDs, PopulateShared
from tensorfhe.app.actions.action import Action
from tensorfhe.app.actions.ds_select import DatasetRangeSelectMixin

from fhe_dnn_bench.spec import find_spec
from fhe_dnn_bench.weights import generate_inputs, load_weights


def spec_actions(bench_id: str, weight_shapes: dict[str, tuple[int, ...]] | None = None) -> set:
    """Build the in-shared / in-ds / fdb-out actions for one benchmark spec."""
    spec = find_spec(bench_id)

    class SharedWeights(PopulateShared):
        help = f"Write the shared {bench_id} weights"

        def shared_in(self, exe):
            weights = load_weights(spec)
            out = {}
            for name, value in weights.items():
                tensor = torch.tensor(value, dtype=torch.float64)
                if weight_shapes and name in weight_shapes:
                    tensor = tensor.reshape(weight_shapes[name])
                out[name] = tensor
            return out

    class SpecInputs(PopulateDs):
        help = f"Write the {bench_id} spec inputs, one dataset per sample"

        def ds_in(self, exe):
            return [torch.tensor(x, dtype=torch.float64) for x in generate_inputs(spec)]

    class ExportOutputs(DatasetRangeSelectMixin, Action):
        name = "fdb-out"
        help = "Print decrypted outputs (out_unenc) as JSON"

        def run(self, exe):
            outputs = {}
            for ds in self.selected_datasets(exe):
                tensor = (ds / "out_unenc" / tfhe.stdout).read_tensor()
                outputs[ds.name] = torch.as_tensor(tensor).flatten().tolist()
            return json.dumps(outputs)

    return {SharedWeights, SpecInputs, ExportOutputs}
