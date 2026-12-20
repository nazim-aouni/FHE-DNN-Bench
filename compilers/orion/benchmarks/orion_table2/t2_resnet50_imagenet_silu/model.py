"""t2_resnet50_imagenet_silu: Orion's own model class, as run in Table 2 of the Orion paper.

The network, its activation config, weights and inputs come from
benchmarks/orion_table2/t2_resnet50_imagenet_silu.yaml through fhe_dnn_bench.models.orion_native.
The driver sets SPEC (the spec with its variant) before import.
"""

from fhe_dnn_bench.models.orion_native import bind

build, to_input = bind(globals()["SPEC"])
