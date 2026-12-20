import json
import os
import sys

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.models import orion_native
from fhe_dnn_bench.spec import Category, find_spec, iter_specs


def test_every_table2_spec_declares_its_weights():
    sources = {
        s.id: orion_native.weights_source(s)
        for s in iter_specs()
        if s.category is Category.ORION_TABLE2
    }
    assert sources["t2_resnet34_imagenet_silu"] == "torchvision"
    assert sources["t2_resnet50_imagenet_silu"] == "torchvision"
    assert sum(v == "trained" for v in sources.values()) == 11


def test_torchvision_names_map_to_orion_layers():
    renamed = orion_native.torchvision_to_orion(
        {
            "conv1.weight": 0,
            "layer1.0.conv1.weight": 1,
            "layer4.1.downsample.0.weight": 2,
            "fc.bias": 3,
        }
    )
    assert renamed == {
        "conv1.weight": 0,
        "layers.0.0.conv1.weight": 1,
        "layers.3.1.shortcut.0.weight": 2,
        "linear.bias": 3,
    }


def test_records_made_with_other_weights_are_archived(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import train_table2

    weights = tmp_path / "weights"
    monkeypatch.setattr(orion_native, "WEIGHTS_DIR", weights)
    out = tmp_path / "orion"
    out.mkdir()

    def record(bench, stamp):
        rid = f"orion__{bench}__x"
        rec = {"run_id": rid, "benchmark": bench, "timestamp": stamp}
        (out / f"{rid}.json").write_text(json.dumps(rec))
        return json.dumps({"run_id": rid})

    lines = [
        record("t2_mlp_mnist", "2026-01-01T00:00:00+00:00"),  # weights missing: stale
        record("t2_lola_mnist", "2030-01-01T00:00:00+00:00"),  # newer than weights: kept
        record("t2_lenet5_mnist", "2020-01-01T00:00:00+00:00"),  # older than weights
    ]
    (out / "results.jsonl").write_text("\n".join(lines) + "\n")
    weights.mkdir()
    for bench in ("t2_lola_mnist", "t2_lenet5_mnist"):
        path = orion_native.weights_path(find_spec(bench))
        path.write_bytes(b"x")
        os.utime(path, (1.8e9, 1.8e9))  # 2027

    moved = train_table2.archive_stale(out)
    assert sorted(moved) == ["orion__t2_lenet5_mnist__x", "orion__t2_mlp_mnist__x"]
    assert [json.loads(x)["run_id"] for x in (out / "results.jsonl").read_text().splitlines()] == [
        "orion__t2_lola_mnist__x"
    ]
    assert len((out / "archive-other-weights" / "results.jsonl").read_text().splitlines()) == 2
