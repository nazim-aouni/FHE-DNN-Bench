from fhe_dnn_bench import hardware


def test_cpu_list_uses_allowed_set(monkeypatch):
    monkeypatch.setattr(hardware, "allowed_cpus", lambda: [8, 9, 10, 11, 20, 21])
    assert hardware.cpu_list_for(1) == "8"
    assert hardware.cpu_list_for(4) == "8-11"
    assert hardware.cpu_list_for(6) == "8-11,20-21"
    assert hardware.cpu_list_for(2, first_cpu=4) == "20-21"


def test_cpu_list_rejects_oversubscription(monkeypatch):
    monkeypatch.setattr(hardware, "allowed_cpus", lambda: [0, 1])
    try:
        hardware.cpu_list_for(4)
    except ValueError as exc:
        assert "only 2 CPUs" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_n_threads_is_allocation_size(monkeypatch):
    monkeypatch.setattr(hardware, "allowed_cpus", lambda: list(range(16)))
    monkeypatch.setattr(hardware.os, "cpu_count", lambda: 128)
    assert hardware.resolve_threads("N") == 16
    assert hardware.resolve_threads("4") == 4
