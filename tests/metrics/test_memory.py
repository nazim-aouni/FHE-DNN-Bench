from fhe_dnn_bench.metrics import memory


def test_parse_time_v():
    stderr = "\tMaximum resident set size (kbytes): 2048\n"
    assert memory.parse_time_v(stderr) == 2.0
    assert memory.parse_time_v("nothing here") is None


def test_ciphertext_and_plaintext_bytes():
    # N = 2^13, 3 primes, two polynomials of 8-byte coefficients
    assert memory.ciphertext_bytes(13, 3) == 2 * 8192 * 3 * 8
    assert memory.plaintext_weights_bytes(10, 13, 3) == 10 * 8192 * 3 * 8


def test_read_cgroup_peak(tmp_path):
    (tmp_path / "memory.peak").write_text(str(3 * memory.MIB))
    assert memory.read_cgroup_peak(tmp_path) == 3.0
    assert memory.read_cgroup_peak(tmp_path / "missing") is None
