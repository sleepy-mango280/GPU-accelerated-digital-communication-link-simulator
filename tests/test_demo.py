import numpy as np
import pytest

import benchmark
import bits as bitops
import demo
from config import SimConfig
from link import CpuLink, GpuLink


@pytest.mark.parametrize("mod,code", [("bpsk", "none"), ("qpsk", "hamming"), ("16qam", "rs")])
def test_send_bits_round_trip_at_high_snr(mod, code):
    tx = bitops.text_to_bits("hello world")  # 88 bits: forces padding for every code
    rx = demo.send_bits(CpuLink(SimConfig(mod=mod, code=code)), tx, 30.0)
    np.testing.assert_array_equal(rx, tx)


def test_send_bits_round_trip_on_gpu(grid):
    cfg = SimConfig(code="hamming", blocks=grid.blocks, threads=grid.threads)
    tx = bitops.text_to_bits("gpu")
    np.testing.assert_array_equal(demo.send_bits(GpuLink(cfg), tx, 30.0), tx)


def test_send_bits_is_reproducible():
    link = CpuLink(SimConfig())
    tx = bitops.text_to_bits("same noise every time")
    np.testing.assert_array_equal(demo.send_bits(link, tx, 0.0), demo.send_bits(link, tx, 0.0))


def test_text_demo_prints_clean_message_at_high_snr(capsys):
    demo.run_text_demo("hi there", [30.0], ["none", "rs"], SimConfig(), use_gpu=False)
    out = capsys.readouterr().out
    assert out.count('"hi there"') == 3  # header + one row per code
    assert "0/64" in out


def test_printable_hides_control_characters():
    assert demo.printable("ok\x07\x1b[2J") == "ok··[2J"


def test_image_demo_writes_grid(tmp_path):
    img = demo.test_pattern(32)
    assert img.shape == (32, 32) and img.dtype == np.uint8
    png = demo.run_image_demo(img, [30.0], ["none", "rs"], SimConfig(), False, tmp_path)
    assert png.exists() and png.stat().st_size > 0


def test_benchmark_table_formatting():
    rows = [benchmark.Row(10_000, 0.002, 0.0005), benchmark.Row(10**8, 6.0, None)]
    table = benchmark.markdown_table(rows, SimConfig(), "Some CPU", "Some GPU")
    assert "| 1e+04 | 2.0 ms | 0.5 ms | 5.0 | 20.0 | 4.0× |" in table
    assert "| 1e+08 | 6.00 s | — | 16.7 | — | — |" in table
