"""EN: invariants for the E2 frequency toy. CN: E2 频率 toy 的不变量测试。"""

from __future__ import annotations

import numpy as np
import torch

from experiments.studies.flow_matching_frequency import toy


def test_power_field_has_decaying_spectrum() -> None:
    """EN: the structured field puts less energy at high radial frequencies than white noise. CN: 结构化场高频能量更低。"""
    structured = toy._field(256, 8, 2.5, 0)
    white = toy._field(256, 8, 0.0, 0)
    structured = structured.reshape(-1, 8, 8)
    white = white.reshape(-1, 8, 8)
    k = np.sqrt(np.fft.fftfreq(8)[None, :] ** 2 + np.fft.fftfreq(8)[:, None] ** 2)
    high = k > 0.35
    power_s = (np.abs(np.fft.fft2(structured)) ** 2)[:, high].mean()
    power_w = (np.abs(np.fft.fft2(white)) ** 2)[:, high].mean()
    assert power_s < 0.5 * power_w


def test_masks_are_complementary() -> None:
    """EN: low/high-pass masks partition the FFT grid. CN: 低/高通掩码互补。"""
    low = toy._sigma(8, 0.5)
    high = ~low
    assert low.shape == (8, 8) and high.shape == (8, 8)
    assert np.all(low | high) and not np.any(low & high)
    assert low[0, 0] and not high[0, 0]


def test_d2_distinguishes_independent_from_exact_plan() -> None:
    """EN: a permutation has zero one-step landing error; the independent product plan does not. CN: 置换的一步落点误差为零。"""
    rng = np.random.default_rng(0)
    z = rng.normal(size=(16, 8)).astype(np.float32)
    x = rng.normal(size=(16, 8)).astype(np.float32)
    exact = np.zeros((16, 16), dtype=np.float32)
    exact[np.arange(16), rng.permutation(16)] = 1.0
    product = np.full((16, 16), 1.0 / 256.0, dtype=np.float32)
    d1_exact, d2_exact, _ = toy._d1_d2({"z": z, "x": x, "plan": exact,
                                        "columns": exact.argmax(1).astype(np.int64)}, 0)
    d1_product, d2_product, _ = toy._d1_d2({"z": z, "x": x, "plan": product,
                                             "columns": rng.integers(0, 16, size=16).astype(np.int64)}, 0)
    assert d2_exact == 0.0
    assert d2_product > 0.0
    assert np.isfinite(d1_exact) and np.isfinite(d1_product)
    assert torch.isfinite(torch.tensor([d1_exact, d2_exact, d1_product, d2_product])).all()
