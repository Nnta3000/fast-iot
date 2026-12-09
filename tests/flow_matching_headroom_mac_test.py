"""EN: regression test for the sign of the `t=1` MAC error.
CN: `t=1` MAC 误差符号的回归测试。

The Section 4 helper used `x0 - (v(x1,1)-x1)` where the target requires `x0 + (v(x1,1)-x1)`. The
sign error changes the coupling cost without changing its shape, so it is easy to miss in a smoke run.
"""

from __future__ import annotations

import numpy as np
import torch

from experiments.studies.flow_matching.run import VelocityMLP
from experiments.studies.flow_matching_headroom.common import mac_error
from experiments.studies.flow_matching_headroom.level0_section4 import _mac_error_matrix, _mac_error_pairs


def test_t1_mac_error_is_x0_plus_v_minus_x1() -> None:
    """EN: the matrix, the per-pair helper and the independent `common.mac_error` must agree.
    CN: 矩阵、逐对 helper 与独立的 `common.mac_error` 必须一致。"""
    torch.manual_seed(0)
    model = VelocityMLP(dim=2, hidden=8).eval()
    x0 = torch.randn(7, 2)
    x1 = torch.randn(7, 2)
    zero = torch.zeros(7, 1)
    one = torch.ones(7, 1)
    left = model(x0, zero) + x0
    right = model(x1, one) - x1
    first = ((left[:, None, :] - x1[None, :, :]) ** 2).sum(-1)
    second = ((x0[:, None, :] + right[None, :, :]) ** 2).sum(-1)
    expected = 0.5 * (first + second)
    matrix = _mac_error_matrix(model, x0, x1)
    pairs = _mac_error_pairs(model, x0, x1)
    assert torch.allclose(matrix, expected, atol=1e-6)
    assert torch.allclose(pairs, matrix.diagonal(), atol=1e-6)
    reference = mac_error(model, x0, x1)
    assert np.allclose(reference, matrix.detach().cpu().numpy(), atol=1e-6)
    wrong = 0.5 * (first + ((x0[:, None, :] - right[None, :, :]) ** 2).sum(-1))
    assert float((matrix - wrong).detach().abs().max()) > 1e-3
