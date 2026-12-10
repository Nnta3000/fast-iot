"""Tests for the flow-matching velocity models.

EN: Covers the `contracts.VelocityModel` surface (shape, dtype, finiteness), time
conditioning, parameter counts, input validation, CPU execution and a graceful GPU test.
CN: 覆盖 `contracts.VelocityModel` 接口（形状、dtype、有限性）、时间条件、参数量、输入校验、
    CPU 执行，以及可优雅跳过的 GPU 测试。
"""

from __future__ import annotations

from typing import Literal, cast

import pytest
import torch
from torch import nn

from flow_matching.config import ModelConfig
from flow_matching.contracts import VelocityModel
from flow_matching.models import DiT, VelocityMLP, build_model
from flow_matching.models import ModelConfig as ExportedModelConfig
from flow_matching.models.mlp import fourier_time_features

CPU = torch.device("cpu")


def _tiny_mlp() -> VelocityMLP:
    """A small deterministic MLP for fast tests."""
    torch.manual_seed(0)
    return VelocityMLP(
        3, ModelConfig(kind="mlp", hidden=16, depth=2, time_features=4)
    )


def _tiny_dit() -> DiT:
    """A small deterministic DiT for fast tests (8x8 images, 3 channels)."""
    torch.manual_seed(0)
    return DiT(
        ModelConfig(kind="dit", patch=4, image_size=8, base_channels=32, blocks=1)
    )


def _expected_mlp_parameters(
    dim: int, hidden: int, depth: int, time_features: int
) -> int:
    """Parameter count implied by the documented MLP layout."""
    total = (dim + 1 + 2 * time_features) * hidden + hidden
    total += (depth - 1) * (hidden * hidden + hidden)
    total += hidden * dim + dim
    return total


def test_exported_model_config_is_the_shared_config() -> None:
    assert ExportedModelConfig is ModelConfig


@pytest.mark.parametrize(
    ("count", "expected_width"),
    [(0, 1), (1, 3), (4, 9), (7, 15)],
)
def test_fourier_time_features_shape(count: int, expected_width: int) -> None:
    t = torch.rand(5)
    features = fourier_time_features(t, count)
    assert features.shape == (5, expected_width)
    assert torch.isfinite(features).all()
    # CN: 第一列始终是 t 本身。
    # EN: The first column is always `t` itself.
    torch.testing.assert_close(features[:, 0], t)


def test_velocity_mlp_satisfies_contract() -> None:
    model = _tiny_mlp()
    assert isinstance(model, VelocityModel)
    x = torch.randn(5, 3)
    t = torch.rand(5)
    out = model(x, t)

    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert out.device.type == "cpu"
    assert torch.isfinite(out).all()


def test_velocity_mlp_time_conditioning_changes_output() -> None:
    model = _tiny_mlp()
    x = torch.randn(8, 3)
    with torch.no_grad():
        first = model(x, torch.full((8,), 0.1))
        second = model(x, torch.full((8,), 0.9))

    # CN: 同一 x、不同 t 必须产生不同速度，否则时间条件没有接上。
    # EN: The same `x` at different `t` must give different velocities, otherwise the time
    #     conditioning is not connected.
    assert not torch.allclose(first, second)
    assert float((first - second).abs().max()) > 1e-6


def _tiny_mlp_with(*, hidden: int = 16, depth: int = 2) -> VelocityMLP:
    """Build a deterministic 3-D MLP with the requested width and depth."""
    torch.manual_seed(0)
    return VelocityMLP(
        3,
        ModelConfig(kind="mlp", hidden=hidden, depth=depth, time_features=4),
    )


def test_velocity_mlp_parameter_count_matches_config() -> None:
    cases = [
        (2, 16, 1, 0),
        (3, 16, 2, 4),
        (3, 32, 2, 4),
        (5, 16, 3, 4),
    ]
    for dim, hidden, depth, time_features in cases:
        torch.manual_seed(0)
        model = VelocityMLP(
            dim,
            ModelConfig(
                kind="mlp",
                hidden=hidden,
                depth=depth,
                time_features=time_features,
            ),
        )
        observed = sum(parameter.numel() for parameter in model.parameters())
        expected = _expected_mlp_parameters(dim, hidden, depth, time_features)
        assert observed == expected

    wide = sum(p.numel() for p in _tiny_mlp_with(hidden=32).parameters())
    narrow = sum(p.numel() for p in _tiny_mlp_with(hidden=16).parameters())
    deep = sum(p.numel() for p in _tiny_mlp_with(depth=3).parameters())
    shallow = sum(p.numel() for p in _tiny_mlp_with(depth=1).parameters())
    assert wide > narrow
    assert deep > shallow


@pytest.mark.parametrize("activation", ["silu", "relu", "gelu"])
def test_velocity_mlp_activations(activation: Literal["silu", "relu", "gelu"]) -> None:
    torch.manual_seed(0)
    model = VelocityMLP(
        3, ModelConfig(kind="mlp", hidden=16, depth=2, activation=activation)
    )
    out = model(torch.randn(4, 3), torch.rand(4))
    assert out.shape == (4, 3)
    assert torch.isfinite(out).all()


def test_velocity_mlp_rejects_unknown_activation() -> None:
    unknown = cast("Literal['silu', 'relu', 'gelu']", "swish")
    with pytest.raises(ValueError, match="unknown activation"):
        VelocityMLP(3, ModelConfig(kind="mlp", activation=unknown))


def test_velocity_mlp_rejects_invalid_construction() -> None:
    with pytest.raises(ValueError, match="dim must be >= 1"):
        VelocityMLP(0, ModelConfig())
    with pytest.raises(ValueError, match="kind == 'mlp'"):
        VelocityMLP(3, ModelConfig(kind="dit"))
    with pytest.raises(ValueError, match="time_features must be >= 0"):
        VelocityMLP(3, ModelConfig(kind="mlp", time_features=-1))


def test_velocity_mlp_rejects_invalid_inputs() -> None:
    model = _tiny_mlp()
    with pytest.raises(ValueError, match=r"x must have shape \(b, dim\)"):
        model(torch.randn(4), torch.rand(1))
    with pytest.raises(ValueError, match="x has last dimension"):
        model(torch.randn(4, 4), torch.rand(4))
    with pytest.raises(ValueError, match=r"t must have shape \(b,\)"):
        model(torch.randn(4, 3), torch.rand(4, 1))
    with pytest.raises(ValueError, match="t has batch size"):
        model(torch.randn(4, 3), torch.rand(3))


def test_dit_satisfies_contract() -> None:
    model = _tiny_dit()
    assert isinstance(model, VelocityModel)
    assert model.flat_dim == 3 * 8 * 8
    x = torch.randn(2, model.flat_dim)
    t = torch.rand(2)
    out = model(x, t)

    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert out.device.type == "cpu"
    assert torch.isfinite(out).all()


def test_dit_time_conditioning_changes_output() -> None:
    model = _tiny_dit()
    x = torch.randn(3, model.flat_dim)
    with torch.no_grad():
        first = model(x, torch.full((3,), 0.1))
        second = model(x, torch.full((3,), 0.9))

    assert not torch.allclose(first, second)
    assert float((first - second).abs().max()) > 1e-6


def test_dit_parameter_count_is_reasonable() -> None:
    tiny = sum(parameter.numel() for parameter in _tiny_dit().parameters())
    # CN: 小配置约 2.7e4 参数；范围足够宽以允许实现细节，但能抓住量级错误。
    # EN: The tiny config has ~2.7e4 parameters; the range is wide enough for implementation
    #     details but still catches an order-of-magnitude error.
    assert 10_000 < tiny < 500_000

    torch.manual_seed(0)
    default = DiT(ModelConfig(kind="dit"))
    count = sum(parameter.numel() for parameter in default.parameters())
    # CN: 默认配置（256 宽、6 块、32x32 图像）约 7.5e6 参数。
    # EN: The default config (width 256, 6 blocks, 32x32 images) has ~7.5e6 parameters.
    assert 1_000_000 < count < 20_000_000

    torch.manual_seed(0)
    two_blocks = DiT(
        ModelConfig(kind="dit", patch=4, image_size=8, base_channels=32, blocks=2)
    )
    two = sum(parameter.numel() for parameter in two_blocks.parameters())
    assert two > tiny


def test_dit_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="kind == 'dit'"):
        DiT(ModelConfig(kind="mlp"))
    with pytest.raises(ValueError, match="blocks must be >= 1"):
        DiT(
            ModelConfig(
                kind="dit", image_size=8, patch=4, base_channels=32, blocks=0
            )
        )
    with pytest.raises(ValueError, match="base_channels"):
        DiT(
            ModelConfig(
                kind="dit", image_size=8, patch=4, base_channels=30, blocks=1
            )
        )
    with pytest.raises(ValueError, match="divisible by"):
        DiT(ModelConfig(kind="dit", image_size=8, patch=3))


def test_dit_rejects_invalid_inputs() -> None:
    model = _tiny_dit()
    with pytest.raises(ValueError, match=r"x must have shape \(b, d\)"):
        model(torch.randn(model.flat_dim), torch.rand(1))
    with pytest.raises(ValueError, match="x has last dimension"):
        model(torch.randn(2, model.flat_dim + 1), torch.rand(2))
    with pytest.raises(ValueError, match=r"t must have shape \(b,\)"):
        model(torch.randn(2, model.flat_dim), torch.rand(2, 1))
    with pytest.raises(ValueError, match="t has batch size"):
        model(torch.randn(2, model.flat_dim), torch.rand(1))


def test_build_model_dispatches_on_kind() -> None:
    torch.manual_seed(0)
    mlp = build_model(ModelConfig(kind="mlp", hidden=16, depth=1), dim=2)
    assert isinstance(mlp, VelocityMLP)
    assert mlp(torch.randn(4, 2), torch.rand(4)).shape == (4, 2)

    dit_config = ModelConfig(
        kind="dit", patch=4, image_size=8, base_channels=32, blocks=1
    )
    torch.manual_seed(0)
    dit = build_model(dit_config, dim=3 * 8 * 8)
    assert isinstance(dit, DiT)
    assert dit(torch.randn(2, 3 * 8 * 8), torch.rand(2)).shape == (2, 3 * 8 * 8)


def test_build_model_rejects_bad_dimension() -> None:
    with pytest.raises(ValueError, match="dim must be >= 1"):
        build_model(ModelConfig(kind="mlp"), dim=0)
    with pytest.raises(ValueError, match="image_size"):
        build_model(
            ModelConfig(
                kind="dit", patch=4, image_size=8, base_channels=32, blocks=1
            ),
            dim=8 * 8,
        )


def test_build_model_rejects_unknown_kind() -> None:
    unknown = cast("Literal['mlp', 'dit']", "cnn")
    with pytest.raises(ValueError, match="unknown model kind"):
        build_model(ModelConfig(kind=unknown), dim=2)


def _velocity(model: nn.Module, dim: int) -> torch.Tensor:
    """Run one batch through a model using the contract's `(b,)` time shape."""
    x = torch.randn(4, dim)
    t = torch.rand(4)
    out = model(x, t)
    assert isinstance(out, torch.Tensor)
    return out


def test_models_have_finite_gradients() -> None:
    for model, dim in ((_tiny_mlp(), 3), (_tiny_dit(), 3 * 8 * 8)):
        model.zero_grad(set_to_none=True)
        _velocity(model, dim).pow(2).mean().backward()
        grads = [parameter.grad for parameter in model.parameters()]
        assert all(grad is not None for grad in grads)
        assert all(torch.isfinite(grad).all() for grad in grads if grad is not None)


def test_models_run_on_cpu_device() -> None:
    for model, dim in ((_tiny_mlp(), 3), (_tiny_dit(), 3 * 8 * 8)):
        model = model.to(CPU)
        output = _velocity(model, dim)
        assert output.device.type == "cpu"
        assert all(parameter.device.type == "cpu" for parameter in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_models_run_on_cuda_device() -> None:
    device = torch.device("cuda")
    for model, dim in ((_tiny_mlp(), 3), (_tiny_dit(), 3 * 8 * 8)):
        model = model.to(device)
        x = torch.randn(4, dim, device=device)
        t = torch.rand(4, device=device)
        output = model(x, t)
        assert output.device.type == "cuda"
        assert output.shape == x.shape
        assert torch.isfinite(output).all()
