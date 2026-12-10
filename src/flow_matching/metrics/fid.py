"""Fréchet Inception Distance with an explicit, lazy Inception dependency.

CN: FID/Fréchet 距离；`torchvision` 与预训练权重都是惰性加载，且默认**不下载**。缺少权重时给出明确错误，
并说明显式获取方式。所有特征提取都在 `torch.no_grad()` 下进行。
EN: FID / Fréchet distance. `torchvision` and the pretrained weights are loaded lazily, and nothing
is downloaded by default. Missing weights raise a clear error naming the explicit opt-ins. Feature
extraction always runs under `torch.no_grad()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float, Shaped
from torch import nn

__all__ = ["FID", "FeatureStatistics", "FrechetDistance", "frechet_distance"]


@dataclass(frozen=True)
class FeatureStatistics:
    """Mean and covariance of Inception features.

    CN: Inception 特征的均值与协方差；可预先计算并复用，避免重复提取参考集特征。
    EN: Mean and covariance of Inception features. It can be computed once and reused, so a
    reference set is not featurised again for every generated batch.
    """

    mean: Float[np.ndarray, "features"]
    covariance: Float[np.ndarray, "features features"]
    count: int

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float64)
        covariance = np.asarray(self.covariance, dtype=np.float64)
        if mean.ndim != 1 or mean.shape[0] < 1:
            raise ValueError(f"mean must be a non-empty 1-D array, got shape {mean.shape}")
        if covariance.shape != (mean.shape[0], mean.shape[0]):
            raise ValueError(
                f"covariance must have shape {(mean.shape[0], mean.shape[0])}, "
                f"got {covariance.shape}"
            )
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(covariance)):
            raise ValueError("feature mean and covariance must be finite")
        if self.count < 1:
            raise ValueError(f"count must be >= 1, got {self.count}")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "covariance", covariance)


def _matrix_sqrt(
    matrix: Float[np.ndarray, "features features"],
) -> Float[np.ndarray, "features features"]:
    """Return the principal matrix square root across SciPy versions.

    CN: 跨 SciPy 版本返回主平方根：旧版本返回 `(root, errest)`，新版本只返回 `root`。

    Args:
        matrix: square matrix.

    Returns:
        The (possibly complex) principal square root as an array.
    """
    from scipy import linalg

    root = linalg.sqrtm(matrix)
    if isinstance(root, tuple):
        root = root[0]
    return np.asarray(root)


def frechet_distance(first: FeatureStatistics, second: FeatureStatistics) -> float:
    """Fréchet distance between two feature Gaussians.

    CN: 两个特征高斯之间的 Fréchet 距离；与 pytorch-fid 的公式相同，先对协方差乘积取实矩阵平方根。

    Args:
        first: statistics of the first feature set.
        second: statistics of the second feature set.

    Returns:
        The non-negative Fréchet distance.

    Raises:
        ValueError: if the feature dimensions differ.
        RuntimeError: if the matrix square root is numerically unusable.
    """
    if first.mean.shape != second.mean.shape:
        raise ValueError(
            f"feature dimensions differ: {first.mean.shape[0]} and {second.mean.shape[0]}"
        )
    difference = first.mean - second.mean
    product = first.covariance @ second.covariance
    covariance_mean = _matrix_sqrt(product)
    if not np.all(np.isfinite(covariance_mean)):
        # EN: The product is rank-deficient for degenerate batches; a small ridge makes the square
        # root finite, which is the same guard pytorch-fid applies.
        # CN: 退化批次会让乘积秩亏；小岭项使平方根有限，与 pytorch-fid 的处理一致。
        ridge = 1e-6 * np.eye(product.shape[0], dtype=np.float64)
        covariance_mean = _matrix_sqrt(
            (first.covariance + ridge) @ (second.covariance + ridge)
        )
    if np.iscomplexobj(covariance_mean):
        covariance_mean = covariance_mean.real
    value = float(
        difference @ difference
        + np.trace(first.covariance)
        + np.trace(second.covariance)
        - 2.0 * np.trace(covariance_mean)
    )
    if not np.isfinite(value):
        raise RuntimeError(f"FID is not finite: {value!r}")
    return float(max(value, 0.0))


class FID:
    """Fréchet Inception Distance against a reference image set.

    EN: Images are accepted as `(n, c, h, w)` NCHW arrays or flattened `(n, c*h*w)`. Float arrays
    must lie in `[0, 1]`; uint8 arrays are divided by 255. The Inception-V3 weights are **never
    downloaded implicitly**: either pre-populate the torch hub cache, pass `allow_download=True`
    explicitly, or pass a local `weights_path`. Features use torchvision's Inception-V3 with
    `transform_input=False`, matching the pytorch-fid preprocessing used by the source study.
    CN: 图像可为 `(n, c, h, w)` NCHW 或展平的 `(n, c*h*w)`。浮点数组必须在 `[0, 1]`，uint8 数组除以 255。
    Inception-V3 权重**绝不隐式下载**：可预先填充 torch hub 缓存、显式传 `allow_download=True`，或传本地
    `weights_path`。特征使用 torchvision Inception-V3 且 `transform_input=False`，与源研究 pytorch-fid
    的预处理一致。
    """

    name: str = "fid"

    def __init__(
        self,
        *,
        device: str = "auto",
        batch_size: int = 64,
        allow_download: bool = False,
        weights_path: str | Path | None = None,
    ) -> None:
        """Configure the metric; no torchvision import or download happens here.

        CN: 仅保存配置；此处不导入 torchvision，也不下载任何文件。

        Args:
            device: torch device string, or `"auto"` for CUDA when available.
            batch_size: number of images featurised per forward pass.
            allow_download: explicit opt-in to fetch the pretrained weights from the torch hub.
            weights_path: explicit local Inception-V3 state dict; checked here and never downloaded.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.batch_size = batch_size
        self.allow_download = allow_download
        self.device = device
        self.weights_path = Path(weights_path) if weights_path is not None else None
        if self.weights_path is not None and not self.weights_path.is_file():
            raise FileNotFoundError(
                f"FID weights_path does not exist: {self.weights_path}. The metric never downloads "
                "weights implicitly; pass a valid local state dict or allow_download=True."
            )
        self._model: nn.Module | None = None
        self._resolved_device: torch.device | None = None

    def __call__(
        self,
        generated: Shaped[np.ndarray, "n c h w"] | Shaped[np.ndarray, "n pixels"],
        reference: Shaped[np.ndarray, "m c h w"] | Shaped[np.ndarray, "m pixels"],
    ) -> float:
        """Return FID between generated and reference images.

        CN: 返回生成图像与参考图像之间的 FID。

        Args:
            generated: generated images.
            reference: reference images.

        Returns:
            The Fréchet distance between their Inception feature Gaussians.
        """
        return frechet_distance(self.statistics(generated), self.statistics(reference))

    @torch.no_grad()
    def statistics(
        self,
        images: Shaped[np.ndarray, "n c h w"] | Shaped[np.ndarray, "n pixels"],
    ) -> FeatureStatistics:
        """Compute Inception feature statistics for one image set.

        CN: 计算一组图像的 Inception 特征统计量。

        Args:
            images: `(n, c, h, w)` NCHW or flattened `(n, c*h*w)` images.

        Returns:
            Mean, covariance and count of the 2048-d features.
        """
        model, device = self._ensure_model()
        tensor = _as_float_images(images, name="images")
        features: list[torch.Tensor] = []
        for start in range(0, tensor.shape[0], self.batch_size):
            batch = tensor[start : start + self.batch_size].to(device)
            if batch.shape[-2:] != (299, 299):
                batch = F.interpolate(
                    batch, size=(299, 299), mode="bilinear", align_corners=False
                )
            output = model(batch)
            if not isinstance(output, torch.Tensor):
                raise TypeError(
                    f"Inception-V3 returned {type(output).__name__}, expected a tensor"
                )
            features.append(output.flatten(1).double().cpu())
        matrix = torch.cat(features, dim=0).numpy()
        covariance = np.cov(matrix, rowvar=False)
        return FeatureStatistics(
            mean=matrix.mean(axis=0),
            covariance=np.asarray(covariance, dtype=np.float64),
            count=int(matrix.shape[0]),
        )

    def _ensure_model(self) -> tuple[nn.Module, torch.device]:
        """Load Inception-V3 once, checking weight availability before any network access.

        CN: 只加载一次 Inception-V3；在任何网络访问之前先检查权重是否可用。

        Returns:
            The eval-mode feature network and the device it runs on.
        """
        if self._model is not None and self._resolved_device is not None:
            return self._model, self._resolved_device
        try:
            from torchvision.models import Inception_V3_Weights, inception_v3
        except ImportError as exc:
            raise ImportError(
                "FID requires torchvision; install it with `pip install torchvision`. "
                "The library imports it lazily and never downloads data implicitly."
            ) from exc

        if self.weights_path is not None:
            model = inception_v3(aux_logits=True, transform_input=False, init_weights=False)
            state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
            if not isinstance(state, dict):
                raise RuntimeError(
                    f"FID weights_path must contain a state dict, got {type(state).__name__}"
                )
            typed_state: dict[str, torch.Tensor] = {}
            for key, value in state.items():
                if not isinstance(key, str) or not isinstance(value, torch.Tensor):
                    raise TypeError(
                        "FID weights_path must contain a plain state dict of tensors"
                    )
                typed_state[key] = value
            missing, unexpected = model.load_state_dict(typed_state, strict=False)
            # EN: pytorch-fid ships the same network without the classifier head, so only `fc.*`
            # keys may be missing.
            # CN: pytorch-fid 的权重来自同一网络但去掉了分类头，因此只允许缺少 `fc.*`。
            missing_features = [key for key in missing if not key.startswith("fc.")]
            if missing_features or unexpected:
                raise RuntimeError(
                    f"FID weights_path {self.weights_path} is not an Inception-V3 state dict: "
                    f"missing={missing_features[:3]}, unexpected={unexpected[:3]}"
                )
        else:
            weights = Inception_V3_Weights.DEFAULT
            if not self.allow_download:
                checkpoint = _checkpoint_path(weights.url)
                if not checkpoint.is_file():
                    raise RuntimeError(
                        "FID needs the pretrained Inception-V3 weights, but they are not cached "
                        f"at {checkpoint}. FID never downloads implicitly: pass "
                        "allow_download=True to fetch them, pass weights_path=<local state dict>, "
                        "or pre-populate the torch hub cache."
                    )
            try:
                model = inception_v3(
                    weights=weights, aux_logits=True, transform_input=False
                )
            except Exception as exc:  # interop boundary: torchvision raises several types
                raise RuntimeError(
                    "FID could not load the pretrained Inception-V3 weights. Pre-populate the "
                    "torch hub cache, pass a local weights_path, or allow_download=True."
                ) from exc

        setattr(model, "fc", nn.Identity())
        resolved = _resolve_device(self.device)
        model = model.to(resolved).eval()
        self._model = model
        self._resolved_device = resolved
        return model, resolved


# EN: The specification names the class `FID`; the descriptive alias is exported too.
# CN: 规范中的类名是 `FID`；同时导出描述性别名。
FrechetDistance = FID


def _resolve_device(device: str) -> torch.device:
    """Resolve FID's device string.

    CN: 解析 FID 的设备字符串。

    Args:
        device: explicit device or `"auto"`.

    Returns:
        CUDA when available for `"auto"`, otherwise CPU.
    """
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _checkpoint_path(url: str) -> Path:
    """Return the torch-hub cache path torchvision would use for `url`.

    EN: Mirrors `torch.hub.load_state_dict_from_url`'s cache location without touching the network.
    CN: 与 `torch.hub.load_state_dict_from_url` 的缓存位置一致，但不访问网络。

    Args:
        url: the weights URL advertised by torchvision.

    Returns:
        The expected cached checkpoint path.
    """
    return Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[-1]


def _as_float_images(
    images: Shaped[np.ndarray, "n c h w"] | Shaped[np.ndarray, "n pixels"],
    *,
    name: str,
) -> Float[torch.Tensor, "n c h w"]:
    """Validate image arrays and convert them to float NCHW in `[0, 1]`.

    CN: 校验图像数组并转为 `[0, 1]` 的浮点 NCHW 张量。

    Args:
        images: NCHW or flattened image array.
        name: argument name used in error messages.

    Returns:
        A float32 `(n, 3, h, w)` tensor in `[0, 1]`.

    Raises:
        ValueError: if the shape, channel count, value range or sample count is invalid.
        TypeError: if the dtype is neither integer nor floating.
    """
    array = np.asarray(images)
    if array.ndim == 2:
        pixels = array.shape[1]
        if pixels % 3 != 0:
            raise ValueError(
                f"{name} must have 3 * side * side columns for RGB images, got {pixels}"
            )
        side_squared = pixels // 3
        side = int(np.sqrt(float(side_squared)))
        if side * side != side_squared:
            raise ValueError(
                f"{name} has {pixels} columns, which is not 3 * side * side"
            )
        array = array.reshape(array.shape[0], 3, side, side)
    elif array.ndim == 4:
        if array.shape[1] != 3:
            raise ValueError(
                f"{name} must have 3 RGB channels in NCHW layout, got shape {array.shape}"
            )
    else:
        raise ValueError(
            f"{name} must be (n, c, h, w) or (n, c*h*w), got shape {array.shape}"
        )
    if array.shape[0] < 2:
        raise ValueError(f"{name} needs at least two images to estimate a covariance")
    if array.shape[2] < 1 or array.shape[3] < 1:
        raise ValueError(f"{name} must have positive height and width, got {array.shape}")

    if np.issubdtype(array.dtype, np.integer):
        if array.min() < 0 or array.max() > 255:
            raise ValueError(f"{name} integer images must lie in [0, 255]")
        float_array = array.astype(np.float32) / 255.0
    elif np.issubdtype(array.dtype, np.floating):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains NaN or infinite values")
        if array.min() < 0.0 or array.max() > 1.0:
            raise ValueError(f"{name} float images must lie in [0, 1]")
        float_array = array.astype(np.float32)
    else:
        raise TypeError(
            f"{name} must be an integer or floating array, got dtype {array.dtype}"
        )
    return torch.from_numpy(float_array)
