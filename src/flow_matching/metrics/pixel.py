"""Identity-pixel FID and MMD metrics.

EN: `PixelFID` is the Fréchet distance between Gaussian fits to raw pixel vectors and
`RBFMMD` is a biased RBF-kernel maximum mean discrepancy on raw pixels. Both use identity
features (no pretrained encoder), subsample deterministically when a sample is larger than
`max_samples`, and evaluate in float64.

CN: `PixelFID` 是在原始像素向量上拟合高斯的 Fréchet 距离，`RBFMMD` 是原始像素上的有偏 RBF 核
最大均值差异。两者都使用恒等特征（无预训练编码器），样本超过 `max_samples` 时确定性下采样，
并在 float64 中计算。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
import numpy as np
from jaxtyping import Float
from scipy.linalg import LinAlgWarning
from scipy.spatial.distance import cdist, pdist

from ._common import as_sample_pair
from .fid import FeatureStatistics, frechet_distance

__all__ = ["PixelFID", "RBFMMD"]


def _subsample(
    samples: Float[np.ndarray, "n d"],
    *,
    max_samples: int,
    rng: np.random.Generator,
) -> Float[np.ndarray, "n d"]:
    """EN: deterministic without-replacement subsample. CN: 确定性的无放回下采样。"""
    if samples.shape[0] <= max_samples:
        return samples
    index = rng.choice(samples.shape[0], size=max_samples, replace=False)
    return samples[index]


def _kernel_mean(
    first: Float[np.ndarray, "n d"],
    second: Float[np.ndarray, "m d"],
    *,
    sigma: float,
    block: int = 512,
) -> float:
    """EN: mean RBF kernel over all pairs in blocks. CN: 分块计算所有配对上的 RBF 核均值。"""
    gamma = 1.0 / (2.0 * sigma * sigma)
    total = 0.0
    for row in range(0, first.shape[0], block):
        rows = first[row : row + block]
        for column in range(0, second.shape[0], block):
            cols = second[column : column + block]
            squared = cdist(rows, cols, metric="sqeuclidean")
            total += float(np.exp(-gamma * squared).sum())
    return total / float(first.shape[0] * second.shape[0])


@dataclass(frozen=True)
class RBFMMD:
    """Biased RBF-kernel MMD on identity pixel features.

    EN: Uses the median pairwise distance as the kernel bandwidth unless `bandwidth` is set.
    The same generated/reference arrays are normalised as for other metrics; no image-specific
    rescaling is applied.
    CN: 未设置 `bandwidth` 时使用中位两两距离作为核带宽；不做额外的图像重缩放。
    """

    bandwidth: float | None = None
    max_samples: int = 2048
    seed: int = 0
    name: str = field(default="pixel_mmd", init=False)

    def __post_init__(self) -> None:
        if self.bandwidth is not None and self.bandwidth <= 0.0:
            raise ValueError(f"bandwidth must be > 0, got {self.bandwidth}")
        if self.max_samples < 2:
            raise ValueError(f"max_samples must be >= 2, got {self.max_samples}")

    def __call__(
        self,
        generated: Float[np.ndarray, "n d"],
        reference: Float[np.ndarray, "m d"],
    ) -> float:
        """EN: return the biased pixel-space RBF MMD between the two samples.
        CN: 返回两个样本之间的有偏像素空间 RBF MMD。"""
        first, second = as_sample_pair(generated, reference, metric=self.name)
        first = _subsample(
            first, max_samples=self.max_samples, rng=np.random.default_rng(self.seed)
        )
        second = _subsample(
            second, max_samples=self.max_samples, rng=np.random.default_rng(self.seed)
        )
        if self.bandwidth is None:
            chunks: list[np.ndarray] = []
            if first.shape[0] > 1:
                chunks.append(pdist(first))
            if second.shape[0] > 1:
                chunks.append(pdist(second))
            if chunks:
                bandwidth = float(np.median(np.concatenate(chunks)))
            else:
                bandwidth = 1.0
        else:
            bandwidth = float(self.bandwidth)
        sigma = max(bandwidth, 1.0e-12)
        k_first = _kernel_mean(first, first, sigma=sigma)
        k_second = _kernel_mean(second, second, sigma=sigma)
        k_cross = _kernel_mean(first, second, sigma=sigma)
        return float(max(k_first + k_second - 2.0 * k_cross, 0.0))


@dataclass(frozen=True)
class PixelFID:
    """Fréchet distance between Gaussian fits to identity pixel vectors.

    EN: Raw pixels are used directly as the feature map; the covariance is the 784x784 (or
    `d x d`) covariance of sampled images. Use `RBFMMD` as the more robust primary metric on
    raw pixels.
    CN: 原始像素直接作为特征；协方差为采样图像的 ``d x d`` 协方差。原始像素上更稳健的主指标是
    `RBFMMD`。
    """

    max_samples: int = 4096
    seed: int = 0
    name: str = field(default="pixel_fid", init=False)

    def __post_init__(self) -> None:
        if self.max_samples < 2:
            raise ValueError(f"max_samples must be >= 2, got {self.max_samples}")

    def __call__(
        self,
        generated: Float[np.ndarray, "n d"],
        reference: Float[np.ndarray, "m d"],
    ) -> float:
        """EN: return the identity-pixel Fréchet distance. CN: 返回恒等像素特征的 Fréchet 距离。"""
        first, second = as_sample_pair(generated, reference, metric=self.name)
        first = _subsample(
            first, max_samples=self.max_samples, rng=np.random.default_rng(self.seed)
        )
        second = _subsample(
            second, max_samples=self.max_samples, rng=np.random.default_rng(self.seed)
        )
        first_stats = _gaussian_stats(first)
        second_stats = _gaussian_stats(second)
        with warnings.catch_warnings():
            # EN: near-singular pixel covariances still yield a finite principal square root.
            # CN: 近奇异的像素协方差仍会给出有限的主平方根；这里只抑制 SciPy 的数值告警。
            warnings.simplefilter("ignore", category=LinAlgWarning)
            return frechet_distance(first_stats, second_stats)


def _gaussian_stats(samples: Float[np.ndarray, "n d"]) -> FeatureStatistics:
    """EN: Gaussian mean/covariance statistics of pixel samples. CN: 像素样本的高斯均值/协方差。"""
    mean = samples.mean(axis=0)
    covariance = np.atleast_2d(np.cov(samples, rowvar=False))
    return FeatureStatistics(mean=mean, covariance=covariance, count=samples.shape[0])
