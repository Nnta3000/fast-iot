"""MNIST as a flow-matching pixel-space dataset.

EN: `MNISTDataset` reads an existing torchvision-style MNIST root and never downloads. The root
is explicit in `DatasetSpec.root`; construction validates the four uncompressed raw IDX files.
`torchvision` is imported lazily on the first `sample` call. Samples are flattened 28x28 grayscale
images of shape `(n, 784)` in `[-1, 1]`, returned as float32.

CN: `MNISTDataset` 读取一个已存在的 torchvision 风格 MNIST 根目录，绝不下载。根目录由
    `DatasetSpec.root` 显式给出；构造时检查四个未压缩的原始 IDX 文件。`torchvision` 在第一次
    `sample` 时才惰性导入。样本是展平的 28x28 灰度图像，形状 `(n, 784)`、取值 `[-1, 1]`，
    以 float32 返回。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from jaxtyping import Float, Shaped

from ..contracts import DatasetSpec, Split

__all__ = ["MNISTDataset", "MNIST_DIM"]

MNIST_DIM = 784
_MNIST_FOLDER = Path("MNIST") / "raw"
_REQUIRED_FILES: tuple[str, ...] = (
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
)


class MNISTDataset:
    """MNIST train/test splits behind the `contracts.Dataset` API.

    EN: The class never downloads and never silently falls back to another root. `split="train"`
    reads the 60k training split, `split="eval"` reads the 10k test split; both are cached as
    uint8 and converted to float32 only for the sampled rows. `rng` chooses the rows, so two calls
    with the same generator state return the same points.

    CN: 该类从不下载，也从不静默回退到其它根目录。`split="train"` 读取 60k 训练集，
    `split="eval"` 读取 10k 测试集；两者都以 uint8 缓存，只对抽样到的行转成 float32。
    `rng` 决定抽哪些行，因此相同生成器状态下的两次调用返回相同的点。
    """

    spec: DatasetSpec

    def __init__(self, spec: DatasetSpec) -> None:
        """Validate the spec and raw layout; do not import torchvision yet.

        EN: Missing root/folder/files raise `FileNotFoundError`; `dim != 784` raises `ValueError`.
        CN: 根目录、文件夹或文件缺失时抛出 `FileNotFoundError`；`dim != 784` 抛出 `ValueError`。
        """
        if spec.kind != "mnist":
            raise ValueError(f"MNISTDataset requires kind 'mnist', got {spec.kind!r}")
        if spec.dim != MNIST_DIM:
            raise ValueError(
                f"mnist has dimension {MNIST_DIM} (1 x 28 x 28), got spec.dim={spec.dim}"
            )
        if spec.root is None:
            raise ValueError(
                "mnist requires an explicit root; the dataset is never downloaded implicitly"
            )
        root = Path(spec.root).expanduser()
        self._validate_root(root)
        self.spec = spec
        self._root = root
        self._cache: dict[str, Shaped[np.ndarray, "n d"]] = {}

    @staticmethod
    def _validate_root(root: Path) -> None:
        """Raise a clear error unless `root` contains a complete MNIST raw layout.

        EN: torchvision 0.29 reads uncompressed `MNIST/raw/*-ubyte` files; checking them here
        reports an incomplete download before any lazy import or sampling.
        CN: torchvision 0.29 读取未压缩的 `MNIST/raw/*-ubyte` 文件；这里提前检查，能在任何惰性导入
        或抽样前报告不完整的下载。
        """
        if not root.is_dir():
            raise FileNotFoundError(
                f"MNIST root {root} does not exist; pass an explicit pre-downloaded root "
                "in DatasetSpec.root (download=False)"
            )
        folder = root / _MNIST_FOLDER
        if not folder.is_dir():
            raise FileNotFoundError(
                f"MNIST root {root} does not contain {_MNIST_FOLDER}/; "
                "the dataset must be prepared externally, download=False"
            )
        missing = [name for name in _REQUIRED_FILES if not (folder / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"MNIST root {root} is missing {', '.join(missing)} in {folder}/; "
                "the dataset must be prepared externally, download=False"
            )

    def _images(self, split: Split) -> Shaped[np.ndarray, "n d"]:
        """Load and cache one split as uint8 `(n, 784)` rows.

        EN: torchvision is imported lazily here; a toy-only installation or missing-root test
        does not need it.
        CN: `torchvision` 在这里惰性导入；只跑玩具数据或缺失根目录的测试不需要它。
        """
        cached = self._cache.get(split)
        if cached is not None:
            return cached
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        from torchvision import datasets  # lazy: only loading real data needs torchvision

        try:
            source = datasets.MNIST(
                root=str(self._root),
                train=split == "train",
                download=False,
            )
        except RuntimeError as error:
            raise FileNotFoundError(
                f"MNIST under {self._root} could not be read (download=False): {error}"
            ) from error
        images = np.asarray(source.data, dtype=np.uint8)
        if images.ndim != 3 or images.shape[1:] != (28, 28):
            raise ValueError(
                f"MNIST images must have shape (n, 28, 28), got {images.shape}"
            )
        flat = np.ascontiguousarray(images.reshape(images.shape[0], MNIST_DIM))
        self._cache[split] = flat
        return flat

    def sample(
        self,
        n: int,
        *,
        split: Split,
        rng: np.random.Generator,
    ) -> Float[np.ndarray, "n d"]:
        """Draw `n` images from the requested split.

        EN: Returns float32 C-contiguous rows in `[-1, 1]` with shape `(n, 784)`. When `n`
        exceeds the split size, rows are drawn with replacement; otherwise they are a fresh
        subset chosen by `rng`.
        CN: 返回形状 `(n, 784)`、取值 `[-1, 1]` 的 float32 C 连续行。`n` 超过该 split 的大小时
        有放回抽样；否则由 `rng` 抽取一个新的子集。
        """
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        images = self._images(split)
        index = rng.choice(images.shape[0], size=n, replace=n > images.shape[0])
        chosen = images[index]
        return np.ascontiguousarray(
            chosen.astype(np.float32) / np.float32(127.5) - np.float32(1.0)
        )
