"""CIFAR-10 as a flow-matching dataset.

EN: `CIFAR10Dataset` reads an existing torchvision-style CIFAR-10 root and never downloads. The
root is explicit in `DatasetSpec.root`; construction validates that the eight expected files are
present and fails with a clear error otherwise. `torchvision` is imported lazily on the first
`sample` call, so the toy datasets and their tests never need it. Samples are flattened RGB images
of shape `(n, 3072)` in `[0, 1]`, returned as float32 (half the memory of float64 for the 50k-image
training split).

CN: `CIFAR10Dataset` 读取一个已存在的 torchvision 风格 CIFAR-10 根目录，绝不下载。根目录由
    `DatasetSpec.root` 显式给出；构造时会检查八个必需文件是否存在，缺失时报清晰错误。`torchvision`
    在第一次 `sample` 时才惰性导入，因此玩具数据集及其测试从不需要它。样本是展平的 RGB 图像，
    形状 `(n, 3072)`、取值 `[0, 1]`，以 float32 返回（对 5 万张训练集而言内存是 float64 的一半）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from jaxtyping import Float, Shaped

from ..contracts import DatasetSpec, Split

__all__ = ["CIFAR10Dataset", "CIFAR10_DIM"]

CIFAR10_DIM = 3072
_CIFAR10_FOLDER = "cifar-10-batches-py"
_REQUIRED_FILES: tuple[str, ...] = (
    "data_batch_1",
    "data_batch_2",
    "data_batch_3",
    "data_batch_4",
    "data_batch_5",
    "test_batch",
    "batches.meta",
)


class CIFAR10Dataset:
    """CIFAR-10 train/test splits behind the `contracts.Dataset` API.

    EN: The class never downloads and never silently falls back to another root. `split="train"`
    reads torchvision's `data_batch_*` files, `split="eval"` reads `test_batch`; both are cached
    as uint8 and converted to float32 only for the rows that are sampled. `rng` chooses the rows,
    so two calls with the same generator state return the same points.

    CN: 该类从不下载，也从不静默回退到其它根目录。`split="train"` 读取 torchvision 的
    `data_batch_*`，`split="eval"` 读取 `test_batch`；两者都以 uint8 缓存，只对抽样到的行转成
    float32。`rng` 决定抽哪些行，因此相同生成器状态下的两次调用返回相同的点。
    """

    spec: DatasetSpec

    def __init__(self, spec: DatasetSpec) -> None:
        """Validate the spec and the on-disk layout; do not import torchvision yet.

        EN: A missing root, a missing `cifar-10-batches-py/` directory or a missing batch file
        raises `FileNotFoundError` with the expected path; `dim != 3072` raises `ValueError`.
        CN: 根目录、`cifar-10-batches-py/` 目录或批次文件缺失时抛出带期望路径的
        `FileNotFoundError`；`dim != 3072` 抛出 `ValueError`。
        """
        if spec.kind != "cifar10":
            raise ValueError(f"CIFAR10Dataset requires kind 'cifar10', got {spec.kind!r}")
        if spec.dim != CIFAR10_DIM:
            raise ValueError(
                f"cifar10 has dimension {CIFAR10_DIM} (3 x 32 x 32), got spec.dim={spec.dim}"
            )
        if spec.root is None:
            raise ValueError(
                "cifar10 requires an explicit root; the dataset is never downloaded implicitly"
            )
        root = Path(spec.root).expanduser()
        self._validate_root(root)
        self.spec = spec
        self._root = root
        self._cache: dict[str, Shaped[np.ndarray, "n d"]] = {}

    @staticmethod
    def _validate_root(root: Path) -> None:
        """Raise a clear error unless `root` contains a complete torchvision CIFAR-10 layout.

        EN: torchvision checks both train and test batch files plus the metadata on every
        instantiation, regardless of the split; checking the same set here means a missing file
        is reported before any lazy import or sampling.
        CN: torchvision 每次实例化都会检查训练与测试批次文件以及元数据，与 split 无关；这里检查
        同一组文件，因此缺失文件会在任何惰性导入或抽样之前报告。
        """
        if not root.is_dir():
            raise FileNotFoundError(
                f"CIFAR-10 root {root} does not exist; pass an explicit pre-downloaded root "
                "in DatasetSpec.root (download=False)"
            )
        folder = root / _CIFAR10_FOLDER
        if not folder.is_dir():
            raise FileNotFoundError(
                f"CIFAR-10 root {root} does not contain {_CIFAR10_FOLDER}/; "
                "the dataset must be prepared externally, download=False"
            )
        missing = [name for name in _REQUIRED_FILES if not (folder / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"CIFAR-10 root {root} is missing {', '.join(missing)} in {folder}/; "
                "the dataset must be prepared externally, download=False"
            )

    def _images(self, split: Split) -> Shaped[np.ndarray, "n d"]:
        """Load and cache one split as uint8 `(n, 3072)` rows.

        EN: torchvision is imported here, not at module import, so a toy-only installation or a
        missing-root test does not need it.
        CN: `torchvision` 在此处导入而非模块导入时，因此只跑玩具数据或缺失根目录的测试不需要它。
        """
        cached = self._cache.get(split)
        if cached is not None:
            return cached
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        from torchvision import datasets  # lazy: only loading real data needs torchvision

        try:
            source = datasets.CIFAR10(
                root=str(self._root),
                train=split == "train",
                download=False,
            )
        except RuntimeError as error:
            # torchvision also rejects corrupted/md5-mismatched files with RuntimeError.
            raise FileNotFoundError(
                f"CIFAR-10 under {self._root} could not be read (download=False): {error}"
            ) from error
        images = np.asarray(source.data, dtype=np.uint8)
        flat = np.ascontiguousarray(images.reshape(images.shape[0], CIFAR10_DIM))
        self._cache[split] = flat
        return flat

    def sample(
        self,
        n: int,
        *,
        split: Split,
        rng: np.random.Generator,
    ) -> Float[np.ndarray, "n d"]:
        """Draw `n` images from the requested split, uniformly without replacement if possible.

        EN: Returns float32 C-contiguous rows in `[0, 1]` with shape `(n, 3072)`. When `n` exceeds
        the split size, rows are drawn with replacement so the request is always satisfiable;
        otherwise they are a fresh subset chosen by `rng`.
        CN: 返回形状 `(n, 3072)`、取值 `[0, 1]` 的 float32 C 连续行。`n` 超过该 split 的大小时
        有放回抽样，以保证请求总能满足；否则由 `rng` 抽取一个新的子集。
        """
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        images = self._images(split)
        index = rng.choice(images.shape[0], size=n, replace=n > images.shape[0])
        chosen = images[index]
        return np.ascontiguousarray(chosen.astype(np.float32) / np.float32(255.0))
