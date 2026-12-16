"""
EN: **Re-score the saved MNIST grid samples with a small MNIST classifier.**

    Trains (or loads) a small CNN classifier on the MNIST train split, verifies its accuracy
    on the test split, and evaluates every saved arm/seed/weighting (`ema` and `raw`) with:
    - Fréchet distance between the classifier's 64-d penultimate features;
    - top-1 class coverage over the 10 MNIST classes;
    - mean softmax confidence;
    - predicted class histogram and normalized class entropy.

    The generative models are not retrained; only the already saved `samples_*.npz` arrays
    are read. Real-vs-real classifier-feature floors are computed from the same disjoint
    train draws used by the original grid. Outputs are `classifier_rescore.json` and
    `classifier_rescore.csv` in the study output directory.

CN: **用小型 MNIST 分类器对已保存的 MNIST 网格样本重新评分。**

    在 MNIST 训练集上训练（或加载）一个小型 CNN 分类器，在测试集上核验准确率，然后对每个已保存
    的 臂/seed/权重（`ema` 与 `raw`）计算：
    - 分类器 64 维倒数第二层特征的 Fréchet 距离；
    - 10 个 MNIST 类别的 top-1 类别覆盖率；
    - 平均 softmax 置信度；
    - 预测类别直方图与归一化类别熵。

    不重新训练生成模型，只读取已经保存的 `samples_*.npz` 数组。真实对真实分类器特征底线由原始
    网格使用的同一组不相交训练抽样计算。输出写入研究输出目录的 `classifier_rescore.json` 与
    `classifier_rescore.csv`。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mnist_grid.rescore_classifier
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import nn, Tensor

from flow_matching.config import DatasetSpec
from flow_matching.contracts import Dataset
from flow_matching.data import build_dataset
from scipy.linalg import LinAlgWarning

from flow_matching.metrics import FeatureStatistics, frechet_distance

OUT: Path = Path("experiments/out/one_step/mnist_grid")
MNIST_ROOT: str = "/home/agent/Documents/mnist"
CLASSIFIER_PATH: Path = OUT / "mnist_classifier.pt"
ARMS: tuple[str, ...] = (
    "Drift",
    "pMF",
    "MeanFlowDrift",
    "IntermediateDrift",
    "IntermediateMultiDrift",
    "pMF+Drift",
    "pMF+IntermediateDrift",
    "pMF+IntermediateMultiDrift",
)
SEEDS: tuple[int, ...] = (0, 1, 2)
WEIGHTINGS: tuple[str, ...] = ("ema", "raw")
NUM_CLASSES: int = 10
FEATURE_DIM: int = 64
CLASSIFIER_EPOCHS: int = 10
CLASSIFIER_BATCH: int = 256
CLASSIFIER_LR: float = 1.0e-3
CLASSIFIER_SEED: int = 0
EVAL_SAMPLES: int = 2_048


class SmallMNISTClassifier(nn.Module):
    """Small two-conv MNIST classifier with a 64-d penultimate feature layer.

    EN: The forward pass returns `(logits, features)`. `features` are the post-ReLU 64-d
    penultimate activations used for the classifier-feature Fréchet distance; `logits` are the
    10 class scores used for top-1 class coverage and softmax confidence.
    CN: 前向返回 `(logits, features)`。`features` 是 ReLU 后的 64 维倒数第二层激活，用于分类器特征
    Fréchet 距离；`logits` 是 10 类得分，用于 top-1 类别覆盖率与 softmax 置信度。
    """

    def __init__(self, feature_dim: int = FEATURE_DIM) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, self.feature_dim)
        self.fc2 = nn.Linear(self.feature_dim, NUM_CLASSES)

    def forward(
        self, x: Float[Tensor, "batch 1 28 28"]
    ) -> tuple[Float[Tensor, "batch classes"], Float[Tensor, "batch features"]]:
        """EN: classify a batch of 28x28 images. CN: 对一批 28x28 图像分类。"""
        hidden = F.relu(self.conv1(x))
        hidden = F.max_pool2d(hidden, 2)
        hidden = F.relu(self.conv2(hidden))
        hidden = F.max_pool2d(hidden, 2)
        features = F.relu(self.fc1(hidden.flatten(1)))
        logits = self.fc2(features)
        return logits, features


@dataclass(frozen=True)
class ClassifierInfo:
    """Metadata and test accuracy of the trained MNIST classifier."""

    feature_dim: int
    epochs: int
    batch_size: int
    lr: float
    seed: int
    test_accuracy: float


@dataclass(frozen=True)
class ClassifierOutputs:
    """Classifier logits and penultimate features for a sample array."""

    logits: Float[np.ndarray, "n classes"]
    features: Float[np.ndarray, "n features"]


@dataclass(frozen=True)
class SampleMetrics:
    """Classifier-based metrics for one saved sample array."""

    feature_frechet: float
    class_coverage: float
    class_coverage_5pct: float
    mean_confidence: float
    class_entropy_normalized: float
    predicted_counts: tuple[int, ...]


@dataclass(frozen=True)
class RescoreRow:
    """One arm/seed/weighting classifier metric row."""

    arm: str
    seed: int
    weighting: str
    metrics: SampleMetrics


@dataclass(frozen=True)
class FloorRow:
    """Classifier metrics for one seed's real-vs-real floor draws."""

    seed: int
    feature_frechet: float
    mean_confidence: float
    class_coverage: float
    class_coverage_5pct: float
    class_entropy_normalized: float
    predicted_counts: tuple[int, ...]


def _load_mnist_split(*, train: bool) -> tuple[Tensor, Tensor]:
    """EN: load MNIST uint8 pixels as normalized (N,1,28,28) float32 tensors with labels.
    CN: 读取 MNIST uint8 像素，归一化为 (N,1,28,28) float32 张量并返回标签。"""
    from torchvision import datasets  # lazy: only the classifier needs torchvision

    source = datasets.MNIST(root=MNIST_ROOT, train=train, download=False)
    images = source.data.to(dtype=torch.float32)
    images = (images / 127.5 - 1.0).unsqueeze(1).contiguous()
    labels = torch.as_tensor(source.targets, dtype=torch.int64)
    return images, labels


def _evaluate_accuracy(
    model: SmallMNISTClassifier,
    images: Tensor,
    labels: Tensor,
    *,
    device: torch.device,
    batch_size: int = 512,
) -> float:
    """EN: top-1 accuracy on a held-out image tensor. CN: 在留出图像张量上的 top-1 准确率。"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, images.shape[0], batch_size):
            x = images[start : start + batch_size].to(device)
            y = labels[start : start + batch_size].to(device)
            logits, _ = model(x)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(y.shape[0])
    return float(correct / max(total, 1))


def _train_classifier(device: torch.device) -> tuple[SmallMNISTClassifier, ClassifierInfo]:
    """EN: train the small CNN classifier from scratch on the MNIST train split.
    CN: 在 MNIST 训练集上从头训练小型 CNN 分类器。"""
    torch.manual_seed(CLASSIFIER_SEED)
    np.random.seed(CLASSIFIER_SEED)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    train_images, train_labels = _load_mnist_split(train=True)
    test_images, test_labels = _load_mnist_split(train=False)
    train_images = train_images.to(device)
    train_labels = train_labels.to(device)
    model = SmallMNISTClassifier().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=CLASSIFIER_LR)
    generator = torch.Generator(device="cpu").manual_seed(CLASSIFIER_SEED)
    count = int(train_images.shape[0])
    model.train()
    for epoch in range(CLASSIFIER_EPOCHS):
        permutation = torch.randperm(count, generator=generator)
        total_loss = 0.0
        for start in range(0, count, CLASSIFIER_BATCH):
            index = permutation[start : start + CLASSIFIER_BATCH].to(device)
            logits, _ = model(train_images[index])
            loss = F.cross_entropy(logits, train_labels[index])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total_loss += float(loss.detach()) * int(index.shape[0])
        accuracy = _evaluate_accuracy(model, test_images, test_labels, device=device)
        print(
            f"classifier epoch {epoch + 1}/{CLASSIFIER_EPOCHS}: "
            f"train loss {total_loss / count:.5f}, test accuracy {accuracy:.5f}",
            flush=True,
        )
    test_accuracy = _evaluate_accuracy(model, test_images, test_labels, device=device)
    info = ClassifierInfo(
        feature_dim=FEATURE_DIM,
        epochs=CLASSIFIER_EPOCHS,
        batch_size=CLASSIFIER_BATCH,
        lr=CLASSIFIER_LR,
        seed=CLASSIFIER_SEED,
        test_accuracy=test_accuracy,
    )
    return model, info


def load_or_train_classifier(
    *,
    retrain: bool,
    device: torch.device,
    checkpoint_path: Path = CLASSIFIER_PATH,
) -> tuple[SmallMNISTClassifier, ClassifierInfo]:
    """EN: load the saved classifier or train it if missing/requested.
    CN: 加载已保存的分类器；缺失或要求重训时训练它。"""
    if checkpoint_path.is_file() and not retrain:
        payload = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if not isinstance(payload, dict):
            raise TypeError(f"{checkpoint_path} must contain a checkpoint object")
        state_dict = payload.get("state_dict")
        raw_info = payload.get("info")
        if not isinstance(state_dict, dict) or not isinstance(raw_info, dict):
            raise TypeError(f"{checkpoint_path} is missing state_dict/info")
        info = ClassifierInfo(
            feature_dim=int(raw_info["feature_dim"]),
            epochs=int(raw_info["epochs"]),
            batch_size=int(raw_info["batch_size"]),
            lr=float(raw_info["lr"]),
            seed=int(raw_info["seed"]),
            test_accuracy=float(raw_info["test_accuracy"]),
        )
        model = SmallMNISTClassifier(feature_dim=info.feature_dim).to(device)
        model.load_state_dict(state_dict)
        model.eval()
        test_images, test_labels = _load_mnist_split(train=False)
        evaluated = _evaluate_accuracy(model, test_images, test_labels, device=device)
        info = ClassifierInfo(
            feature_dim=info.feature_dim,
            epochs=info.epochs,
            batch_size=info.batch_size,
            lr=info.lr,
            seed=info.seed,
            test_accuracy=evaluated,
        )
        print(
            f"loaded classifier {checkpoint_path} (test accuracy {evaluated:.5f})",
            flush=True,
        )
        return model, info
    model, info = _train_classifier(device)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "info": asdict(info)},
        checkpoint_path,
    )
    print(f"saved classifier {checkpoint_path}", flush=True)
    return model, info


@torch.no_grad()
def extract_outputs(
    model: SmallMNISTClassifier,
    images: Float[np.ndarray, "n d"],
    *,
    device: torch.device,
    batch_size: int = 512,
) -> ClassifierOutputs:
    """EN: run the classifier on flat [-1,1] pixel arrays and return logits/features.
    CN: 对展平的 [-1,1] 像素数组运行分类器，返回 logits 与特征。"""
    array = np.asarray(images, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 784:
        raise ValueError(f"images must have shape (n, 784), got {array.shape}")
    logits_chunks: list[np.ndarray] = []
    feature_chunks: list[np.ndarray] = []
    model.eval()
    for start in range(0, array.shape[0], batch_size):
        batch = torch.as_tensor(
            array[start : start + batch_size].reshape(-1, 1, 28, 28),
            dtype=torch.float32,
            device=device,
        )
        logits, features = model(batch)
        logits_chunks.append(logits.detach().cpu().numpy().astype(np.float64))
        feature_chunks.append(features.detach().cpu().numpy().astype(np.float64))
    return ClassifierOutputs(
        logits=np.concatenate(logits_chunks, axis=0),
        features=np.concatenate(feature_chunks, axis=0),
    )


def _feature_stats(
    features: Float[np.ndarray, "n features"],
) -> FeatureStatistics:
    """EN: Gaussian mean/covariance in classifier feature space. CN: 分类器特征空间的高斯均值/协方差。"""
    mean = features.mean(axis=0)
    covariance = np.atleast_2d(np.cov(features, rowvar=False))
    return FeatureStatistics(mean=mean, covariance=covariance, count=features.shape[0])


def feature_frechet(
    first: Float[np.ndarray, "n features"],
    second: Float[np.ndarray, "m features"],
) -> float:
    """EN: Fréchet distance between classifier feature Gaussians. CN: 分类器特征高斯之间的 Fréchet 距离。"""
    if first.ndim != 2 or second.ndim != 2 or first.shape[1] != second.shape[1]:
        raise ValueError(
            f"feature arrays must be 2-D with matching width, got {first.shape} and {second.shape}"
        )
    with warnings.catch_warnings():
        # EN: a finite ridge-free principal square root still exists for near-singular feature covariances.
        # CN: 近奇异的特征协方差仍存在有限的、无岭项的主平方根；这里只抑制 SciPy 数值告警。
        warnings.simplefilter("ignore", category=LinAlgWarning)
        return float(frechet_distance(_feature_stats(first), _feature_stats(second)))


def _softmax(logits: Float[np.ndarray, "n classes"]) -> Float[np.ndarray, "n classes"]:
    """EN: numerically stable softmax over class logits. CN: 类别 logits 上的数值稳定 softmax。"""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


def sample_metrics(
    generated: ClassifierOutputs,
    target: ClassifierOutputs,
) -> SampleMetrics:
    """EN: feature Fréchet, class coverage, confidence and predicted class distribution.
    CN: 特征 Fréchet、类别覆盖率、置信度与预测类别分布。"""
    probs = _softmax(generated.logits)
    predictions = np.argmax(generated.logits, axis=1)
    counts = np.bincount(predictions, minlength=NUM_CLASSES).astype(np.int64)
    total = int(counts.sum())
    shares = counts.astype(np.float64) / float(max(total, 1))
    nonzero = shares[shares > 0.0]
    entropy = float(-np.sum(nonzero * np.log(nonzero)) / math.log(NUM_CLASSES))
    return SampleMetrics(
        feature_frechet=feature_frechet(generated.features, target.features),
        class_coverage=float(np.count_nonzero(counts)) / float(NUM_CLASSES),
        class_coverage_5pct=float(np.count_nonzero(shares >= 0.05)) / float(NUM_CLASSES),
        mean_confidence=float(probs.max(axis=1).mean()),
        class_entropy_normalized=entropy,
        predicted_counts=tuple(int(value) for value in counts.tolist()),
    )


def _lr_for_record(records_payload: object) -> dict[tuple[str, int], float]:
    """EN: read the learning rate used for each saved arm/seed sample file.
    CN: 读取每个已保存的 臂/seed 样本文件所用的学习率。"""
    if not isinstance(records_payload, dict):
        raise TypeError("records.json must contain an object")
    rows = records_payload.get("records")
    if not isinstance(rows, list):
        raise TypeError("records.json has no records list")
    result: dict[tuple[str, int], float] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("records.json has a non-object record")
        arm = row.get("arm")
        draw = row.get("draw")
        config = row.get("config")
        if not isinstance(arm, str) or not isinstance(draw, int) or not isinstance(config, dict):
            raise TypeError("records.json has a malformed record")
        raw_lr = config.get("lr")
        if isinstance(raw_lr, bool) or not isinstance(raw_lr, (int, float)):
            raise TypeError(f"record {arm!r} seed {draw} lacks a numeric lr")
        result[(arm, draw)] = float(raw_lr)
    return result


def _sample_path(out_dir: Path, arm: str, seed: int, lr: float) -> Path:
    """EN: saved sample array path for one arm/seed. CN: 一个臂/seed 的保存样本路径。"""
    tag = arm.replace("+", "_")
    return out_dir / f"samples_{tag}__seed{seed}__lr{lr:g}.npz"


def _floor_images(dataset: Dataset, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """EN: reproduce the original grid's two disjoint train floor draws for one seed.
    CN: 复现原始网格某个 seed 的两个不相交训练底线抽样。"""
    first = np.asarray(
        dataset.sample(
            EVAL_SAMPLES, split="train", rng=np.random.default_rng(seed + 2000)
        ),
        dtype=np.float32,
    )
    second = np.asarray(
        dataset.sample(
            EVAL_SAMPLES, split="train", rng=np.random.default_rng(seed + 3000)
        ),
        dtype=np.float32,
    )
    return first, second


def _save_json_and_csv(
    out_dir: Path,
    *,
    info: ClassifierInfo,
    rows: list[RescoreRow],
    floors: list[FloorRow],
    targets: list[dict[str, object]],
) -> tuple[Path, Path]:
    """EN: write classifier metadata, rows and floors. CN: 写出分类器元数据、结果行与底线。"""
    json_path = out_dir / "classifier_rescore.json"
    payload = {
        "provenance": {
            "question": "re-score existing MNIST grid samples with a trained MNIST classifier",
            "method": (
                "small CNN classifier trained on MNIST train; 64-d penultimate ReLU features; "
                "no generative retraining"
            ),
            "evaluation": (
                "classifier-feature Frechet distance, top-1 class coverage, mean softmax "
                "confidence, predicted class counts and normalized entropy"
            ),
            "caveat": (
                "classifier is trained on MNIST train and evaluated on MNIST test; "
                "generated samples are unlabelled so confidence uses the predicted class; "
                "classifier confidence is not calibrated"
            ),
        },
        "classifier": asdict(info),
        "floors": [asdict(floor) for floor in floors],
        "targets": targets,
        "records": [
            {
                "arm": row.arm,
                "draw": row.seed,
                "weighting": row.weighting,
                "metrics": asdict(row.metrics),
            }
            for row in rows
        ],
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_path = out_dir / "classifier_rescore.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "arm",
                "seed",
                "weighting",
                "feature_frechet",
                "class_coverage",
                "class_coverage_5pct",
                "mean_confidence",
                "class_entropy_normalized",
                "predicted_counts",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.arm,
                    row.seed,
                    row.weighting,
                    row.metrics.feature_frechet,
                    row.metrics.class_coverage,
                    row.metrics.class_coverage_5pct,
                    row.metrics.mean_confidence,
                    row.metrics.class_entropy_normalized,
                    " ".join(str(value) for value in row.metrics.predicted_counts),
                ]
            )
        for floor in floors:
            writer.writerow(
                [
                    "floor",
                    floor.seed,
                    "target",
                    floor.feature_frechet,
                    floor.class_coverage,
                    floor.class_coverage_5pct,
                    floor.mean_confidence,
                    floor.class_entropy_normalized,
                    " ".join(str(value) for value in floor.predicted_counts),
                ]
            )
    return json_path, csv_path


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--retrain-classifier", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.json"
    if not records_path.is_file():
        raise SystemExit(f"missing {records_path}; run the MNIST grid first")
    records_payload = json.loads(records_path.read_text(encoding="utf-8"))
    lr_by_arm_seed = _lr_for_record(records_payload)
    checkpoint_path = out_dir / "mnist_classifier.pt"
    model, info = load_or_train_classifier(
        retrain=args.retrain_classifier,
        device=device,
        checkpoint_path=checkpoint_path,
    )
    print(
        f"classifier: feature_dim={info.feature_dim}, epochs={info.epochs}, "
        f"batch={info.batch_size}, lr={info.lr:g}, seed={info.seed}, "
        f"test accuracy={info.test_accuracy:.5f}",
        flush=True,
    )
    dataset = build_dataset(
        DatasetSpec(
            kind="mnist",
            dim=784,
            n_train=60_000,
            n_eval=10_000,
            seed=0,
            root=MNIST_ROOT,
        )
    )
    rows: list[RescoreRow] = []
    floors: list[FloorRow] = []
    targets: list[dict[str, object]] = []
    target_outputs_by_seed: dict[int, ClassifierOutputs] = {}
    for seed in SEEDS:
        first, second = _floor_images(dataset, seed)
        floor_first = extract_outputs(model, first, device=device)
        floor_second = extract_outputs(model, second, device=device)
        floor_metrics = sample_metrics(floor_second, floor_first)
        floors.append(
            FloorRow(
                seed=seed,
                feature_frechet=floor_metrics.feature_frechet,
                mean_confidence=floor_metrics.mean_confidence,
                class_coverage=floor_metrics.class_coverage,
                class_coverage_5pct=floor_metrics.class_coverage_5pct,
                class_entropy_normalized=floor_metrics.class_entropy_normalized,
                predicted_counts=floor_metrics.predicted_counts,
            )
        )
        print(
            f"seed {seed} floor: feature FID {floor_metrics.feature_frechet:.5f}, "
            f"coverage {floor_metrics.class_coverage:.2f}, "
            f"confidence {floor_metrics.mean_confidence:.4f}",
            flush=True,
        )
    for arm in ARMS:
        for seed in SEEDS:
            key = (arm, seed)
            if key not in lr_by_arm_seed:
                continue
            lr = lr_by_arm_seed[key]
            path = _sample_path(out_dir, arm, seed, lr)
            if not path.is_file():
                raise SystemExit(f"missing {path}; run the MNIST grid first")
            payload = np.load(path)
            target_pixels = np.asarray(payload["target"], dtype=np.float32)
            if seed not in target_outputs_by_seed:
                target_outputs = extract_outputs(model, target_pixels, device=device)
                target_outputs_by_seed[seed] = target_outputs
                probs = _softmax(target_outputs.logits)
                target_pred = np.argmax(target_outputs.logits, axis=1)
                target_counts = np.bincount(
                    target_pred, minlength=NUM_CLASSES
                ).astype(np.int64)
                targets.append(
                    {
                        "seed": seed,
                        "mean_confidence": float(probs.max(axis=1).mean()),
                        "class_coverage": float(
                            np.count_nonzero(target_counts)
                        )
                        / float(NUM_CLASSES),
                        "predicted_counts": [
                            int(value) for value in target_counts.tolist()
                        ],
                    }
                )
            target_outputs = target_outputs_by_seed[seed]
            for weighting in WEIGHTINGS:
                pixels = np.asarray(payload[weighting], dtype=np.float32)
                outputs = extract_outputs(model, pixels, device=device)
                metrics = sample_metrics(outputs, target_outputs)
                rows.append(
                    RescoreRow(
                        arm=arm, seed=seed, weighting=weighting, metrics=metrics
                    )
                )
                print(
                    f"{arm:30s} seed {seed} {weighting}: feature FID "
                    f"{metrics.feature_frechet:.5f}, coverage "
                    f"{metrics.class_coverage:.2f} (5%={metrics.class_coverage_5pct:.2f}), "
                    f"confidence {metrics.mean_confidence:.4f}, "
                    f"entropy {metrics.class_entropy_normalized:.3f}",
                    flush=True,
                )
    json_path, csv_path = _save_json_and_csv(
        out_dir, info=info, rows=rows, floors=floors, targets=targets
    )
    print(f"saved {json_path}", flush=True)
    print(f"saved {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
