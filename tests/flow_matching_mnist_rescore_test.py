"""Tests for the MNIST classifier re-scoring metrics.

EN: Check the classifier forward shapes, feature-Fréchet behaviour and the top-1 class
coverage/confidence aggregation on deterministic synthetic logits and features, without
needing the MNIST files or training a classifier.
CN: 用确定性合成 logits 与特征检查分类器前向形状、特征 Fréchet 行为以及 top-1 类别覆盖率/置信度
聚合；不需要 MNIST 文件或训练分类器。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.studies.one_step.mnist_grid.rescore_classifier import (
    ClassifierOutputs,
    SmallMNISTClassifier,
    feature_frechet,
    sample_metrics,
)


def test_small_classifier_returns_logits_and_64d_features() -> None:
    """EN: forward pass returns (N, 10) logits and (N, 64) features. CN: 前向返回 (N,10) logits 与 (N,64) 特征。"""
    model = SmallMNISTClassifier().eval()
    x = torch.zeros((4, 1, 28, 28), dtype=torch.float32)
    with torch.no_grad():
        logits, features = model(x)
    assert logits.shape == (4, 10)
    assert features.shape == (4, 64)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(features).all()


def test_feature_frechet_is_zero_for_identical_and_positive_for_shifted() -> None:
    """EN: feature Fréchet is zero for identical samples and positive for a shift. CN: 特征 Fréchet 对相同样本为零，对平移为正。"""
    rng = np.random.default_rng(0)
    features = rng.normal(size=(64, 16))
    assert feature_frechet(features, features.copy()) == pytest.approx(0.0, abs=1e-8)
    assert feature_frechet(features + 1.5, features) > 0.0


def test_sample_metrics_class_coverage_confidence_and_counts() -> None:
    """EN: coverage, confidence, entropy and counts follow the top-1 classifier predictions.
    CN: 覆盖率、置信度、熵与计数由 top-1 分类预测决定。"""
    # EN: four samples get top-1 class 0 and one sample gets top-1 class 1.
    # CN: 4 个样本的 top-1 类别为 0，1 个样本的 top-1 类别为 1。
    logits = np.array(
        [
            [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    features = np.arange(5 * 8, dtype=np.float64).reshape(5, 8)
    target = ClassifierOutputs(
        logits=np.zeros_like(logits),
        features=features.copy(),
    )
    generated = ClassifierOutputs(logits=logits, features=features)
    metrics = sample_metrics(generated, target)
    assert metrics.class_coverage == pytest.approx(0.2)
    assert metrics.class_coverage_5pct == pytest.approx(0.2)  # 4/5 and 1/5 both >= 5%
    assert metrics.predicted_counts == (4, 1, 0, 0, 0, 0, 0, 0, 0, 0)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    expected_confidence = float(probs.max(axis=1).mean())
    assert metrics.mean_confidence == pytest.approx(expected_confidence, rel=1e-4)
    assert 0.0 < metrics.class_entropy_normalized < 1.0
    assert metrics.feature_frechet == pytest.approx(0.0, abs=1e-8)
