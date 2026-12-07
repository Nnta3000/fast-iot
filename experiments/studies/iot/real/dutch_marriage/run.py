"""
EN: **Sanity check: relaxed inverse OT on the Dutch marriage matching matrix.**

    The data are the Dutch Household Survey (DHS) marriage sample used by the RIOT paper
    (Li, Ye, Zhou & Zha, *Learning to Match via Inverse Optimal Transport*): 50 male types, 50
    female types, 11 normalised demographic/personality traits, and a 50 x 50 empirical matching
    matrix. The RIOT cost is bilinear, `C(A) = -U0^T A V0`, with `A` an 11 x 11 interaction matrix.

    This is a **noisy, empirical plan**, not an exactly optimal one. The exact max-margin loop would
    therefore normally be infeasible; this driver uses the **relaxed (minimum-regret)** loop with a
    box-constrained `A` and reports the regret and a 5-fold held-out prediction error, following the
    RIOT evaluation. It is a sanity check, not a claim that the exact formulation applies.

    CN: **荷兰婚姻匹配矩阵上的松弛逆 OT  sanity check。** 数据来自 RIOT 使用的 DHS 婚姻样本：
        50 类男性、50 类女性、11 个归一化特征、50x50 经验匹配矩阵。代价为双线性 `-U0^T A V0`。
        这是带噪声的经验计划，不是精确最优计划；因此使用 **regret 最小化** 的松弛循环，而不是精确
        max-margin 循环。报告 regret 和 5 折留出预测误差，属于 sanity check，不是精确方法的适用性声明。

    Data source: https://github.com/ruilin-li/Learning-to-Match-via-Inverse-Optimal-Transport
    (`DHS data/normalized/normalized.csv`). The file is not committed here.

    Example:
        python -m experiments.studies.iot.real.dutch_marriage.run \
            --data /tmp/opencode/dhs/normalized.csv --tag sanity
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import ot
from jaxtyping import Float, Int
from scipy import sparse
from scipy.cluster.vq import kmeans2

_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.harness.records import RunLog, RunRecord, write_records  # noqa: E402
from iot.core.features import DenseFeatureTensor  # noqa: E402
from iot.core.parameters import (  # noqa: E402
    PruningParameters,
    RelaxedObjective,
    ScanParameters,
    SolverParameters,
)
from iot.core.problem import InverseOTProblem  # noqa: E402
from iot.core.theta import SimplexTheta  # noqa: E402
from iot.relaxed.loop_regret import full_regret, solve_inverse_ot_regret  # noqa: E402
from iot.relaxed.master_regret import RegretMasterSolver  # noqa: E402

FEATURES: tuple[str, ...] = (
    "education",
    "height",
    "weight",
    "health",
    "irresponsible",
    "accurate",
    "ever-ready",
    "disciplined",
    "ordered",
    "clumsy",
    "detail-oriented",
)
N_TYPES = 50
N_TRAITS = len(FEATURES)


@dataclass(frozen=True)
class FoldResult:
    """EN: one fold's fit/prediction numbers. CN: 单折的拟合/预测结果。"""

    fold: int
    regret: float
    lower: float
    upper: float
    gap: float
    iterations: int
    finite_edges: int
    converged: bool
    rmse_fit: float
    mae_fit: float
    rmse_w2: float
    mae_w2: float
    rmse_independent: float
    mae_independent: float
    a_max: float
    a_nnz: int


def _read_pairs(path: Path) -> tuple[Float[np.ndarray, "pairs traits"], Float[np.ndarray, "pairs traits"]]:
    """EN: DHS rows -> paired male/female feature matrices. CN: DHS 行 -> 配对的男女特征矩阵。"""
    by_household: dict[int, dict[str, dict[str, str]]] = defaultdict(dict)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            by_household[int(row["household_index"])][row["gender"]] = row
    pairs = [(members["M"], members["F"]) for members in by_household.values()
             if "M" in members and "F" in members]
    if not pairs:
        raise RuntimeError(f"no male/female pairs found in {path}")
    male = np.asarray([[float(row[name]) for name in FEATURES] for row, _ in pairs], dtype=np.float64)
    female = np.asarray([[float(row[name]) for name in FEATURES] for _, row in pairs], dtype=np.float64)
    return male, female


def _cluster(
    male: Float[np.ndarray, "pairs traits"],
    female: Float[np.ndarray, "pairs traits"],
    *,
    n_types: int,
    seed: int,
) -> tuple[Float[np.ndarray, "traits types"], Float[np.ndarray, "traits types"],
           Int[np.ndarray, "pairs"], Int[np.ndarray, "pairs"]]:
    """EN: k-means++ on each sex; return centres and type labels. CN: 男女分别 k-means++。"""
    centres_m, labels_m = kmeans2(male, n_types, minit="++", seed=seed, iter=50)
    centres_f, labels_f = kmeans2(female, n_types, minit="++", seed=seed, iter=50)
    return (np.ascontiguousarray(centres_m.T), np.ascontiguousarray(centres_f.T),
            np.asarray(labels_m, dtype=np.int64), np.asarray(labels_f, dtype=np.int64))


def _counts(
    labels_m: Int[np.ndarray, "pairs"],
    labels_f: Int[np.ndarray, "pairs"],
    index: Int[np.ndarray, "pairs"],
    *,
    n_types: int,
) -> Float[np.ndarray, "types types"]:
    """EN: empirical matching matrix for a subset of couples, normalised to one. CN: 子集的归一化匹配矩阵。"""
    counts = np.zeros((n_types, n_types), dtype=np.float64)
    for i, j in zip(labels_m[index], labels_f[index], strict=True):
        counts[int(i), int(j)] += 1.0
    total = float(counts.sum())
    if total <= 0.0:
        raise RuntimeError("empty fold")
    return counts / total


def _features(
    U0: Float[np.ndarray, "traits types"],
    V0: Float[np.ndarray, "traits types"],
) -> DenseFeatureTensor:
    """EN: `Phi_ij,kl = -U0[k,i] V0[l,j]`, shape (50, 50, 121). CN: 双线性特征张量。"""
    n_types = int(U0.shape[1])
    tensor = np.empty((n_types, n_types, N_TRAITS * N_TRAITS), dtype=np.float64)
    for k in range(N_TRAITS):
        for l in range(N_TRAITS):
            tensor[:, :, k * N_TRAITS + l] = -np.outer(U0[k], V0[l])
    return DenseFeatureTensor(tensor)


def _solve(
    problem: InverseOTProblem,
    *,
    max_iterations: int,
    log: RunLog,
    label: str,
) -> tuple[np.ndarray, float, float, float, int, int, bool, float]:
    """EN: one relaxed fit. CN: 一次松弛拟合。"""
    started = time.perf_counter()
    result = solve_inverse_ot_regret(
        problem,
        master=RegretMasterSolver(backend="highs", tie_break=False),
        params=SolverParameters(
            tol=None,
            gamma=1,
            max_iterations=int(max_iterations),
            pruning=PruningParameters(enabled=False),
            scan=ScanParameters(backend="numpy"),
        ),
        objective=RelaxedObjective(eps_r_rel=1e-6, check_pot=False, selection="none"),
    )
    seconds = time.perf_counter() - started
    log.line(
        f"[{label}] rounds={result.n_iterations} F={result.finite_edges} "
        f"R={result.regret:.6e} L={result.lower:.6e} U={result.upper:.6e} "
        f"gap={result.gap:.2e} converged={result.converged} {seconds:.2f}s"
    )
    return (np.asarray(result.theta, dtype=np.float64), float(result.regret), float(result.lower),
            float(result.upper), int(result.n_iterations), int(result.finite_edges),
            bool(result.converged), seconds)


def _forward(cost: Float[np.ndarray, "types types"], source: Float[np.ndarray, "types"],
             target: Float[np.ndarray, "types"]) -> Float[np.ndarray, "types types"]:
    """EN: exact forward OT for the given cost/marginals. CN: 给定代价/边际的精确前向 OT。"""
    return np.asarray(
        ot.emd(source / source.sum(), target / target.sum(), np.asarray(cost, dtype=np.float64),
               numItermax=10_000_000),
        dtype=np.float64,
    )


def _errors(pred: Float[np.ndarray, "types types"],
            truth: Float[np.ndarray, "types types"]) -> tuple[float, float]:
    """EN: RMSE/MAE against a normalised plan. CN: 相对归一化计划的 RMSE/MAE。"""
    residual = np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    return float(np.sqrt(np.mean(residual * residual))), float(np.mean(np.abs(residual)))


def _active(plan: Float[np.ndarray, "types types"]) -> tuple[Int[np.ndarray, "types"], Int[np.ndarray, "types"]]:
    """EN: rows/columns with nonzero test mass. CN: 测试质量非零的行/列。"""
    rows = np.flatnonzero(plan.sum(axis=1) > 0.0)
    cols = np.flatnonzero(plan.sum(axis=0) > 0.0)
    return rows, cols


def _fold_metrics(
    theta: Float[np.ndarray, "features"],
    U0: Float[np.ndarray, "traits types"],
    V0: Float[np.ndarray, "traits types"],
    test_plan: Float[np.ndarray, "types types"],
) -> tuple[float, float, float, float, float, float, float, int]:
    """EN: held-out prediction from the fitted nonnegative A. CN: 用拟合的非负 A 做留出预测。"""
    rows, cols = _active(test_plan)
    truth = test_plan[np.ix_(rows, cols)]
    truth = truth / truth.sum()
    source = truth.sum(axis=1)
    target = truth.sum(axis=0)
    matrix = theta.reshape(N_TRAITS, N_TRAITS)
    fit_cost = -(U0[:, rows].T @ matrix @ V0[:, cols])
    w2_cost = np.sum((U0[:, rows].T[:, None, :] - V0[:, cols].T[None, :, :]) ** 2, axis=-1)
    fit_plan = _forward(fit_cost, source, target)
    w2_plan = _forward(w2_cost, source, target)
    independent = np.outer(source, target)
    independent = independent / independent.sum()
    rmse_fit, mae_fit = _errors(fit_plan, truth)
    rmse_w2, mae_w2 = _errors(w2_plan, truth)
    rmse_ind, mae_ind = _errors(independent, truth)
    return (rmse_fit, mae_fit, rmse_w2, mae_w2, rmse_ind, mae_ind,
            float(np.max(theta)), int(np.count_nonzero(theta > 1e-12)))


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="relaxed inverse OT sanity check on Dutch marriage")
    parser.add_argument("--data", type=Path, default=Path("data/dutch_marriage/normalized.csv"))
    parser.add_argument("--tag", default="sanity")
    parser.add_argument("--clusters", type=int, default=N_TYPES)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    out_dir = Path("experiments/out/dutch_marriage") / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir / "run.log")
    try:
        male, female = _read_pairs(args.data)
        U0, V0, labels_m, labels_f = _cluster(male, female, n_types=args.clusters, seed=args.seed)
        log.line(f"data: {len(male)} couples, {args.clusters} types per sex, {N_TRAITS} traits")
        tensor = _features(U0, V0)
        theta_set = SimplexTheta(tensor.n_features)
        log.line(f"features: {tensor.n_features}, theta: simplex over nonnegative A (sum A = 1)")

        records: list[RunRecord] = []
        folds = np.array_split(np.arange(len(male)), int(args.folds))
        fold_rows: list[FoldResult] = []
        for fold, test_index in enumerate(folds):
            train_index = np.setdiff1d(np.arange(len(male)), test_index, assume_unique=True)
            train_plan = _counts(labels_m, labels_f, train_index, n_types=args.clusters)
            test_plan = _counts(labels_m, labels_f, test_index, n_types=args.clusters)
            problem = InverseOTProblem(features=tensor, theta_set=theta_set,
                                       plan=sparse.csr_matrix(train_plan))
            theta, regret, lower_r, upper_r, iterations, finite, converged, seconds = _solve(
                problem, max_iterations=args.max_iterations, log=log, label=f"fold {fold}")
            metrics = _fold_metrics(theta, U0, V0, test_plan)
            rmse_fit, mae_fit, rmse_w2, mae_w2, rmse_ind, mae_ind, a_max, a_nnz = metrics
            fold_rows.append(FoldResult(fold, regret, lower_r, upper_r, upper_r - lower_r,
                                        iterations, finite, converged, rmse_fit, mae_fit,
                                        rmse_w2, mae_w2, rmse_ind, mae_ind, a_max, a_nnz))
            records.append(RunRecord(
                study="dutch_marriage", geometry="dhs", arm="relaxed_iot", k=tensor.n_features,
                m=args.clusters, draw=fold,
                metrics={"regret": regret, "lower": lower_r, "upper": upper_r,
                         "gap": upper_r - lower_r, "iterations": float(iterations),
                         "finite_edges": float(finite), "rmse_fit": rmse_fit, "mae_fit": mae_fit,
                         "rmse_w2": rmse_w2, "mae_w2": mae_w2, "rmse_independent": rmse_ind,
                         "mae_independent": mae_ind, "a_max": a_max, "a_nnz": float(a_nnz),
                         "seconds": seconds},
                config={"data": str(args.data), "clusters": args.clusters, "folds": args.folds,
                        "clustering": "scipy kmeans2 minit=++ seed=%d" % args.seed,
                        "parameterisation": "A >= 0, sum(A) = 1",
                        "solver": "relaxed regret, HiGHS", "fold": fold},
                extra={},
            ))
            log.line(
                f"[fold {fold}] RMSE fit={rmse_fit:.6f} W2={rmse_w2:.6f} ind={rmse_ind:.6f} | "
                f"MAE fit={mae_fit:.6f} W2={mae_w2:.6f} ind={mae_ind:.6f} | "
                f"A_max={a_max:.4f} A_nnz={a_nnz}"
            )

        full_plan = _counts(labels_m, labels_f, np.arange(len(male)), n_types=args.clusters)
        full_problem = InverseOTProblem(features=tensor, theta_set=theta_set,
                                        plan=sparse.csr_matrix(full_plan))
        theta_full, regret_full, lower_f, upper_f, iterations_f, finite_f, converged_f, seconds_f = _solve(
            full_problem, max_iterations=args.max_iterations, log=log, label="full")
        full_regret_value = full_regret(full_problem, theta_full)
        rows, cols = _active(full_plan)
        truth = full_plan[np.ix_(rows, cols)]
        truth = truth / truth.sum()
        matrix = theta_full.reshape(N_TRAITS, N_TRAITS)
        fit_cost = -(U0[:, rows].T @ matrix @ V0[:, cols])
        pred_full = _forward(fit_cost, truth.sum(axis=1), truth.sum(axis=0))
        rmse_full, mae_full = _errors(pred_full, truth)
        a_max = float(np.max(theta_full))
        a_nnz = int(np.count_nonzero(theta_full > 1e-12))
        records.append(RunRecord(
            study="dutch_marriage", geometry="dhs", arm="relaxed_iot_full", k=tensor.n_features,
            m=args.clusters, draw=-1,
            metrics={"regret": regret_full, "full_regret": full_regret_value,
                     "lower": lower_f, "upper": upper_f, "gap": upper_f - lower_f,
                     "iterations": float(iterations_f), "finite_edges": float(finite_f),
                     "rmse_fit": rmse_full, "mae_fit": mae_full,
                     "a_max": a_max, "a_nnz": float(a_nnz),
                     "seconds": seconds_f},
            config={"data": str(args.data), "clusters": args.clusters,
                    "clustering": "scipy kmeans2 minit=++ seed=%d" % args.seed,
                    "parameterisation": "A >= 0, sum(A) = 1",
                    "solver": "relaxed regret, HiGHS", "fold": "full"},
            extra={},
        ))
        log.line(f"[full] regret={regret_full:.6e} full_regret={full_regret_value:.6e} "
                 f"RMSE={rmse_full:.6f} MAE={mae_full:.6f} iters={iterations_f} F={finite_f} "
                 f"converged={converged_f} A_max={a_max:.4f} A_nnz={a_nnz}")

        for field, name in (("rmse_fit", "fit"), ("rmse_w2", "w2"), ("rmse_independent", "independent"),
                            ("mae_fit", "fit"), ("mae_w2", "w2"), ("mae_independent", "independent")):
            values = np.asarray([getattr(row, field) for row in fold_rows], dtype=np.float64)
            log.line(f"5-fold {name}: mean={values.mean():.6f} sd={values.std(ddof=1):.6f}")
        write_records(out_dir / "records.json", records,
                      provenance={"question": "does relaxed inverse OT recover a useful cost on the DHS marriage matrix?",
                                  "data": "Dutch Household Survey marriage sample, RIOT preprocessing; 50 types per sex, 11 traits",
                                  "method": "relaxed (minimum-regret) inverse OT with a bilinear cost C=-U0^T A V0",
                                  "evaluation": "5-fold held-out matching prediction; RMSE/MAE; exact forward OT",
                                  "caveat": "noisy empirical plan; A is restricted nonnegative with sum(A)=1; not the exact max-margin formulation",
                                  "commit": "working tree"})
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
