"""
Measure chance matches in long-vs-long RNA structural window searches.

Compare 100 pairs of independently generated nested structures containing
100–130 arcs at each window size (12, 16, 20, 24, 32, 40). For each pair,
record the maximum normalized local score across all pairs of windows.
Query windows with fewer than three distinct values are excluded.
"""

import random
import os
import time

import pandas as pd
import numpy as np
import numpy.typing as npt

from pathlib import Path

from src.paths import RESULTS_DIR
from src.analysis.windowed_metrics import merge_hits
from src.main.algorithms.windowed_algorithms import MoleculeIndex, window_scores, score_table, nested_sequence


results_path: Path = RESULTS_DIR / "windowed" / "scan_window"
os.makedirs(results_path, exist_ok=True)


# Configuration
WINDOW_SIZES: tuple[int, ...] = (12, 16, 20, 24, 32, 40)
TOLERANCES: tuple[int, ...] = (0, 2)
TRIALS: int = 100
ARC_RANGE: tuple[int, int] = (100, 130)
MIN_DISTINCT: int = 3
BASE_SEED: int = 100000
EPSILON: float = 1e-9



def null_max(
    A: list[int],
    B: list[int],
    w: int,
    tau: int,
    min_distinct: int = MIN_DISTINCT
) -> dict:
    """
    Return the maximum score, candidate hit counts and merged-region counts.

    The complexity filter applies only to windows of A. Every window of B is scored
    against each eligible window of A. Maximum score is zero if none is eligible.
    """

    # Precompute the independently rebased windows of both structures
    VA: npt.NDArray[np.int32] = MoleculeIndex(A).windows(w)
    VB: npt.NDArray[np.int32] = MoleculeIndex(B).windows(w)

    # Construct the substitution lookup table for the observed value range
    max_value: int = int(max(VA.max(), VB.max())) + 1
    scores: npt.NDArray[np.float64] = score_table(max_value, tau)
    best: float = 0.0
    hits = []
    eligible = 0
    threshold = 1.0 if tau == 0 else .9

    for i in range(VA.shape[0]):

        # Discard low-complexity query windows before scoring
        if len(set(VA[i].tolist())) < min_distinct:
            continue

        # Score every target window at once and normalize by window length
        eligible += 1
        similarities = window_scores(VB, VA[i], scores) / w
        best = max(best, float(similarities.max()))
        hits.extend((i,int(j)) for j in np.flatnonzero(similarities >= threshold-EPSILON))

    return dict(max_similarity=best, n_hits=len(hits), n_regions=len(merge_hits(hits,w)),
                n_window_pairs=int(VA.shape[0]*VB.shape[0]), n_scored_pairs=int(eligible*VB.shape[0]),
                background_report=int(bool(hits)), threshold=threshold)



def run_window_size_scan() -> list[dict[str, int | float]]:
    """
    Run all window-size and tolerance combinations and return their summaries.
    """

    rows: list[dict[str, int | float]] = []
    started: float = time.time()
    details = []

    for w in WINDOW_SIZES:
        maxima: dict[int, list[float]] = {}

        for tau in TOLERANCES:
            values: list[float] = []

            for trial in range(TRIALS):
                rng: random.Random = random.Random(BASE_SEED + trial)
                A: list[int] = nested_sequence(rng.randint(*ARC_RANGE), rng)
                B: list[int] = nested_sequence(rng.randint(*ARC_RANGE), rng)
                metrics = null_max(A,B,w,tau)
                values.append(metrics["max_similarity"])
                details.append(dict(w=w,tau=tau,trial=trial,nA=len(A),nB=len(B),**metrics))

            maxima[tau] = values

        row: dict[str, int | float] = {
            "w": w,
            "null_pairs": TRIALS,
            "exact_hit_rate_tau0": float(np.mean([m >= 1.0 - EPSILON for m in maxima[0]])),
            "hit09_rate_tau2": float(np.mean([m >= 0.9 - EPSILON for m in maxima[2]])),
            "median_max_tau0": float(np.median(maxima[0])),
            "median_max_tau2": float(np.median(maxima[2]))
        }

        for tau in TOLERANCES:
            group = [d for d in details if d["w"]==w and d["tau"]==tau]

            for col in ("n_hits","n_regions","n_window_pairs","n_scored_pairs","background_report"):
                row[f"mean_{col}_tau{tau}"] = float(np.mean([d[col] for d in group]))

        row["background_reporting_rate_tau0"] = row["exact_hit_rate_tau0"]
        row["background_reporting_rate_tau2"] = row["hit09_rate_tau2"]
        rows.append(row)

    # Save
    pd.DataFrame(rows).to_csv(results_path / "scan_windows.csv", index=False)
    pd.DataFrame(details).to_csv(results_path / "scan_windows_pairs.csv",index=False)

    print("Saved", len(rows), "rows in", round(time.time() - started), "s")
    return rows



if __name__ == "__main__":
    run_window_size_scan()