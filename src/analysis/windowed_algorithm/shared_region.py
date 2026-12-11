"""
Detect shared RNA structural regions using all-pairs window comparisons.

Three configurations share the same motif planting, window scoring, hit
clustering, null calibration and ground-truth recovery procedures:

* ``short``: 12-arc windows; synthetic 12/16/24-arc H-type pseudoknots.
* ``wide``: 40-arc windows; synthetic 40/48/56-arc H-type pseudoknots.
* ``real``: 40-arc windows; motifs extracted from a real 16S structure.

For each configuration, first calibrate a hit threshold on independent random
structure pairs, targeting at most 5% with any hit. If calibration fails,
use the strictest valid cutoff and report the failure. Then evaluate exact planted
motifs, motifs with one arc removed and unrelated null pairs. A planted motif
is recovered when a detected region reaches IoU >= 0.5 in both molecules.
"""

import os
import random
import time

import numpy as np
import pandas as pd

from numpy.typing import NDArray
from pathlib import Path

from src.paths import RESULTS_DIR
from src.main.algorithms.windowed_algorithms import MoleculeIndex, score_table, window_scores, nested_sequence
from src.main.serna_porting.structural_rebase import rebase, simulate
from src.analysis.validation_lib import Arc, Interval, gen_arcs_index_space, make_motif, to_seq, load_sequences
from src.analysis.windowed_metrics import merge_hits, region_metrics, stage_support, prefixed, reference_matching, summarize_regions, plant_multi


results_path: Path = RESULTS_DIR / "windowed" / "shared_region"
os.makedirs(results_path / "calibration", exist_ok=True)
os.makedirs(results_path / "summaries", exist_ok=True)


# Configuration
MIN_DISTINCT_VALUES = 3
EPSILON: float = 1e-9
TARGET_FPR: float = 0.05
SYNTHETIC_MOTIF_SIZES: dict[str, tuple[int, ...]] = {
    "short": (12, 16, 24),
    "wide": (40, 48, 56),
    "real": (40, 48, 56)
}


CONFIGURATIONS: dict[str, dict[str, int | tuple[int, int] | str]] = {
    "short": {
        "name": "short",
        "window_size": 12,
        "trials": 100,
        "null_range": (100, 130),
        "planted_range": (40, 70),
        "output_prefix": "w12"
    },
    "wide": {
        "name": "wide",
        "window_size": 40,
        "trials": 40,
        "null_range": (165, 195),
        "planted_range": (20, 40),
        "output_prefix": "w40"
    },
    "real": {
        "name": "real",
        "window_size": 40,
        "trials": 40,
        "null_range": (165, 195),
        "planted_range": (20, 40),
        "output_prefix": "w40_real"
    }
}

STAGES: tuple[str   , ...] = ('synth', 'setA', 'setB', 'setB2', 'setC')



def real_motif(
    source: list[int], start: int, size: int
) -> tuple[tuple[list[Arc], int], int]:
    """
    Find a sufficiently diverse real motif, advancing its start if needed.

    Convert rebased structural-sequence values back into 0-based arc endpoints
    so that the motif can be planted using the synthetic construction.
    """

    while True:
        fragment: list[int] = rebase(source, start, start + size - 1)
        diversity = len(set(fragment))

        if diversity >= MIN_DISTINCT_VALUES:
            break

        start += 1

    arcs: list[Arc] = [(left - 1, right - 1) for left, right in simulate(fragment)]
    return (arcs, 2 * size), diversity



def load_motifs(config: dict[str, int | tuple[int, int] | str]) -> list[tuple[list[Arc], int]]:
    """Build synthetic motifs or extract the three prescribed real fragments."""

    if config["name"] != "real":
        return [
            make_motif("hpk", size)
            for size in SYNTHETIC_MOTIF_SIZES[config["name"]]
        ]

    structures: dict[str, list[int]] = load_sequences('16S_Bio')
    source: list[int] = structures["CRW_16S_B_Ac_3.ct"]

    selected: list[tuple[tuple[list[Arc], int], int]] = [
        real_motif(source, start, size)
        for start, size in ((60, 40), (200, 48), (340, 56))
    ]

    print(
        "real fragment motifs: arcs 40/48/56, distinct values",
        [diversity for _motif, diversity in selected],
    )

    return [motif for motif, _diversity in selected]



def similarity_matrix(
    sequence_a: list[int], sequence_b: list[int],
    eps: int, window_size: int, *, apply_complexity: bool = True,
) -> NDArray[np.float64]:
    """Compare all windows; skip queries with too few distinct values."""

    windows_a = MoleculeIndex(sequence_a).windows(window_size)
    windows_b = MoleculeIndex(sequence_b).windows(window_size)

    table = score_table(int(max(windows_a.max(), windows_b.max())) + 1, eps)

    scores: NDArray[np.float64] = np.full(
        (windows_a.shape[0], windows_b.shape[0]), -1.0
    )

    for index in range(windows_a.shape[0]):

        if not apply_complexity or len(set(windows_a[index].tolist())) >= MIN_DISTINCT_VALUES:
            scores[index] = window_scores(
                windows_b, windows_a[index], table
            ) / window_size

    return scores



def regions_from(matrix, threshold, window_size):
    hits = [tuple(map(int, x)) for x in np.argwhere(matrix >= threshold - EPSILON)]
    return [(*r[:4], float(max(matrix[h] for h in r[4]))) for r in merge_hits(hits, window_size)]


def evaluate(regions, truth_a, truth_b):
    matches = reference_matching(regions, truth_a, truth_b)
    return len(matches), len(regions)-len(matches), [(a,b) for _,_,a,b in matches]


def discover_with_stages(first, second, eps, w, threshold, truth_a, truth_b):
    """Same threshold and merge; complexity is the only filtering stage."""

    raw = similarity_matrix(first, second, eps, w, apply_complexity=False)
    valid = np.array([len(set(v.tolist())) >= MIN_DISTINCT_VALUES
                      for v in MoleculeIndex(first).windows(w)])

    matrix = raw.copy(); matrix[~valid, :] = -1.0
    before = [tuple(map(int, h)) for h in np.argwhere(raw >= threshold-EPSILON)]
    after = [h for h in before if valid[h[0]]]
    regions = regions_from(matrix, threshold, w)

    return {**prefixed('pre_filter',stage_support(before,w,truth_a,truth_b)),
            **prefixed('post_filter',stage_support(after,w,truth_a,truth_b)),
            **region_metrics(regions,truth_a,truth_b,len(first),len(second)),
            'max_similarity': float(matrix.max()),
            'n_candidate_window_pairs': int(raw.size),
            'n_scored_window_pairs': int(valid.sum()*raw.shape[1])}


def calibrate_threshold(config: dict[str, int | tuple[int, int] | str], eps: int) -> tuple[float, list[float]]:
    """
    Select the lowest valid observed cutoff meeting the target FPR.

    If no cutoff works, use 1.0 explicitly; the caller reports the failure.
    Calibration and region extraction use the same numerical tolerance.
    """

    maxima: list[float] = []

    for trial in range(config["trials"]):
        rng = random.Random(100000 + trial)
        first = nested_sequence(rng.randint(*config["null_range"]), rng)
        second = nested_sequence(rng.randint(*config["null_range"]), rng)

        maxima.append(float(similarity_matrix(
            first, second, eps, config["window_size"]
        ).max()))

    allowed_hits: int = int(TARGET_FPR * len(maxima))
    candidates: list[float] = sorted({
        min(1.0, max(0.0, value)) for value in maxima
    } | {1.0})

    threshold: float = next(
        (
            value for value in candidates
            if sum(maximum >= value - EPSILON for maximum in maxima)
            <= allowed_hits
        ),
        1.0,
    )

    return threshold, maxima



wide_calibrations: dict[int, tuple[float, list[float]]] = {}

def run(config_name: str, eps: int) -> pd.DataFrame:
    """Calibrate and evaluate one configuration at one scoring tolerance."""

    config = CONFIGURATIONS[config_name]
    motifs: list[tuple[list[Arc], int]] = load_motifs(config)
    started = time.time()

    if config_name == "wide":
        wide_calibrations[eps] = calibrate_threshold(config, eps)

    threshold, null_maxima = calibrate_threshold(config, eps) if config_name != "wide" else wide_calibrations[eps]

    calibration_hits: int = sum(
        maximum >= threshold - EPSILON for maximum in null_maxima
    )
    calibration_fpr: float = calibration_hits / len(null_maxima)
    calibration_ok: bool = calibration_hits <= int(
        TARGET_FPR * len(null_maxima)
    )

    status: str = "calibrated" if calibration_ok else "FALLBACK (calibration failed)"

    print(
        f"{config_name}, eps={eps}: {status}, threshold={threshold:.9f}; "
        f"calibration background rate={calibration_fpr:.2%} "
        f"({calibration_hits}/{len(null_maxima)}); "
        f"target={TARGET_FPR:.2%} [{time.time() - started:.0f}s]",
        flush=True
    )

    if not calibration_ok:
        print("WARNING: Continuing with cutoff 1.0 without background-rate control.", flush=True)

    # Preserve the calibration sample separately from evaluation results
    prefix: str = str(config["output_prefix"])
    pd.DataFrame({
        "trial": range(len(null_maxima)),
        "seed": [100000 + i for i in range(len(null_maxima))],
        "max_similarity": null_maxima,
        "hit": [int(m >= threshold - EPSILON) for m in null_maxima]
    }).to_csv(results_path / "calibration" / f"{prefix}_eps{eps}_calibration.csv", index=False)

    rows: list[dict[str, str | int | float]] = []

    for label, drop in (("planted_exact", 0), ("planted_del1", 1), ("null", None)):

        for trial in range(config["trials"]):
            seed: int = 200000 + 1000 * (
                1 if label == "planted_del1" else 2 if label == "null" else 0
            ) + trial
            rng = random.Random(seed)

            if drop is None:
                first = nested_sequence(rng.randint(*config["null_range"]), rng)
                second = nested_sequence(rng.randint(*config["null_range"]), rng)
                truth_a: list[Interval] = []
                truth_b: list[Interval] = []

            else:
                first, truth_a = plant_multi(
                    rng.randint(*config["planted_range"]), rng, motifs, 0
                )
                second, truth_b = plant_multi(
                    rng.randint(*config["planted_range"]), rng, motifs, drop
                )

            metrics = discover_with_stages(first, second, eps, config["window_size"],
                                           threshold, truth_a, truth_b)

            rows.append({
                "eps": eps,
                "set": label,
                "trial": trial,
                "nA": len(first),
                "nB": len(second),
                "theta": threshold,
                "calibration_ok": int(calibration_ok),
                "calibration_fpr": calibration_fpr,
                "calibration_background_rate": calibration_fpr,
                "calibration_hits": calibration_hits,
                "calibration_pairs": len(null_maxima),
                "target_fpr": TARGET_FPR,
                **metrics
            })

        print(f"{label} done {time.time() - started:.0f}s", flush=True)

    # Save
    df = pd.DataFrame(rows)
    df.to_csv(results_path / f"{prefix}_eps{eps}.csv", index=False)

    summarize_regions(df, ["set"]).to_csv(results_path / "summaries" / f"{prefix}_eps{eps}_summary.csv", index=False)
    print("Saved", len(rows), "rows in", round(time.time() - started), "s")

    return df



def run_null_calibration(
    eps: int,
    calibration: tuple[float, list[float]] | None = None,
) -> tuple[float, list[float]]:
    """
    Save the shared 40-arc calibration for subsequent null-pair runs.
    """

    threshold, maxima = (
        calibration if calibration is not None
        else calibrate_threshold(CONFIGURATIONS["wide"], eps)
    )

    hits: int = sum(value >= threshold - EPSILON for value in maxima)
    fpr: float = hits / len(maxima)
    ok: bool = hits <= int(TARGET_FPR * len(maxima))

    pd.DataFrame({"eps": eps, "theta": threshold, "maxima": maxima,
                   "calibration_ok": int(ok), "calibration_fpr": fpr,
                   "calibration_hits": hits, "calibration_pairs": len(maxima)
                  }).to_csv(results_path / "calibration" / f"null_calibration_eps{eps}.csv", index=False)

    print(f"Real-null calibration eps={eps}: threshold={threshold:.9f}, FPR={fpr:.2%}")
    return threshold, maxima



def make_pair(stage: str, i: int, s16: dict[str, list[int]], s23: dict[str, list[int]]) \
        -> tuple[str, str, int | str, int | str, list[int], list[int]]:
    """Reproduce the original pair for a stage and trial index."""

    if stage not in STAGES:
        raise ValueError(f'Unknown stage: {stage}')

    rng: random.Random = random.Random(f'exp20_{stage}_{i}')

    def make_nested(n: int) -> list[int]:
        """Generate a nested structure with n arcs and convert to a sequence."""
        arcs, _ = gen_arcs_index_space(n, rng, 0.0)
        seq: list[int] = to_seq([(x + 1, y + 1) for x, y in arcs])[0]
        return seq

    if stage == 'synth':
        # Draw each length immediately before generating its structure
        A: list[int] = make_nested(rng.randint(165, 195))
        B: list[int] = make_nested(rng.randint(165, 195))
        return '', '', '', '', A, B

    n16: list[str] = sorted(s16)
    n23: list[str] = sorted(s23)
    nA: int = rng.randint(165, 195)
    nB: int = rng.randint(165, 195)

    a: str
    b: str
    sa: int
    sb: int

    if stage == 'setA':
        a, b = rng.choice(n16), rng.choice(n23)

        def piece(seq: list[int], n: int) -> tuple[list[int], int]:
            """Extract a uniformly selected contiguous fragment and its start index."""
            sc: int = rng.randint(0, len(seq) - n)
            return rebase(seq, sc, sc + n - 1), sc

        A, sa = piece(s16[a], nA)
        B, sb = piece(s23[b], nB)

    elif stage == 'setC':
        nb: list[str] = [m for m in n23 if '_B_' in m]

        while True:
            a, b = rng.sample(nb, 2)
            sa = rng.randint(0, len(s23[a]) - nA)
            sb = rng.randint(0, len(s23[b]) - nB)

            if sa + nA + 110 <= sb or sb + nB + 110 <= sa:
                break

        A = rebase(s23[a], sa, sa + nA - 1)
        B = rebase(s23[b], sb, sb + nB - 1)

    else:

        while True:
            a, b = rng.sample(n16, 2)
            sa = rng.randint(0, len(s16[a]) - nA)
            sb = rng.randint(0, len(s16[b]) - nB)

            if stage == 'setB2':

                if sa + nA + 16 <= sb or sb + nB + 16 <= sa:
                    break

            elif abs(sa - sb) >= 200:
                break

        A = rebase(s16[a], sa, sa + nA - 1)
        B = rebase(s16[b], sb, sb + nB - 1)

    return a, b, sa, sb, A, B




def run_real_null(
    eps: int,
    stage: str,
    start: int = 0,
    end: int = 200,
) -> pd.DataFrame:
    """Evaluate null pairs using the saved 40-arc threshold."""

    if stage not in STAGES or not 0 <= start < end:
        raise ValueError("Invalid stage or trial range")

    calibration: dict = pd.read_csv(
                                results_path / 'calibration' / f'null_calibration_eps{eps}.csv',
                                keep_default_na=False,
                                na_values=[""]
                                ).iloc[0].to_dict()

    threshold: float = calibration["theta"]
    s16: dict[str, list[int]] = load_sequences('16S_Bio')
    s23: dict[str, list[int]] = load_sequences('23S')

    rows: list[dict[str, str | int | float]] = []
    started: float = time.time()

    for i in range(start, end):
        a, b, sa, sb, first, second = make_pair(stage, i, s16, s23)
        metrics = discover_with_stages(first, second, eps, 40, threshold, [], [])
        maximum = metrics["max_similarity"]

        rows.append({
            "stage": stage, "eps": eps, "i": i, "molA": a, "molB": b,
            "startA": sa, "startB": sb, "nA": len(first), "nB": len(second),
            "theta": threshold, "max_sim": maximum, **metrics,
            "hit09": int(maximum >= 0.9 - EPSILON),
            "calibration_ok": calibration["calibration_ok"],
            "calibration_fpr": calibration["calibration_fpr"],
            "calibration_background_rate": calibration["calibration_fpr"],
            "calibration_hits": calibration["calibration_hits"],
            "calibration_pairs": calibration["calibration_pairs"]
        })

    # Save
    df = pd.DataFrame(rows)
    df.to_csv(results_path / f"{stage}_eps{eps}_{start}_{end}.csv", index=False)

    summarize_regions(df, ["stage"]).to_csv(results_path / "summaries" / f"{stage}_eps{eps}_{start}_{end}_summary.csv", index=False)
    print("Saved", len(rows), "rows in", round(time.time() - started), "s")

    return df



if __name__ == "__main__":
    for e in (0, 1):
        run("short", e)
        run("wide", e)
        run("real", e)

    for e in (0, 2):
            res = run_null_calibration(e, wide_calibrations.get(e))
            for s in STAGES:
                run_real_null(e, s)