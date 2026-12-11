"""
Evaluate rarity-based filtering for exact shared structural windows.

Build a background frequency corpus from synthetic nested structures and
real 23S RNA. Calibrate the maximum permitted occurrence count on independent
null pairs, then compare unfiltered, complexity-filtered and rarity-filtered
hits on random pairs and pairs containing shared real 16S fragments.
"""

import random
import time
import json
import os

import pandas as pd
import numpy as np

from collections import Counter
from typing import Callable
from pathlib import Path

from src.paths import RESULTS_DIR
from src.analysis.windowed_metrics import merge_hits, region_metrics, reference_matching, stage_support, prefixed, summarize_regions, recovered_background_count, plant_multi
from src.analysis.validation_lib import Arc, Interval, mean, load_sequences
from src.main.serna_porting.structural_rebase import rebase, simulate
from src.main.algorithms.windowed_algorithms import build_corpus, pair_hits, nested_sequence


results_path: Path = RESULTS_DIR / "windowed" / "rarity"
os.makedirs(results_path / "summaries", exist_ok=True)
os.makedirs(results_path / "calibration", exist_ok=True)


# Configuration
N_CAL: int = 200
N_TEST: int = 100
GRID: tuple[int, ...] = (0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500)
NO_HIT: int = 10**9



def regions(hs, w):
    return [r[:4] for r in merge_hits(hs,w)]


def evaluate(regs, tA, tB):
    matches = reference_matching(regs,tA,tB)
    return [m for m,_,_,_ in matches], len(regs)-len(matches)


def draw_motifs(rng: random.Random, s16: dict[str, list[int]], sizes: list[int]) -> list[tuple[list[Arc], int, int]]:
    """Draw real 16S fragments and record their endpoint spans and complexity."""

    out: list[tuple[list[Arc], int, int]] = []
    names16: list[str] = list(s16)

    for size in sizes:
        s: list[int] = s16[rng.choice(names16)]
        off: int = rng.randint(0, len(s) - size)
        frag: list[int] = rebase(s, off, off + size - 1)
        out.append(([(o - 1, c - 1) for o, c in simulate(frag)], 2 * size, len(set(frag))))

    return out


def calibrate(w: int, corpus: Counter[bytes], lo_null: tuple[int, int]) -> int:
    """Select the largest tested cutoff with at most 5% null-pair hits."""

    mins: list[int] = []

    for t in range(N_CAL):
        rng: random.Random = random.Random(400000 + t)
        hits: list[tuple[int, int, int, int]] = pair_hits(nested_sequence(rng.randint(*lo_null), rng), nested_sequence(rng.randint(*lo_null), rng), w, corpus)

        mins.append(min((x[2] for x in hits), default=NO_HIT))

    curve: dict[int, float] = {c: float(np.mean([m <= c for m in mins])) for c in GRID}
    cmax: int = max((c for c in GRID if curve[c] <= 0.05), default=-1)
    print('null pairs with a hit of background count <= c: ' + '  '.join(f'c={c}: {100*curve[c]:.0f}%' for c in GRID) + f'  | any hit: {100*np.mean([m < NO_HIT for m in mins]):.0f}%')

    pd.DataFrame([dict(
                                w=w,
                                cutoff=c,
                                n_calibration_pairs=len(mins),
                                background_reporting_rate=curve[c],
                                selected=int(c==cmax)) for c in GRID]
                                    ).to_csv(results_path / "calibration" / f"rarity_w{w}_calibration.csv",index=False)

    return cmax



def run(w: int) -> pd.DataFrame:
    """Build the corpus, calibrate rarity, evaluate all rules and save results."""

    s16: dict[str, list[int]] = load_sequences("16S_Bio")
    s23: dict[str, list[int]] = load_sequences("23S")

    sizes: list[int] = [w, w + 4, w + 12]
    lo_null: tuple[int, int] = (3 * w + 56, 3 * w + 86)
    bg_rng: tuple[int, int] = (40, 70)

    t0: float = time.time()
    corpus: Counter[bytes] = build_corpus(w, s23)
    print(f'w={w}: background {sum(corpus.values())} windows, {len(corpus)} distinct patterns [{time.time()-t0:.0f}s]', flush=True)

    n_corpus_windows = sum(corpus.values())
    cmax: int = calibrate(w, corpus, lo_null)
    print(f'calibrated c_max = {cmax}  [{time.time()-t0:.0f}s]', flush=True)

    rules: list[tuple[str, Callable[[tuple[int, int, int, int]], bool]]] = [
        ('plain', lambda x: True),
        ('complexity>=3', lambda x: x[3] >= 3),
        (f'rare(c<={cmax})', lambda x: x[2] <= cmax)
    ]

    rows: list[dict[str, str | int | float]] = []

    for name in ('planted', 'null'):

        for t in range(N_TEST):
            rng: random.Random = random.Random(500000 + (0 if name == 'planted' else 1000) + t)
            A: list[int]
            B: list[int]
            tA: list[Interval]
            tB: list[Interval]
            dist: list[int]

            if name == 'planted':
                motifs: list[tuple[list[Arc], int, int]] = draw_motifs(rng, s16, sizes)
                planting: list[tuple[list[Arc], int]] = [(m[0], m[1]) for m in motifs]
                A, tA = plant_multi(rng.randint(*bg_rng), rng, planting)
                B, tB = plant_multi(rng.randint(*bg_rng), rng, planting)
                dist = [m[2] for m in motifs]

            else:
                A, B = nested_sequence(rng.randint(*lo_null), rng), nested_sequence(rng.randint(*lo_null), rng)
                tA, tB, dist = [], [], []

            hits: list[tuple[int, int, int, int]] = pair_hits(A, B, w, corpus)

            before = stage_support(hits,w,tA,tB)
            for rule, sel in rules:
                kept = [x for x in hits if sel(x)]
                regs = regions([(x[0],x[1]) for x in kept], w)
                metrics = region_metrics(regs,tA,tB,len(A),len(B))
                rec = [m for m, *_ in json.loads(metrics["matches_json"])]
                after = stage_support(kept,w,tA,tB)
                rows.append({
                    "w": w,
                    "set": name,
                    "trial": t,
                    "rule": rule,
                    **metrics,
                    **prefixed("pre_filter",before),
                    **prefixed("post_filter",after),
                    "mean_background_count_retained_hits": mean([x[2] for x in kept]) if kept else None,
                    "mean_background_count_recovered_support": recovered_background_count(kept,w,tA,tB,rec),
                    "cmax": cmax,
                    "n_corpus_windows": n_corpus_windows,
                    "nA": len(A), "nB": len(B),
                    "recovered_sizes": ','.join(str(sizes[m]) for m in rec),
                    "distinct":','.join(map(str, dist))
                })

    # Save
    df = pd.DataFrame(rows)
    df.to_csv(results_path / f"rarity_w{w}.csv", index=False)

    summary = summarize_regions(df,["rule","set"])

    for size in sizes:
        summary[f"recovery_rate_size_{size}"] = [
            float(df[(df.rule==r.rule)&(df["set"]=="planted")].recovered_sizes.apply(
                lambda x: str(size) in x.split(',')).mean()) if r["set"]=="planted" else None
            for _,r in summary.iterrows()]

    summary.to_csv(results_path / "summaries" / f"rarity_w{w}_summary.csv",index=False)
    print("Saved", len(rows), "rows in", round(time.time() - t0), "s")

    return df


if __name__ == "__main__":
    run(12)
    run(16)
    run(20)