"""
Positive control + context-shift sensitivity.
The motif's raw structural-sequence values depend on the number of background arcs that close
BEFORE the motif (to its left). Plant the same motif with `c_A` = `c` and `c_B` = `c + delta`.

For every motif kind ('hairpin' or 'hpk', an H-type pseudoknot) x size (16 or 24
arcs) x `delta` (0, 1, 2, 3, 5, 10, 20) x trial:
  1. draw background sizes `nA` and `nB` (30-50 arcs each) and the context `c_A`,
  2. plant the motif with `plant()`: after `c_A` closed arcs in A and after
     `c_A` + `delta` in B,
  3. align the two structural sequences with `local_align()` and score the
     alignment against the known truth.
"""

import os
import random
import time
import pandas as pd

from pathlib import Path

from src.paths import RESULTS_DIR
from src.analysis.validation_lib import BASE, Arc, make_motif, qualifies, score_vs_truth, plant
from src.main.algorithms.normalized_algorithm import local_align, NormalizedLocalAlignment


results_path: Path = RESULTS_DIR / "normalized" / "context_shift"
os.makedirs(results_path, exist_ok=True)


# Configuration
pk: dict[str, float] = {'nested': 0.0, 'pk': 0.7}
TR: int = 100



def run_context_shift(bg_name: str) -> pd.DataFrame:
    """
    Run the context shift experiment for a given background type.
    """

    rows: list[dict[str, int | float | str]] = []
    t0: float = time.time()
    seed: int = 5000

    for kind in ('hairpin', 'hpk'):
        for size in (16, 24):
            rel: list[Arc]
            L: int
            rel, L = make_motif(kind, size)

            for delta in (0, 1, 2, 3, 5, 10, 20):
                for trial in range(TR):
                    seed += 1
                    rng: random.Random = random.Random(seed)

                    nA: int = rng.randint(30, 50)
                    nB: int = rng.randint(30, 50)

                    cA: int = rng.randint(0, min(nA, nB - delta))

                    # Same motif, contexts cA and cA + delta
                    seqA: list[int]
                    tA: list[int]
                    seqA, tA = plant(nA, rel, L, rng, pk[bg_name], cA)

                    seqB: list[int]
                    tB: list[int]
                    seqB, tB = plant(nB, rel, L, rng, pk[bg_name], cA + delta)

                    res: NormalizedLocalAlignment = local_align(seqA, seqB, **BASE)

                    # Truth
                    m: dict[str, float] = score_vs_truth(res, list(zip(tA, tB)))

                    row: dict[str, int | float | str] = {
                        'bg': bg_name, 'kind': kind, 'size': size, 'delta': delta, 'trial': trial,
                        'nA': len(seqA), 'nB': len(seqB),
                        'score': res.score,
                        'length': len(res.matched_pairs),
                        'agreement': res.structural_agreement,
                        'qualifies': int(qualifies(res)),
                        **m    # precision, recall, region_recall_A/B, iou_A/B
                    }
                    rows.append(row)

        print(f"done {kind} elapsed {time.time()-t0:.0f}s", flush=True)

    # Save
    df = pd.DataFrame(rows)
    df.to_csv(results_path / f"context_shift_{bg_name}.csv", index=False)
    print("Saved", len(rows), "rows in", round(time.time() - t0), "s")
    return df


if __name__ == "__main__":
    run_context_shift("nested")
    run_context_shift("pk")