"""
Null pairs experiment for normalized local alignment.

For each structure size, the script generates `PAIRS` pairs of random structures,
no motif is deliberately planted; incidental structural matches remain possible.
It then aligns each pair with `local_align()` using the frozen `BASE`
parameters and records the alignment's score, length and structural
agreement, plus whether it qualifies.

The mean of `background_match` per size is the empirical background match rate.
"""

import pandas as pd
import os
import random
import time

from pathlib import Path

from src.paths import RESULTS_DIR
from src.analysis.validation_lib import Arc, BASE, NormalizedLocalAlignment, gen_arcs_index_space, qualifies, to_seq
from src.main.algorithms.normalized_algorithm import local_align


results_path: Path = RESULTS_DIR / "normalized" / "null_pairs"
os.makedirs(results_path / "summaries", exist_ok=True)


# Configuration
PAIRS: int = 300                            # independent random pairs per (background, size)
SIZES: tuple[int, ...] = (20, 40, 60, 80)   # number of arcs in each structure

PK_PROB_BY_BG: dict[str, float] = {'nested': 0.0, 'pk': 0.7}
Row = dict[str, str | int | float]



def run_null_pairs(bg_name: str) -> pd.DataFrame:
    """
    Run the null pairs experiment for a given background type.
    """

    pk: float = PK_PROB_BY_BG[bg_name]
    rows: list[Row] = []
    t0: float = time.time()

    for n in SIZES:
        for i in range(PAIRS):
            rng: random.Random = random.Random(f"{bg_name}|{n}|{i}|null")

            # Two independent structures drawn back to back from the same RNG
            a: list[Arc] = gen_arcs_index_space(n, rng, pk)[0]
            b: list[Arc] = gen_arcs_index_space(n, rng, pk)[0]

            # Structural sequences
            sA: list[int] = to_seq([(x + 1, y + 1) for x, y in a])[0]
            sB: list[int] = to_seq([(x + 1, y + 1) for x, y in b])[0]

            r: NormalizedLocalAlignment = local_align(sA, sB, **BASE)

            accepted = int(qualifies(r))
            row: Row = {
                'bg': bg_name,
                'n_arcs': n,
                'pair': i,
                'score': r.score,
                'length': len(r.matched_pairs),         # number of matched arc pairs
                'agreement': r.structural_agreement,    # fraction identical after rebasing
                'qualifies': accepted,
                'background_match': accepted
            }
            rows.append(row)

        print(f"DONE: bg={bg_name} n={n} elapsed {time.time()-t0:.0f}s", flush=True)

    # Save
    df = pd.DataFrame(rows)
    df.to_csv(results_path / f"null_model_{bg_name}.csv", index=False)

    summary = df.groupby(['bg', 'n_arcs'], as_index=False).agg(
        n_pairs=('pair', 'size'), n_background_matches=('background_match', 'sum'),
        background_match_rate=('background_match', 'mean')
    )
    summary.to_csv(results_path / "summaries" / f"null_model_{bg_name}_summary.csv", index=False)
    print("Saved", len(rows), "rows in", round(time.time()-t0), "s")
    return df



if __name__ == "__main__":
    run_null_pairs("nested")
    run_null_pairs("pk")