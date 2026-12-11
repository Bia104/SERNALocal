"""
Search bacterial 23S RNA fragments in divergent homologs and size-matched negatives.

For three bacterial 23S source structures, extract 40-arc queries near 20%,
40%, 60%, and 80% of the valid start range. Search each query against all
other 23S structures and ten unrelated controls, each obtained by joining two
16S structures end to end. Each query must contain at least three distinct
structural-sequence values to be evaluated.
"""

import time
import os

import pandas as pd

from pathlib import Path

from src.paths import RESULTS_DIR
from src.analysis.windowed_metrics import discrimination, classify_23s as category, join_sequences as join_structures
from src.main.algorithms.windowed_algorithms import compute
from src.main.serna_porting.structural_rebase import rebase
from src.analysis.validation_lib import load_sequences


results_path: Path = RESULTS_DIR / "windowed" / "homologs"
os.makedirs(results_path / "summaries", exist_ok=True)


# Configuration
PATTERN_LENGTH: int = 40
WINDOW_SIZES: tuple[int, ...] = (36, 40, 44)
MIN_DISTINCT_VALUES: int = 3
PATTERN_FRACTIONS: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8)

SOURCES: tuple[str, ...] = (
    "CRW_23S_B_F_3.ct",
    "CRW_23S_B_Ac_34.ct",
    "CRW_23S_B_C_13.ct"
)

PLASTID_SIZE_EUKARYOTES: frozenset[str] = frozenset({
    "CRW_23S_E_A_4.ct", "CRW_23S_E_G_2.ct"
})



def extract_patterns(
    source_id: str, structures_23s: dict[str, list[int]]
) -> list[tuple[float, int, list[int], int]]:
    """Extract four rebased queries and count their distinct encoded values."""

    source: list[int] = structures_23s[source_id]
    patterns: list[tuple[float, int, list[int], int]] = []

    for fraction in PATTERN_FRACTIONS:
        start: int = int(fraction * (len(source) - PATTERN_LENGTH))
        pattern: list[int] = rebase(
            source, start, start + PATTERN_LENGTH - 1
        )

        patterns.append((fraction, start, pattern, len(set(pattern))))

    return patterns


def show_patterns(structures_23s: dict[str, list[int]]) -> None:
    """Display query complexity and whether each position passes the filter."""

    for source_id in SOURCES:
        print(
            source_id,
            len(structures_23s[source_id]),
            [
                (fraction, distinct, "keep" if distinct >= MIN_DISTINCT_VALUES else "drop")
                for fraction, _start, _pattern, distinct
                in extract_patterns(source_id, structures_23s)
            ]
        )



def best_scores(molecule: list[int], pattern: list[int]) -> dict[int, float]:
    """Find the highest query-length-normalized similarity per window size."""

    scores: dict[int, float] = {}

    for size in WINDOW_SIZES:
        scores[size] = max(
            float(window["similarity"])
            * min(len(window["molecule"]), len(pattern))
            / len(pattern)
            for window in compute(size, molecule, pattern, 1)
        )

    return scores



def run_search(
    source_index: int, part: int,
    structures_23s: dict[str, list[int]],
    structures_16s: dict[str, list[int]]
) -> pd.DataFrame:
    """
    Evaluate two pattern positions from the chosen bacterial 23S source.

    Part 0 covers 20%/40%; part 1 covers 60%/80%. The ten negatives use the
    first 20 16S structures in JSON insertion order, paired i with i+10.
    """

    source_id: str = SOURCES[source_index]
    names_16s: list[str] = list(structures_16s)

    if len(names_16s) < 20:
        raise ValueError("At least 20 16S structures are required for ten joined negatives")

    negatives: dict[str, list[int]] = {
        f"join{index}": join_structures(
            structures_16s[names_16s[index]], structures_16s[names_16s[index + 10]]
        )
        for index in range(10)
    }

    molecules: list[tuple[str, str, str, list[int]]] = [
        (name, category(name), "pos", molecule)
        for name, molecule in structures_23s.items() if name != source_id
    ]
    molecules.extend(
        (name, "neg16x2", "neg", molecule)
        for name, molecule in negatives.items()
    )

    rows: list[dict[str, str | int | float]] = []
    started: float = time.time()

    selected_patterns: list[tuple[float, int, list[int], int]] = extract_patterns(
        source_id, structures_23s
    )[part * 2:(part + 1) * 2]

    for fraction, _start, pattern, distinct in selected_patterns:

        if distinct < MIN_DISTINCT_VALUES:
            continue

        for name, group, label, molecule in molecules:
            scores: dict[int, float] = best_scores(molecule, pattern)
            rows.append({
                "source": source_id,
                "frac": fraction,
                "distinct": distinct,
                "mol": name,
                "group": group,
                "label": label,
                "len_mol": len(molecule),
                "single": scores[PATTERN_LENGTH],
                "multi": max(scores.values())
            })

        print(f"frac {fraction} done {time.time() - started:.0f}s", flush=True)

    # Save
    df=pd.DataFrame(rows)
    df.to_csv(results_path / f"homologs_{source_index}_{part}.csv",index=False)

    summaries=[]
    if not df.empty:

        for frac,g in df.groupby('frac'):

            for group,p in g[g.label=='pos'].groupby('group'):
                n=g[g.label=='neg']

                for col in ('single','multi'):
                    summaries.append(dict(source=source_id,frac=frac,group=group,method=col,
                                          **discrimination(p[col],n[col])))

    pd.DataFrame(summaries).to_csv(results_path / "summaries" / f"homologs_{source_index}_{part}_summary.csv",index=False)
    print("Saved", len(rows), "rows in", round(time.time() - started), "s")

    return df



if __name__ == "__main__":
    for i in range(len(SOURCES)):
        run_search(i, 0, load_sequences("23S"), load_sequences("16S_Bio"))
        run_search(i, 1, load_sequences("23S"), load_sequences("16S_Bio"))