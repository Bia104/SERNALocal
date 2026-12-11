"""
Compare normalized and sliding-window alignment on terminal 5S_PK fragments.

The first and last 16 arcs of each selected 5S_PK structure are used
as queries and compared with other full-length 5S structures and
with selected full-length 16S targets.

Also compares the same queries with 16S fragments of 21 to 37 arcs.
Windowed discrimination between 5S targets and 16S crops and the
normalized cross-family hit rate on the crops are reported.
"""

import os
import time
import random

import pandas as pd

from pathlib import Path
from collections.abc import Iterator

from src.paths import RESULTS_DIR
from src.main.serna_porting.structural_rebase import rebase
from src.main.algorithms.normalized_algorithm import NormalizedLocalAlignment, local_align
from src.main.algorithms.windowed_algorithms import mobile_window_transform
from src.analysis.validation_lib import auc, qualifies, load_sequences, BASE


results_path: Path = RESULTS_DIR / "norm_win" / "real-negatives"
os.makedirs(results_path / "summaries", exist_ok=True)


# Configuration
N_5S_SOURCES: int = 20
N_16S_TARGETS: int = 12

SLICE_LENGTH: int = 16
CROPS_PER_SLICE: int = 10
CROP_SIZE_RANGE: tuple[int, int] = (21, 37)
CROP_SEED: int = 77

PATTERN_NAMES: tuple[str, str] = ("slice5", "slice3")  # slide from the 5' end or the 3' end of the source structure



def score_pattern(pattern: list[int], target: list[int]) -> tuple[list[float], float | None, NormalizedLocalAlignment]:
    """
    Score one query against one target with both alignment methods.

    Return the ordered window similarities, their maximum and the
    normalized alignment computed with the baseline parameters.
    """

    scores: list[float] = (
        [window["similarity"] for window in mobile_window_transform(target, pattern, 1)]
        if target and pattern else []
    )

    old: NormalizedLocalAlignment = local_align(pattern, target, **BASE)
    return scores, max(scores) if scores else None, old


def score_crops(
        source_name: str,
        pattern_name: str,
        pattern: list[int],
        crop_targets: list[tuple[str, list[int]]]
) -> Iterator[dict[str, int | float | str | None]]:
    """
    For each trial, draw a 16S target, a crop length and a valid start
    index. Rebase the crop before scoring and record
    the maximum window similarity and the Normalized qualification flag.
    """

    # Each source and slice gets a reproducible set of crops
    rng: random.Random = random.Random(f"{CROP_SEED}:{source_name}:{pattern_name}")
    for _ in range(CROPS_PER_SLICE):
        target_name: str
        target: list[int]
        target_name, target = rng.choice(crop_targets)

        length: int = rng.randint(*CROP_SIZE_RANGE)
        start: int = rng.randint(0, len(target) - length)
        crop: list[int] = rebase(target, start, start + length - 1)

        best_score: float | None
        old: NormalizedLocalAlignment
        scores, best_score, old = score_pattern(pattern, crop)

        yield {
            "mode": pattern_name,
            "source": source_name,
            "mol": target_name,
            "crop_start": start,
            "crop_len": length,
            "len_pat": len(pattern),
            "len_mol": len(crop),
            "n_windows": len(scores),
            "max_sim": best_score,
            "old_len": len(old.matched_pairs),
            "old_agr": old.structural_agreement,
            "old_qual": int(qualifies(old))
        }



def summarize_discrimination(real_rows: pd.DataFrame, crop_rows: pd.DataFrame) -> pd.DataFrame:
    """
    Reference-group discrimination, not verified local motif recovery.

    Same-family comparisons are full-length 5S targets in both contrasts.
    Hit rates include every pair; absent windows count as non-hits.
    AUC uses only pairs with a defined maximum similarity; counts are saved.
    """

    rows = []

    for mode in PATTERN_NAMES:
        full = real_rows[real_rows['mode'] == mode]
        positive = full[full['label'] == 'pos']

        for contrast, control in (
            ('full_length', full[full['label'] == 'neg']),
            ('matched_length', crop_rows[crop_rows['mode'] == mode])
        ):
            pos_scores = positive['max_sim'].dropna().tolist()
            ctrl_scores = control['max_sim'].dropna().tolist()

            row = {
                'mode': mode, 'contrast': contrast,
                'n_same_family': len(positive), 'n_cross_family': len(control),
                'n_same_family_scored': len(pos_scores),
                'n_cross_family_scored': len(ctrl_scores),
                'reference_group_discrimination_auc_windowed': (
                    auc(pos_scores, ctrl_scores) if pos_scores and ctrl_scores else None
                )
            }

            for group, data in (('same_family', positive), ('cross_family', control)):
                row[f'normalized_{group}_hit_rate'] = data['old_qual'].mean()
                row[f'mean_windowed_similarity_{group}'] = data['max_sim'].mean()

                for threshold in (0.9, 0.8):
                    row[f'windowed_{group}_hit_rate_at_{threshold}'] = (
                        (data['max_sim'].fillna(float('-inf')) >= threshold - 1e-9).mean()
                    )

            rows.append(row)

    return pd.DataFrame(rows)



def run_real_pairs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Score both terminal slices against full targets and 16S crops.
    Save and return the two per-pair DataFrames and the discrimination summary.
    """

    pk: dict[str, list[int]] = load_sequences("5S_PK")
    pkf: dict[str, list[int]] = load_sequences("5S_PKF")
    s16: dict[str, list[int]] = load_sequences("16S")
    sources: list[tuple[str, list[int]]] = list(pk.items())[:N_5S_SOURCES]
    targets16: list[tuple[str, list[int]]] = list(s16.items())[:N_16S_TARGETS]

    if not sources or not targets16:
        raise ValueError("At least one 5S_PK source and one 16S target required.")

    if any(len(seq) < SLICE_LENGTH for _, seq in sources):
        raise ValueError("Each 5S source must contain at least SLICE_LENGTH arcs.")

    if any(len(target) < CROP_SIZE_RANGE[1] for _, target in targets16):
        raise ValueError("Each 16S target must be at least as long as the maximum crop size.")

    mols: list[tuple[str, str, list[int]]] = (
            [("5S_PK", name, seq) for name, seq in pk.items()]
            + [("5S_PKF", name, seq) for name, seq in pkf.items()]
            + [("16S", name, seq) for name, seq in targets16]
    )

    rows: list[dict[str, int | float | str | None]] = []
    crop_rows: list[dict[str, int | float | str | None]] = []
    start_time: float = time.time()

    for source_name, source_seq in sources:
        patterns: tuple[tuple[str, list[int], int], ...] = (
            (PATTERN_NAMES[0], rebase(source_seq, 0, SLICE_LENGTH - 1), 0),
            (PATTERN_NAMES[1], rebase(source_seq, len(source_seq) - SLICE_LENGTH, len(source_seq) - 1), -1)
        )

        for pattern_name, pattern, endpoint_index in patterns:

            for group, target_name, target_seq in mols:

                if target_name == source_name and group == "5S_PK":
                    continue

                scores: list[float]
                best_score: float | None
                old: NormalizedLocalAlignment

                scores, best_score, old = score_pattern(pattern, target_seq)

                rows.append({
                    "mode": pattern_name,
                    "source": source_name,
                    "mol_group": group,
                    "mol": target_name,
                    "label": "neg" if group == "16S" else "pos",
                    "len_pat": len(pattern),
                    "len_mol": len(target_seq),
                    "n_windows": len(scores),
                    "max_sim": best_score,
                    # Endpoint coincidence is descriptive, not an annotated truth location
                    "endpoint_window_is_max": (
                        int(scores[endpoint_index] == best_score) if scores else None
                    ),
                    "old_len": len(old.matched_pairs),
                    "old_agr": old.structural_agreement,
                    "old_qual": int(qualifies(old))
                })

            crop_rows.extend(score_crops(source_name, pattern_name, pattern, targets16))

        print(f"source {source_name} done {time.time() - start_time:.0f}s", flush=True)

    full_df = pd.DataFrame(rows)
    crop_df = pd.DataFrame(crop_rows)
    summary = summarize_discrimination(full_df, crop_df)

    full_df.to_csv(results_path / "full_length.csv", index=False)
    crop_df.to_csv(results_path / "matched_length.csv", index=False)
    summary.to_csv(results_path / "summaries" / "reference_group_discrimination_summary.csv", index=False)

    print(summary.to_string(index=False))
    return full_df, crop_df, summary


if __name__ == "__main__":
    run_real_pairs()