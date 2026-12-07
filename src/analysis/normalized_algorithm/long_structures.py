"""
Validate structural RNA alignment on homologous and unrelated rRNA pairs.

For the 16S_Bio dataset, align every unordered pair of real structures (``pos``)
or replace the second structure with a random decoy (``neg``). Each decoy
matches its source's structural-sequence length and is generated using the
empirical helix-length distribution.

For the 23S dataset, align every unordered pair of 23S structures (``pos23``)
or use cross-family 16S–23S pairs as unrelated negatives. The latter use
either full 23S structures (``neg_full``) or randomly selected, rebased 23S
windows matching the 16S length (``neg_crop``).
"""

import itertools
import random
import time
import os
import pandas as pd

from analysis.validation_lib import BASE, qualifies, to_seq, gen_decoy, helix_lengths, span_metrics, binary_auc, load_sequences
from src.main.algorithms.normalized_algorithm import local_align, NormalizedLocalAlignment
from src.main.serna_porting.structural_rebase import rebase, simulate



results_path: str = "../results/normalized/long_structures/"
os.makedirs(results_path, exist_ok=True)



def alignment_row(label: str, a: str, b: str,
                  x: list[int], y: list[int]) -> dict[str, str | int | float | None]:
    """Align a pair and collect its common validation measurements."""

    result: NormalizedLocalAlignment = local_align(x, y, **BASE)
    row: dict[str, str | int | float | None] = {
        'label': label,
        'a': a,
        'b': b,
        'len_a': len(x),
        'len_b': len(y),
        'score': result.score,
        'length': len(result.matched_pairs),
        'agreement': result.structural_agreement,
        'qualifies': int(qualifies(result)),
    }

    row.update(span_metrics(result, len(x), len(y)))
    return row


def run_compare_16s(part: str) -> pd.DataFrame:
    """Compare all 16S_Bio pairs, using real or decoy second sequences."""

    real = load_sequences("16S_Bio")
    empirical_lengths: list[int] = [length for seq in real.values() for length in helix_lengths(simulate(seq))]

    rng: random.Random = random.Random(42)

    names: list[str] = rng.sample(
        sorted(real),
        k=min(20, len(real))
    )
    decoys: dict[str, list[int]] = {}

    for name in names:
        # Preserve the original per-name seed and decoy-generation procedure
        rng: random.Random = random.Random(f"decoy|{name}")
        decoys[name] = to_seq(gen_decoy(len(real[name]), rng, empirical_lengths))[0]

    rows: list[dict[str, str | int | float | None]] = []
    started: float = time.time()
    for a, b in itertools.combinations(names, 2):
        other = real[b] if part == 'pos' else decoys[b]
        rows.append(alignment_row(part, a, b, real[a], other))

    # Save
    df = pd.DataFrame(rows)
    df.to_csv(f"{results_path}long_alignment_{part}.csv", index=False)
    print("Saved", len(rows), "rows in", round(time.time() - started), "s")
    return df



def build_jobs(mode: str) -> list[tuple[str, str, str, list[int], list[int]]]:
    """Construct positive 23S or cross-family negative alignment jobs."""

    s16 = load_sequences('16S_Bio')
    s23 = load_sequences('23S')

    n16: list[str] = list(s16)
    n23: list[str] = list(s23)

    selected_16s: list[str] = random.Random(42).sample(
        sorted(n16),
        k=min(10, len(n16))
    )

    if mode == 'pos23':
        # Each unordered pair of distinct 23S structures is a positive pair
        return [('pos23', a, b, s23[a], s23[b])
                for a, b in itertools.combinations(n23, 2)]

    if mode == 'neg_full':
        # Every other 16S structure is compared with every full 23S structure
        return [('neg_full', a, b, s16[a], s23[b])
                for a in selected_16s for b in n23]

    jobs: list[tuple[str, str, str, list[int], list[int]]] = []

    for a in selected_16s:

        for b in n23:
            rng: random.Random = random.Random(f"crop|{a}|{b}")
            length: int = len(s16[a])

            # Keep the original five-position margin before allowing a crop
            if len(s23[b]) < length + 5:
                continue

            start: int = rng.randint(0, len(s23[b]) - length)
            cropped = rebase(s23[b], start, start + length - 1)
            jobs.append(('neg_crop', a, b, s16[a], cropped))

    return jobs



def run_compare_23s(mode: str, start: int, end: int) -> pd.DataFrame:
    """Align the selected half-open slice of 23S/cross-family jobs."""

    jobs: list[tuple[str, str, str, list[int], list[int]]] = build_jobs(mode)[start:end]
    rows: list[dict[str, str | int | float | None]] = []
    started: float = time.time()

    for label, a, b, x, y in jobs:
        rows.append(alignment_row(label, a, b, x, y))

    # Save
    df = pd.DataFrame(rows)
    df.to_csv(f"{results_path}long_alignment_{mode}_{start}_{end}.csv", index=False)
    print("Saved", len(rows), "rows in", round(time.time() - started), "s")
    return df




def summarize_family_discrimination(positive: pd.DataFrame, control: pd.DataFrame) -> dict:
    """Descriptive group discrimination; not verified local motif recovery."""

    return {
        'positive_group': positive.label.iloc[0] if not positive.empty else None,
        'control_group': control.label.iloc[0] if not control.empty else None,
        'n_positive': len(positive), 'n_control': len(control),
        'same_family_qualification_rate': positive.qualifies.mean(),
        'control_qualification_rate': control.qualifies.mean(),
        **{f'mean_{col}_{group}': data[col].mean()
           for group, data in (('positive', positive), ('control', control))
           for col in ('coverage_a', 'coverage_b', 'matched_coverage_a', 'matched_coverage_b')},
        **{f'family_level_discrimination_auc_{col}': binary_auc(positive[col], control[col])
           for col in ('score', 'length', 'agreement')},
    }


if __name__ == "__main__":
    pos = run_compare_16s("pos")
    neg = run_compare_16s("neg")

    pos23 = run_compare_23s("pos23", 0, 1000)
    neg_full = run_compare_23s("neg_full", 0, 1000)
    neg_crop = run_compare_23s("neg_crop", 0, 1000)

    summaries = [summarize_family_discrimination(p, n)
                 for p, n in ((pos, neg), (pos, neg_full), (pos, neg_crop),
                              (pos23, neg_full), (pos23, neg_crop))
                 if not p.empty and not n.empty]

    pd.DataFrame(summaries).to_csv(f"{results_path}family_level_discrimination_summary.csv", index=False)