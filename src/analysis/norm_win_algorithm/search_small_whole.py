"""
Compare normalized and windowed localization of 40-arc 16S fragments.

Both methods are evaluated against the same target arc-index interval (IoU >= 0.5).
By default, it is a source-position proxy, not independently verified homology.
Optionally supply independent target reference intervals via reference_intervals.
All intervals written by this script are zero-based, half-open [start, end).
Controls have no localization ground truth and are evaluated by background hits.
"""

import json
import random
import time
import os

import pandas as pd
from pathlib import Path

from src.paths import RESULTS_DIR
from src.main.algorithms.windowed_algorithms import mobile_window_transform
from src.main.serna_porting.structural_rebase import rebase, simulate
from src.analysis.validation_lib import Interval, to_seq, gen_decoy, helix_lengths, auc, load_sequences, interval_iou, alignment_row


results_path: Path = RESULTS_DIR / "norm_win" / "search"
os.makedirs(results_path / "summaries", exist_ok=True)


# Configuration
FRAGMENT_LENGTH: int = 40
FRACTIONS: tuple[float, ...] = (0.10, 0.45, 0.80)

SOURCES: tuple[str, ...] = (
    'CRW_16S_B_Ac_3.ct',
    'CRW_16S_B_Ac_55.ct',
    'CRW_16S_B_Ac_106.ct',
)

IOU_THRESHOLD: float = 0.5
WINDOW_THRESHOLD: float = 0.9

TIE_TOLERANCE: float = 1e-9



def local_alignment_row(
        source: str,
        fraction: float,
        start: int,
        label: str,
        name: str,
        molecule: list[int],
        fragment: list[int],
        reference: Interval | None,
        reference_kind: str
) -> dict[str, int | float | str | None]:
    """Search once with each method and collect comparable metrics."""

    return {
        'source': source,
        'frac': fraction,
        'pattern_start': start,
        'mol': name,
        'len_mol': len(molecule),
        'len_pat': len(fragment),

        'reference_kind': reference_kind,
        'reference_eligible': int(reference is not None),
        'reference_start': reference[0] if reference is not None else None,
        'reference_end': reference[1] if reference is not None else None,

        **window_metrics(molecule, fragment, reference),

        **alignment_row(
            label,
            source,
            name,
            fragment,
            molecule,
            reference=reference,
            include_localization=True,
        ),
    }


def target_reference(source: str, fraction: float, target: str, start: int,
                     target_length: int, references: dict[tuple[str, float, str], Interval] | None
                     ) -> tuple[Interval | None, str]:
    """
    Use independent references where supplied, otherwise source-position proxy.
    Do not silently clip an out-of-range proxy to make it eligible.
    """

    key = (source, fraction, target)

    if references is not None and key in references:

        lo, hi = references[key]

        if not 0 <= lo < hi <= target_length:
            raise ValueError(f"Invalid half-open reference interval for {key}: {(lo, hi)}")

        return (lo, hi), 'independently_mapped'

    if 0 <= start < start + FRAGMENT_LENGTH <= target_length:
        return (start, start + FRAGMENT_LENGTH), 'source_position_proxy'

    return None, 'proxy_out_of_bounds'


def window_metrics(molecule: list[int], fragment: list[int],
                   reference: Interval | None) -> dict[str, int | float | str | None]:
    """
    Evaluate every tied best window, deterministic first and optimistic best.

    With jump=1, the returned windows are ordered by consecutive start index.
    The windowed algorithm uses min(query length, target length) as window size.
    """

    windows = mobile_window_transform(molecule, fragment, 1) if molecule and fragment else []
    scores = [float(window['similarity']) for window in windows]
    maximum = max(scores) if scores else None
    tied = [i for i, score in enumerate(scores)
            if maximum is not None and abs(score - maximum) <= TIE_TOLERANCE]

    width = min(len(molecule), len(fragment))
    first = tied[0] if tied else None
    accepted = int(maximum is not None and maximum >= WINDOW_THRESHOLD - TIE_TOLERANCE)

    row: dict[str, int | float | str | None] = {
        'max_sim': maximum, 'n_windows': len(scores), 'n_windows_at_max': len(tied),
        'windowed_best_starts_json': json.dumps(tied),
        'windowed_first_start': first,
        'windowed_first_end': first + width if first is not None else None,
        'windowed_accepted': accepted,
        'windowed_expected_iou': None, 'windowed_first_iou': None,
        'windowed_optimistic_iou': None, 'windowed_expected_recovery': None,
        'windowed_first_recovery': None, 'windowed_optimistic_recovery': None,
        'windowed_expected_exact': None,
        'windowed_accepted_recovery': None,
        'windowed_first_accepted_recovery': None,
        'windowed_optimistic_accepted_recovery': None
    }

    if reference is not None:
        ious = [interval_iou((i, i + width), reference, False) for i in tied]
        expected = sum(v >= IOU_THRESHOLD for v in ious) / len(ious) if ious else 0.0

        first_ok = int(bool(ious) and ious[0] >= IOU_THRESHOLD)
        optimistic_ok = int(bool(ious) and max(ious) >= IOU_THRESHOLD)

        row.update({
            'windowed_expected_iou': sum(ious) / len(ious) if ious else 0.0,
            'windowed_first_iou': ious[0] if ious else 0.0,
            'windowed_optimistic_iou': max(ious) if ious else 0.0,
            'windowed_expected_recovery': expected,
            'windowed_first_recovery': first_ok,
            'windowed_optimistic_recovery': optimistic_ok,
            'windowed_expected_exact': sum((i, i + width) == reference for i in tied) / len(tied) if tied else 0.0,
            'windowed_accepted_recovery': accepted * expected,
            'windowed_first_accepted_recovery': accepted * first_ok,
            'windowed_optimistic_accepted_recovery': accepted * optimistic_ok
        })

    return row


def summarize_localization(df: pd.DataFrame) -> pd.DataFrame:
    """
    Macro means over eligible query-target pairs, grouped by reference type.

    Conditional recovery uses accepted eligible pairs only. The main accepted
    recovery includes every eligible pair, including rejection/no-window failures.
    """

    rows = []

    for (source, frac, reference_kind), group in df[df.label == 'pos'].groupby(
            ['source', 'frac', 'reference_kind']):
        eligible = group[group.reference_eligible == 1]

        row = {'source': source, 'frac': frac, 'reference_kind': reference_kind,
               'n_pairs': len(group), 'n_eligible': len(eligible),
               'n_ineligible': len(group) - len(eligible),
               'n_no_window': int((eligible.n_windows == 0).sum()),
               'n_no_normalized_traceback': int((eligible.old_len == 0).sum()),
               'n_windowed_accepted': int(eligible.windowed_accepted.sum()),
               'n_normalized_accepted': int(eligible.old_qual.sum())}

        for col in ('windowed_expected_iou', 'windowed_first_iou', 'windowed_optimistic_iou',
                    'windowed_expected_exact', 'windowed_expected_recovery',
                    'windowed_first_recovery', 'windowed_optimistic_recovery',
                    'windowed_accepted_recovery', 'windowed_first_accepted_recovery',
                    'windowed_optimistic_accepted_recovery', 'normalized_target_iou',
                    'normalized_recovery', 'normalized_accepted_recovery',
                    'normalized_query_coverage', 'n_windows_at_max'):
            row[f'mean_{col}'] = eligible[col].mean()

        row['windowed_conditional_recovery'] = eligible.loc[
            eligible.windowed_accepted == 1, 'windowed_expected_recovery'].mean()

        row['normalized_conditional_recovery'] = eligible.loc[
            eligible.old_qual == 1, 'normalized_recovery'].mean()

        rows.append(row)

    return pd.DataFrame(rows)


def summarize_discrimination(positive: pd.DataFrame, control: pd.DataFrame,
                             control_group: str) -> pd.DataFrame:
    """Secondary discrimination AUC and background reporting by source position."""

    rows = []

    for (source, frac), pos in positive.groupby(['source', 'frac']):
        neg = control[(control.source == source) & (control.frac == frac)]

        row = {'source': source, 'frac': frac, 'control_group': control_group,
               'n_positive': len(pos), 'n_control': len(neg),
               'windowed_same_family_hit_rate': pos.windowed_accepted.mean(),
               'normalized_same_family_hit_rate': pos.old_qual.mean(),
               'windowed_background_hit_rate': neg.windowed_accepted.mean(),
               'normalized_background_hit_rate': neg.old_qual.mean()}

        for col in ('max_sim', 'old_score', 'old_len', 'old_agr'):
            p = pos[col].dropna().tolist()
            n = neg[col].dropna().tolist()

            row[f'auc_{col}'] = auc(p, n) if p and n else None
            row[f'n_positive_scored_{col}'] = len(p)
            row[f'n_control_scored_{col}'] = len(n)

        rows.append(row)

    return pd.DataFrame(rows)



def run_search(source_index: int, reference_intervals: dict[tuple[str, float, str], Interval] | None = None) -> pd.DataFrame:
    """Search three fragments from one source against real and decoy targets."""

    real = load_sequences('16S_Bio')
    empirical_lengths = [length for seq in real.values() for length in helix_lengths(simulate(seq))]
    source_id = SOURCES[source_index]

    if len(real[source_id]) < FRAGMENT_LENGTH:
        raise ValueError(f'Source {source_id} is shorter than the fragment length')

    rng = random.Random(42)
    available_targets = [name for name in sorted(real) if name not in SOURCES]
    targets = rng.sample(available_targets, k=10)
    decoys = {}

    for name in targets:
        rng = random.Random(f'decoy|{name}')
        decoys[name] = to_seq(gen_decoy(len(real[name]), rng, empirical_lengths))[0]

    rows: list[dict[str, int | float | str | None]] = []
    started = time.time()

    for fraction in FRACTIONS:
        start = int(fraction * (len(real[source_id]) - FRAGMENT_LENGTH))
        fragment = rebase(real[source_id], start, start + FRAGMENT_LENGTH - 1)

        for label, pool in (('pos', real), ('neg', decoys)):

            for name in targets:
                molecule = pool[name]
                reference, kind = (target_reference(source_id, fraction, name, start, len(molecule),
                                                     reference_intervals)
                                   if label == 'pos' else (None, 'control'))

                rows.append(local_alignment_row(source_id, fraction, start, label, name,
                                          molecule, fragment, reference, kind))

        print(f'frac {fraction} done {time.time() - started:.0f}s', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(results_path / f'search_local_{source_index}.csv', index=False)

    run_location_check(df, source_index)
    summarize_discrimination(df[df.label == 'pos'], df[df.label == 'neg'], 'decoy').to_csv(
        results_path / f'decoy_discrimination_{source_index}.csv', index=False)

    print('Saved', len(rows), 'rows in', round(time.time() - started), 's')
    return df



def run_location_check(search_results: pd.DataFrame, source_index: int) -> pd.DataFrame:
    """Export the already-computed positive localization rows; do not align twice."""

    if 'reference_eligible' not in search_results.columns:
        raise ValueError('New per-pair output required; rerun run_search first.')

    positive = search_results[search_results.label == 'pos'].copy()
    positive.to_csv(results_path / f'location_check_{source_index}.csv', index=False)
    summarize_localization(positive).to_csv(results_path / "summaries" / f'localization_summary_{source_index}.csv', index=False)

    return positive



def run_23s_negatives(source_index: int) -> pd.DataFrame:
    """Search 16S fragments in 23S controls; no reference-location claims."""

    if not 0 <= source_index < len(SOURCES):
        raise ValueError('Source index must be 0, 1, or 2')

    structures_16s = load_sequences('16S_Bio')
    structures_23s = load_sequences('23S')
    source_id = SOURCES[source_index]

    if source_id not in structures_16s:
        raise KeyError(f'Control source {source_id!r} is absent from the 16S JSON')

    if len(structures_16s[source_id]) < FRAGMENT_LENGTH:
        raise ValueError(f'Source {source_id} is shorter than the fragment length')

    if not structures_23s:
        raise ValueError('No 23S controls available')

    rows: list[dict[str, int | float | str | None]] = []
    started = time.time()

    for fraction in FRACTIONS:
        start = int(fraction * (len(structures_16s[source_id]) - FRAGMENT_LENGTH))
        fragment = rebase(structures_16s[source_id], start, start + FRAGMENT_LENGTH - 1)

        for name, molecule in structures_23s.items():
            rows.append(local_alignment_row(source_id, fraction, start, '26_neg', name,
                                      molecule, fragment, None, 'control'))

        print(f'23S fraction {fraction} done {time.time() - started:.0f}s', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(results_path / f'23s_negatives_{source_index}.csv', index=False)

    print('Saved', len(rows), '23S comparisons in', round(time.time() - started), 's')
    return df



if __name__ == '__main__':
    searches = [run_search(i) for i in range(len(SOURCES))]
    for i, search in enumerate(searches):
        controls = run_23s_negatives(i)
        summarize_discrimination(search[search.label == 'pos'], controls, '23S').to_csv(
            results_path / "summaries" / f'23s_discrimination_{i}.csv', index=False)