"""
A real structure is taken, damaged by a controlled amount and aligned against the
original.

For one RNA family and each hand-picked base structure of that family,
for every perturbation kind x rate x replicate:
  1. rebuild the base structure's arcs from its structural sequence,
  2. perturb them with `perturb()`, which also reports which arcs it left
     untouched:
       'delete'  drop each arc with probability `rate`;
       'insert'  add `round(rate * n_arcs)` new random arcs;
       'rewire'  with probability `rate` per arc, keep one end and move the other
                 to a random free position,
  3. convert the perturbed arcs back to a structural sequence and align it with
     the ORIGINAL with `normalized_algorithm.local_align()`,
  4. score the alignment against the known truth.
"""

import os
import random
import time
import pandas as pd

from pathlib import Path

from src.paths import RESULTS_DIR
from src.analysis.validation_lib import BASE, Arc, qualifies, score_vs_truth, to_seq, arc_metrics, load_sequences
from src.main.algorithms.normalized_algorithm import local_align, NormalizedLocalAlignment
from src.main.serna_porting.structural_rebase import simulate


results_path: Path = RESULTS_DIR / "normalized" / "perturbed"
os.makedirs(results_path / "summaries", exist_ok=True)


#Configuration
SCALE: int = 4
LEVELS: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)     # Perturbation Rates



def bonds_from_seq_scaled(seq: list[int]) -> list[Arc]:
    """
    Rebuild a structure's arcs from its structural sequence,
    with every position multiplied by `SCALE` so that free
    positions exist between the endpoints.
    """

    return [(o * SCALE, c * SCALE) for o, c in simulate(seq)]



def perturb(
    bonds: list[Arc],
    kind: str,
    rate: float,
    rng: random.Random
) -> tuple[list[Arc], set[Arc]]:
    """
    Damage a structure and report which arcs were left alone.

    Args:
        bonds: the arcs to perturb.
        kind:  'delete', 'insert' or 'rewire'.
        rate:  per-arc probability for 'delete' and 'rewire',
               or the fraction of arcs to add for 'insert'.
        rng:   seeded random.Random.

    Returns:
        (perturbed arcs, untouched arcs).

    Raises:
        ValueError: for an unknown `kind`.
    """

    used: set[int] = {p for b in bonds for p in b}

    # Positions not occupied by any arc endpoint
    free: list[int] = [p for p in range(1, max(used) + SCALE) if p not in used]
    rng.shuffle(free)

    if kind == 'delete':
        kept: list[Arc] = [b for b in bonds if rng.random() >= rate]
        return kept, set(kept)

    if kind == 'insert':
        m: int = round(rate * len(bonds))    # number of arcs to add
        new: list[Arc] = []

        for _ in range(m):

            if len(free) < 2:                # ran out of free positions
                break

            x: int = free.pop()
            y: int = free.pop()
            new.append((min(x, y), max(x, y)))

        return bonds + new, set(bonds)

    if kind == 'rewire':   # keep left end, move right end to a random free slot
        out: list[Arc] = []
        untouched: set[Arc] = set()

        for b in bonds:

            if rng.random() < rate and free:
                r2: int = free.pop()
                out.append((min(b[0], r2), max(b[0], r2)))

            else:
                out.append(b)
                untouched.add(b)

        return out, untouched

    raise ValueError(kind)




def select_bases() -> list[tuple[str, str, list[int]]]:
    bases: list[tuple[str, str, list[int]]] = []

    rng_base = random.Random(42)  # Fixed seed for reproducibility

    for dataset, n in (
        ('5S_PK', 5),
        ('5S_PKF', 2),
        ('16S', 3)
    ):
        d = load_sequences(dataset)

        selected = rng_base.sample(list(d.items()), k=min(n, len(d)))

        for name, structure in selected:
            bases.append((dataset, name, structure))

    return bases



def run_perturbed(fam_name: str) -> pd.DataFrame:
    """
    Run the perturbed experiment for a given RNA family.
    """

    selected_based = [b for b in select_bases() if b[0] == fam_name]

    rows: list[dict[str, str | int | float | None]] = []
    t0: float = time.time()
    attempts: dict[tuple[str, str, float], int] = {}

    for fam, idx, seq in selected_based:
        # 16S structures are longer, hence fewer replicates
        reps: int = 3 if fam == '16S' else 6

        ob: list[Arc] = bonds_from_seq_scaled(seq)
        oseq: list[int]
        obonds: list[Arc]
        oseq, obonds = to_seq(ob)

        assert oseq == seq, f"reconstruction mismatch for {idx}"   # structure round-trips exactly

        oid: dict[Arc, int] = {b: i for i, b in enumerate(obonds)}   # index in the original sequence

        for kind in ('delete', 'insert', 'rewire'):

            for rate in LEVELS:

                for rep in range(reps):
                    rng: random.Random = random.Random(f"{idx}|{kind}|{rate}|{rep}")

                    pb: list[Arc]
                    untouched: set[Arc]
                    pb, untouched = perturb(ob, kind, rate, rng)

                    key = (fam, kind, rate)
                    attempts[key] = attempts.get(key, 0) + 1

                    if len(pb) < 4:
                        continue

                    pseq: list[int]
                    pbonds: list[Arc]
                    pseq, pbonds = to_seq(pb)
                    pid: dict[Arc, int] = {b: i for i, b in enumerate(pbonds)}   # index in the perturbed sequence

                    truth: list[tuple[int, int]] = [(oid[b], pid[b]) for b in untouched if b in oid and b in pid]

                    # Align the ORIGINAL (A) against the PERTURBED (B) structure.
                    res: NormalizedLocalAlignment = local_align(seq, pseq, **BASE)
                    m = score_vs_truth(res, truth) if truth else dict.fromkeys(
                        ('precision', 'recall', 'region_recall_A', 'region_recall_B', 'iou_A', 'iou_B')
                    )
                    accepted = bool(qualifies(res))
                    metrics = arc_metrics(res, truth, qualified=accepted)

                    row: dict[str, str | int | float | None] = {
                        'family': fam,
                        'base': idx,
                        'kind': kind,
                        'rate': rate,
                        'rep': rep,
                        'n_orig': len(seq),
                        'n_pert': len(pseq),
                        'n_truth': len(truth),
                        'score': res.score,
                        'length': len(res.matched_pairs),
                        'agreement': res.structural_agreement,
                        'qualifies': int(accepted),
                        'original_motif_coverage': len(truth) / len(seq),
                        'recovered_original_coverage': metrics['n_correct_pairs'] / len(seq),
                        'n_original_arcs_changed_or_deleted': len(seq) - len(truth),
                        **metrics,
                        **m    # precision, recall, region_recall_A/B, iou_A/B
                    }

                    rows.append(row)

        print(f"done {fam} {idx} elapsed {time.time()-t0:.0f}s", flush=True)

    # Save
    df = pd.DataFrame(rows)
    df.to_csv(results_path / f"perturbed_{fam_name}.csv", index=False)

    keys = ['family', 'kind', 'rate']
    attempted = pd.DataFrame([dict(zip(keys, key), n_attempted=count)
                              for key, count in attempts.items()], columns=keys + ['n_attempted'])
    if not df.empty:
        summary = df.groupby(keys, as_index=False).agg(
            n_trials=('rep', 'size'), n_eligible_references=('arc_recall', 'count'),
            n_defined_precision=('arc_precision', 'count'),
            mean_arc_precision=('arc_precision', 'mean'), mean_arc_recall=('arc_recall', 'mean'),
            mean_arc_f1=('arc_f1', 'mean'),
            mean_original_motif_coverage=('original_motif_coverage', 'mean'),
            mean_recovered_original_coverage=('recovered_original_coverage', 'mean'),
            qualification_rate=('qualifies', 'mean')
        )

    else:
        summary = pd.DataFrame(columns=keys + [
            'n_trials', 'n_eligible_references', 'n_defined_precision',
            'mean_arc_precision', 'mean_arc_recall', 'mean_arc_f1',
            'mean_original_motif_coverage', 'mean_recovered_original_coverage',
            'qualification_rate'
        ])

    summary = attempted.merge(summary, on=keys, how='left')

    for col in ('n_trials', 'n_eligible_references', 'n_defined_precision'):
        summary[col] = summary[col].fillna(0).astype(int)

    summary['n_skipped_too_short'] = summary.n_attempted - summary.n_trials
    summary.to_csv(results_path / "summaries" / f"perturbed_{fam_name}_summary.csv", index=False)

    print("Saved", len(rows), "rows in", round(time.time() - t0), "s")
    return df


if __name__ == "__main__":
    run_perturbed("5S_PK")
    run_perturbed("5S_PKF")
    run_perturbed("16S")