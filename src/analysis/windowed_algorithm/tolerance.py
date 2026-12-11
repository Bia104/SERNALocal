"""
Evaluate tolerance-based windowed RNA structural alignment.

Synthetic validation compares exact and tolerant matching of H-type
pseudoknots with inserted or deleted arcs against size-matched nested null
structures. Each trial evaluates all six tolerance values on the same pair.

Real validation searches bacterial 23S fragments in other 23S structures
and unrelated controls constructed by concatenating two 16S structures.
It compares single-size and multi-size searches at four tolerance values.
"""

import random
import json
import time
import os

import pandas as pd

from pathlib import Path

from src.paths import RESULTS_DIR
from src.analysis.windowed_metrics import plant_perturbed, fast_candidates, window_evaluation, prefixed, traceback_diagnostics, summarize_paired, discrimination, classify_23s, join_sequences
from src.analysis.validation_lib import Arc, gen_arcs_index_space, make_motif, to_seq, load_sequences
from src.main.serna_porting.structural_rebase import rebase
from src.main.algorithms.windowed_algorithms import MoleculeIndex, max_similarity


results_path: Path = RESULTS_DIR / "windowed" / "tolerance"
os.makedirs(results_path / "summaries", exist_ok=True)


# Configuration
TRIALS: int = 100
SYNTHETIC_EPS: tuple[int, ...] = (0, 1, 2, 3, 4, 6)
PERTURBATIONS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ('ins', (0, 1, 2, 4)),
    ('del', (1, 2, 4))
)

FRAGMENT_LENGTH: int = 40

REAL_WINDOW_SIZES: tuple[int, ...] = (36, 40, 44)
REAL_EPS: tuple[int, ...] = (0, 2, 4, 6)
FRACTIONS: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8)
SOURCES: tuple[str, ...] = (
    'CRW_23S_B_F_3.ct', 'CRW_23S_B_Ac_34.ct', 'CRW_23S_B_C_13.ct'
)



def run_synthetic(size: int) -> pd.DataFrame:
    """
    Evaluate all tolerance bands on identical planted and null structures.

    Each row contains the maximum pattern-normalized similarity for every
    tolerance, using windows from size - 4 through size + 4.
    """

    relative_arcs: list[Arc]
    motif_length: int
    relative_arcs, motif_length = make_motif('hpk', size)

    pattern: list[int] = to_seq([(l + 1, r + 1) for l, r in relative_arcs])[0]
    sizes: list[int] = [size + delta for delta in range(-4, 5)]

    rows: list[dict[str, str | int | float]] = []
    seed: int = 90000 + size * 1000
    started: float = time.time()

    for mode, changes in PERTURBATIONS:

        for m in changes:

            for trial in range(TRIALS):
                seed += 1
                rng: random.Random = random.Random(seed)

                planted, reference, truth = plant_perturbed(
                    rng.randint(15, 45), relative_arcs, motif_length, rng, mode, m
                )

                # Generate an independent nested null with the same arc count
                null_rng: random.Random = random.Random(seed + 10**6)
                null_arcs: list[Arc] = gen_arcs_index_space(len(planted), null_rng, 0.0)[0]
                null: list[int] = to_seq([(x + 1, y + 1) for x, y in null_arcs])[0]

                planted_index: MoleculeIndex = MoleculeIndex(planted)
                null_index: MoleculeIndex = MoleculeIndex(null)
                row: dict[str, str | int | float] = {
                    "size": size,
                    "mode": mode,
                    "m": m,
                    "trial": trial
                }

                # Reuse the same structures and indices for every tolerance
                for eps in SYNTHETIC_EPS:

                    for label,index,target,ref in (('planted',planted_index,planted,reference),('null',null_index,null,None)):
                        candidates, windows = fast_candidates(index,pattern,sizes,eps)
                        metrics=window_evaluation(candidates,ref,query_length=len(pattern))
                        row[f'{label}_t{eps}']=metrics['max_sim']
                        row.update(prefixed(f'{label}_t{eps}',metrics))

                        if label=='planted':
                            row.update(prefixed(f'{label}_t{eps}',traceback_diagnostics(candidates,windows,pattern,target,truth,eps)))

                row.update(reference_start=reference[0],reference_end=reference[1],
                           reference_pairs_json=json.dumps(truth),original_arc_survival=len(truth)/len(pattern))

                rows.append(row)

        print(f'{mode} done {time.time() - started:.0f}s', flush=True)

    # Save
    df=pd.DataFrame(rows)
    df.to_csv(results_path / f"synthetic_{size}.csv",index=False)

    summarize_paired(df,['size','mode','m'],[f't{eps}' for eps in SYNTHETIC_EPS]).to_csv(results_path / "summaries" / f"synthetic_{size}_summary.csv",index=False)
    print("Saved", len(rows), "rows in", round(time.time() - started), "s")
    return df



def run_real(
    source_index: int,
    structures_23s: dict[str, list[int]] | None = None,
    structures_16s: dict[str, list[int]] | None = None
) -> pd.DataFrame:
    """
    Search four bacterial 23S fragments against homologs and joined 16S controls.

    Record single-window (40 arcs) and multi-window (36, 40, 44 arcs)
    maximum similarities for each tolerance.
    """

    if not 0 <= source_index < len(SOURCES):
        raise ValueError('source_index must be 0, 1 or 2')

    if structures_23s is None:
        structures_23s = load_sequences('23S')

    if structures_16s is None:
        structures_16s = load_sequences('16S_Bio')

    source: str = SOURCES[source_index]
    names16: list[str] = list(structures_16s)

    if len(names16) < 20:
        raise ValueError('At least 20 16S structures are required')

    targets: dict[str, tuple[str, str, list[int]]] = {
        name: (classify_23s(name), 'pos', molecule)
        for name, molecule in structures_23s.items() if name != source
    }

    for i in range(10):
        targets[f'join{i}'] = (
            'neg16x2', 'neg',
            join_sequences(structures_16s[names16[i]], structures_16s[names16[i + 10]])
        )

    indices: dict[str, MoleculeIndex] = {
        name: MoleculeIndex(target[2]) for name, target in targets.items()
    }

    rows: list[dict[str, str | int | float]] = []
    started: float = time.time()

    source_sequence: list[int] = structures_23s[source]

    for fraction in FRACTIONS:
        start: int = int(fraction * (len(source_sequence) - FRAGMENT_LENGTH))
        pattern: list[int] = rebase(source_sequence, start, start + FRAGMENT_LENGTH - 1)
        distinct: int = len(set(pattern))

        for name, (group, label, _) in targets.items():
            row: dict[str, str | int | float] = {
                "source": source,
                "frac": fraction,
                "distinct": distinct,
                "len_mol": len(targets[name][2]),
                "mol": name,
                "group": group,
                "label": label
            }

            for eps in REAL_EPS:
                scores: dict[int, float] = {
                    size: float(max_similarity(indices[name], pattern, [size], eps)[0])
                    for size in REAL_WINDOW_SIZES
                }

                row[f'single_t{eps}'] = scores[FRAGMENT_LENGTH]
                row[f'multi_t{eps}'] = max(scores.values())

            rows.append(row)

        print(f'frac {fraction} done {time.time() - started:.0f}s', flush=True)

    # Save
    df=pd.DataFrame(rows)
    df.to_csv(results_path / f"tolerance_real_{source_index}.csv",index=False)

    summaries=[]
    for frac,g in df.groupby('frac'):
        n=g[g.label=='neg']

        for group,p in g[g.label=='pos'].groupby('group'):

            for eps in REAL_EPS:

                for method in ('single','multi'):
                    col=f'{method}_t{eps}'
                    summaries.append(dict(source=source,frac=frac,group=group,eps=eps,method=method,
                                          **discrimination(p[col],n[col]),max_control_similarity=n[col].max(),
                                          descriptive_above_observed_control_max_rate=(p[col]>n[col].max()).mean() if len(n) else None))

    pd.DataFrame(summaries).to_csv(results_path / "summaries" / f"tolerance_real_{source_index}_summary.csv",index=False)
    print("Saved", len(rows), "rows in", round(time.time() - started), "s")
    return df



if __name__ == "__main__":
    run_synthetic(16)
    run_synthetic(24)

    run_real(0)
    run_real(1)
    run_real(2)