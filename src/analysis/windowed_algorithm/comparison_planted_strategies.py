"""
Validate window-based RNA motif searches on planted and null structures.

The planted-motif comparison tests hairpins and H-type pseudoknots of
8, 12, 16 and 24 arcs on nested or pseudoknotted random backgrounds.
For every trial, it searches all mobile windows of the molecule and
compares the highest similarity against that of a size-matched null.

The fixed-window comparison uses H-type pseudoknots of 16 and 24 arcs
on nested backgrounds. It compares non-overlapping windows with several
padding widths against mobile windows advancing by one arc. The output
includes the raw pair scores.
"""

import random
import time
import os

import pandas as pd

from pathlib import Path

from src.paths import RESULTS_DIR
from src.analysis.windowed_metrics import window_candidates, window_evaluation, prefixed, discrimination
from src.analysis.validation_lib import gen_arcs_index_space, make_motif, plant, to_seq


results_path: Path = RESULTS_DIR / "windowed" / "planted_comparison"
os.makedirs(results_path / "summaries", exist_ok=True)


# Configuration
MOTIF_SIZES: tuple[int, ...] = (8, 12, 16, 24)
FRAGMENT_PADDING: tuple[int, ...] = (0, 4, 8, 16, 32)
FRAGMENT_JUMP: tuple[int, ...] = (1, 2, 3, 4, 8)



def run_planted(background: str, trials: int) -> pd.DataFrame:
    """Search planted motifs and same-size random nulls in mobile windows."""

    pseudoknot_probability: float = {'nested': 0.0, 'pk': 0.7}[background]
    rows: list[dict[str, str | int | float | None]] = []
    seed: int = 20000
    started: float = time.time()

    for kind in ('hairpin', 'hpk'):
        for size in MOTIF_SIZES:
            relative_arcs, motif_extent = make_motif(kind, size)

            # Convert the motif arcs into a standalone structural sequence
            pattern, _ = to_seq([
                (left + 1, right + 1) for left, right in relative_arcs
            ])

            for trial in range(trials):
                seed += 1
                rng: random.Random = random.Random(seed)
                background_arcs: int = rng.randint(15, 45)

                molecule, truth = plant(
                    background_arcs, relative_arcs, motif_extent,
                    rng, pseudoknot_probability,
                )

                reference = (min(truth),max(truth))
                t0 = time.perf_counter()

                candidates = window_candidates(molecule,pattern,min(len(molecule),len(pattern)))
                elapsed = time.perf_counter()-t0

                metrics = window_evaluation(candidates,reference,query_length=len(pattern))
                true_start = min(truth)
                true_scores = [c[2] for c in candidates if c[:2]==reference]

                far = [c[2] for c in candidates if abs(c[0]-true_start)>=size]
                rows.append(dict(bg=background,kind=kind,size=size,trial=trial,label='planted',
                                 n_arcs=len(molecule),reference_start=reference[0],reference_end=reference[1],
                                 true_sim=max(true_scores,default=None),best_far=max(far,default=0.),
                                 truth_is_argmax=metrics['optimistic_exact'],runtime_s=elapsed,**metrics))

                null_rng: random.Random = random.Random(seed + 10**6)
                null_arcs, _ = gen_arcs_index_space(
                    len(molecule), null_rng, pseudoknot_probability
                )
                null_molecule, _ = to_seq([
                    (left + 1, right + 1) for left, right in null_arcs
                ])

                t0 = time.perf_counter()
                candidates = window_candidates(null_molecule,pattern,min(len(null_molecule),len(pattern)))
                elapsed = time.perf_counter()-t0

                rows.append(dict(bg=background,kind=kind,size=size,trial=trial,label='null',
                                 n_arcs=len(null_molecule),runtime_s=elapsed,**window_evaluation(candidates,query_length=len(pattern))))

        print(f'done {kind} {time.time() - started:.0f}s', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(results_path / f"planted_{background}.csv",index=False)

    summarize(df,['bg','kind','size']).to_csv(results_path / "summaries" / f"planted_{background}_summary.csv",index=False)
    return df


def summarize(df,keys):
    rows=[]

    for key,g in df.groupby(keys):
        p=g[g.label=='planted']; n=g[g.label=='null']
        row=dict(zip(keys,key if isinstance(key,tuple) else (key,)))
        row.update(discrimination(p.max_sim,n.max_sim))

        for col in ('expected_iou','expected_recovery','first_recovery','optimistic_recovery',
                    'expected_exact','accepted_recovery','n_at_max','candidate_reference_coverage',
                    'candidate_contains_reference','candidate_max_iou','expected_query_length_capacity','n_windows','runtime_s'):
            row['mean_'+col]=p[col].mean()

        rows.append(row)

    return pd.DataFrame(rows)


def run_padding(trials: int = 100) -> pd.DataFrame:
    """Compare fixed padded windows with the mobile-window reference."""

    rows: list[dict[str, str | int | float | None]] = []
    seed: int = 60000
    started: float = time.time()

    for size in (16, 24):
        relative_arcs, motif_extent = make_motif('hpk', size)
        pattern, _ = to_seq([
            (left + 1, right + 1) for left, right in relative_arcs
        ])

        for padding, jump in zip(FRAGMENT_PADDING, FRAGMENT_JUMP):

            for trial in range(trials):
                seed += 1
                rng: random.Random = random.Random(seed)
                molecule, truth = plant(
                    rng.randint(15, 45), relative_arcs, motif_extent, rng, 0.0
                )

                null_rng: random.Random = random.Random(seed + 10**6)
                null_arcs, _ = gen_arcs_index_space(
                    len(molecule), null_rng, 0.0
                )
                null_molecule = to_seq([
                    (left + 1, right + 1) for left, right in null_arcs
                ])[0]

                reference=(min(truth),max(truth))
                row=dict(size=size,padding=padding,jump=jump,trial=trial,
                         reference_start=reference[0],reference_end=reference[1])

                for strategy in ('mob','fix'):

                    for label,target,ref in (('planted',molecule,reference),('null',null_molecule,None)):
                        width=min(len(pattern),len(target))+(padding if strategy=='fix' else 0)
                        step=width if strategy=='fix' else jump
                        t0=time.perf_counter()

                        candidates=window_candidates(target,pattern,width,step)
                        elapsed=time.perf_counter()-t0
                        metrics=window_evaluation(candidates,ref,query_length=len(pattern))

                        row.update(prefixed(f'{strategy}_{label}',metrics))
                        row[f'{strategy}_{label}_max']=metrics['max_sim']
                        row[f'{strategy}_{label}_runtime_s']=elapsed

                rows.append(row)

        print(f'done size {size} {time.time() - started:.0f}s', flush=True)

    df=pd.DataFrame(rows)
    df.to_csv(results_path / f"padding_sizes.csv",index=False)

    summaries=[]

    for (size,padding,jump),g in df.groupby(['size','padding','jump']):

        for strategy in ('mob','fix'):
            p=g[[c for c in g if c.startswith(strategy+'_planted_')]].copy()
            p.columns=[c.removeprefix(strategy+'_planted_') for c in p]; p['label']='planted'

            n=g[[c for c in g if c.startswith(strategy+'_null_')]].copy()
            n.columns=[c.removeprefix(strategy+'_null_') for c in n]; n['label']='null'

            combined = pd.concat(
                [p, n[['max_sim', 'label']]],
                ignore_index=True
            ).assign(
                size=size,
                padding=padding,
                jump=jump,
                strategy=strategy
            )

            summaries.append(summarize(combined,['size','padding','jump','strategy']))
    pd.concat(summaries,ignore_index=True).to_csv(results_path / "summaries" / "padding_sizes_summary.csv",index=False)
    print("Saved", len(rows), "rows in", round(time.time() - started), "s")

    return df



if __name__ == "__main__":
    run_planted('nested', 100)
    run_planted('pk', 100)
    run_padding()