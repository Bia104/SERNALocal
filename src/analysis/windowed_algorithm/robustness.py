"""
Compare fixed-size and multi-size window searches on RNA arc structures.

Two independently runnable analyses are provided:

* ``synthetic``: compare fixed-size, multi-size and mobile-window searches
  on exactly the same planted motifs and random negatives. Both conventional
  similarity and pattern-normalized multi-size scores are recorded.
* ``real``: search fragments of one of three 16S source structures in real
  targets and structure-preserving random decoys.

The synthetic CSV combines the synthetic scoring variants with the
mobile-window results.
"""

import random
import json
import time
import os

import pandas as pd

from pathlib import Path

from src.paths import RESULTS_DIR
from src.analysis.windowed_metrics import plant_perturbed, window_candidates, window_evaluation, prefixed, summarize_paired, discrimination
from src.main.serna_porting.structural_rebase import rebase, simulate
from src.analysis.validation_lib import gen_arcs_index_space, make_motif, to_seq, gen_decoy, helix_lengths, load_sequences


results_path: Path = RESULTS_DIR / "windowed" / "robustness"
os.makedirs(results_path / "summaries", exist_ok=True)


# Configuration
SYNTHETIC_SIZES: tuple[int, ...] = (16, 24)
CHANGES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("ins", (0, 1, 2, 4)),
    ("del", (1, 2, 4))
)

SOURCE_IDS: tuple[str, ...] = (
    "CRW_16S_B_Ac_3.ct",
    "CRW_16S_B_Ac_55.ct",
    "CRW_16S_B_Ac_106.ct"
)

REAL_PATTERN_LENGTH = 40
REAL_WINDOW_SIZES: tuple[int, ...] = (36, 38, 40, 42, 44)



def best_window_scores(molecule, pattern, sizes):
    """Original and query-normalized candidates for each size; no rescore."""
    result={}

    for size in sizes:
        candidates=window_candidates(molecule,pattern,size)
        result[size]=(candidates,[(a,b,v*min(b-a+1,len(pattern))/len(pattern)) for a,b,v in candidates])

    return result


def variant_candidates(scores, size):
    single=scores[size][0]
    multi=[c for original,_ in scores.values() for c in original]
    adjusted=[c for _,norm in scores.values() for c in norm]

    return dict(single=single,multi=multi,multi_minnorm=multi,multi_testnorm=adjusted,mobile=single)


def run_synthetic(*, trials: int = 60) -> pd.DataFrame:
    """
    Run all search variants on the same planted and null molecules.

    The single-window, multi-window and mobile-window scores are paired by
    trial, making differences attributable to the search rather than sampling.
    """

    started = time.time()
    seed = 70000
    rows: list[dict[str, str | int | float]] = []

    for motif_size in SYNTHETIC_SIZES:
        relative_arcs, motif_span = make_motif("hpk", motif_size)
        pattern, _ = to_seq([(left + 1, right + 1) for left, right in relative_arcs])
        candidate_sizes = [motif_size + delta for delta in range(-4, 5)]

        for mode, change_counts in CHANGES:

            for changes in change_counts:

                for trial in range(trials):
                    seed += 1
                    rng = random.Random(seed)

                    planted, reference, truth = plant_perturbed(
                        rng.randint(15, 45), relative_arcs, motif_span,
                        rng, mode, changes
                    )

                    null_rng = random.Random(seed + 10**6)
                    null_arcs, _ = gen_arcs_index_space(len(planted), null_rng, 0.0)
                    null, _ = to_seq([(left + 1, right + 1) for left, right in null_arcs])

                    row=dict(size=motif_size,mode=mode,m=changes,trial=trial,
                             reference_start=reference[0],reference_end=reference[1],
                             reference_pairs_json=json.dumps(truth))

                    for label,target,ref in (('planted',planted,reference),('null',null,None)):
                        t0=time.perf_counter()
                        scores=best_window_scores(target,pattern,candidate_sizes)
                        row[f'{label}_all_sizes_runtime_s']=time.perf_counter()-t0

                        for variant,candidates in variant_candidates(scores,motif_size).items():
                            metrics=window_evaluation(candidates,ref,query_length=len(pattern))
                            row[f'{label}_{variant}']=metrics['max_sim']
                            row.update(prefixed(f'{label}_{variant}',metrics))

                    rows.append(row)

        print(f"done size {motif_size} {time.time() - started:.0f}s", flush=True)

    df=pd.DataFrame(rows)
    df.to_csv(results_path / "synthetic.csv",index=False)

    summarize_paired(df,['size','mode','m'],['single','multi','multi_minnorm','multi_testnorm','mobile']).to_csv(results_path / "summaries" / "synthetic_summary.csv",index=False)
    print("Saved", len(rows), "rows in", round(time.time() - started), "s")

    return df



def run_real(
    source_index: int
) -> pd.DataFrame:
    """
    Compare source fragments against original and decoy 16S structures.

    The target order and three predefined sources are intentionally preserved
    to reproduce the original real-data sampling and CSV outputs.
    """

    if not 0 <= source_index < len(SOURCE_IDS):
        raise ValueError(f"source_index must be between 0 and {len(SOURCE_IDS) - 1}")

    real: dict[str, list[int]] = load_sequences("16S_Bio")
    empirical_lengths: list[int] = [length for seq in real.values() for length in helix_lengths(simulate(seq))]

    source_id = SOURCE_IDS[source_index]

    # Randomly select 10 structures, excluding all source structures
    rng: random.Random = random.Random(42)

    available_targets: list[str] = [
        name for name in sorted(real)
        if name not in SOURCE_IDS
    ]

    targets: list[str] = rng.sample(
        available_targets,
        k=10
    )

    # Generate one decoy per selected target
    decoys: dict[str, list[int]] = {}

    for name in targets:
        rng: random.Random = random.Random(f"decoy|{name}")
        decoys[name] = to_seq(
            gen_decoy(len(real[name]), rng, empirical_lengths)
        )[0]

    started = time.time()
    rows: list[dict[str, str | int | float]] = []

    for fraction in (0.10, 0.45, 0.80):
        start = int(fraction * (len(real[source_id]) - REAL_PATTERN_LENGTH))
        pattern = rebase(real[source_id], start, start + REAL_PATTERN_LENGTH - 1)

        for label, pool in (("pos", real), ("neg", decoys)):

            for name in targets:
                molecule = pool[name]
                reference=(start,start+len(pattern)-1) if label=='pos' and start+len(pattern)<=len(molecule) else None
                kind='source_position_proxy' if reference is not None else ('control' if label=='neg' else 'proxy_out_of_bounds')

                t0=time.perf_counter()
                scores=best_window_scores(molecule,pattern,REAL_WINDOW_SIZES)
                elapsed=time.perf_counter()-t0

                single=scores[REAL_PATTERN_LENGTH][1]
                multi=[c for _,norm in scores.values() for c in norm]
                row=dict(source=source_id,frac=fraction,pattern_start=start,label=label,mol=name,
                         reference_kind=kind,reference_start=reference[0] if reference else None,
                         reference_end=reference[1] if reference else None,runtime_s=elapsed)

                for method,candidates in (('single',single),('multi',multi)):
                    metrics=window_evaluation(candidates,reference,query_length=len(pattern))
                    row[method]=metrics['max_sim']; row.update(prefixed(method,metrics))

                best=next((c for c in multi if c[2]==row['multi']),None)
                row['best_size']=best[1]-best[0]+1 if best else None
                rows.append(row)

        print(f"frac {fraction} done {time.time() - started:.0f}s", flush=True)

    # Save
    df=pd.DataFrame(rows)
    df.to_csv(results_path / f"real_{source_index}.csv",index=False)

    summaries=[]

    for frac,g in df.groupby('frac'):
        p=g[g.label=='pos']; n=g[g.label=='neg']; eligible=p[p.reference_kind=='source_position_proxy']

        for method in ('single','multi'):
            row=dict(source=source_id,frac=frac,method=method,reference_kind='source_position_proxy',n_eligible=len(eligible),
                     **discrimination(p[method],n[method]))

            for metric in ('expected_iou','expected_recovery','first_recovery','optimistic_recovery','accepted_recovery','n_at_max'):
                row['mean_'+metric]=eligible[f'{method}_{metric}'].mean()
            row["conditional_recovery"] = eligible.loc[eligible[f"{method}_accepted"]==1,f"{method}_expected_recovery"].mean()
            summaries.append(row)

    pd.DataFrame(summaries).to_csv(results_path / "summaries" / f"real_{source_index}_summary.csv",index=False)
    print("Saved", len(rows), "rows in", round(time.time() - started), "s")

    return df



if __name__ == "__main__":
    run_synthetic()
    run_real(0)
    run_real(1)
    run_real(2)