"""
Experiment where the SAME motif is buried in two different random backgrounds,
and then searched with the normalization algorithm.

For one background type, for every motif kind, motif size and trial:
  1. Build the motif (`make_motif`): a 'hairpin' or a 'hpk' (H-type pseudoknot)
     with 8, 12, 16 or 24 arcs.
  2. PLANTED pair: plant it in two random backgrounds of 15-45 arcs each, align
     the two structural sequences with `local_align()`,  and score the alignment
     against the known truth.
  3. NULL pair (size-matched): generate two fresh random structures with the
     SAME arc counts as the planted pair but no shared motif and align those.
     There is no truth to score there, so the truth metrics are left empty.
"""

import pandas as pd

import os
import random
import time

from pathlib import Path

from src.paths import RESULTS_DIR
from src.analysis.validation_lib import BASE, Arc, NormalizedLocalAlignment, gen_arcs_index_space, make_motif, plant, qualifies, score_vs_truth, to_seq, binary_auc, arc_metrics
from src.main.algorithms.normalized_algorithm import local_align


results_path: Path = RESULTS_DIR / "normalized" / "planted_motifs"
os.makedirs(results_path / "summaries", exist_ok=True)


# Configuration
Row = dict[str, str | int | float | None]
TRIALS: int = 100
PK_PROB: dict[str, float] = {'nested': 0.0, 'pk': 0.7}



def run_planted_motifs(bg_name: str) -> pd.DataFrame:
    """
    Run the planted motifs experiment for a given background type.
    """

    rows: list[Row] = []
    t0: float = time.time()
    seed: int = 1000

    for kind in ('hairpin', 'hpk'):

        for size in (8, 12, 16, 24):
            rel: list[Arc]
            L: int
            rel, L = make_motif(kind, size)

            for trial in range(TRIALS):
                seed += 1
                rng: random.Random = random.Random(seed)

                # Number of BACKGROUND arcs in each structure
                nbgA: int = rng.randint(15, 45)
                nbgB: int = rng.randint(15, 45)

                # Same motif buried in two different backgrounds.
                seqA: list[int]
                tA: list[int]
                seqA, tA = plant(nbgA, rel, L, rng, PK_PROB[bg_name])

                seqB: list[int]
                tB: list[int]
                seqB, tB = plant(nbgB, rel, L, rng, PK_PROB[bg_name])

                res: NormalizedLocalAlignment = local_align(seqA, seqB, **BASE)

                truth = list(zip(tA, tB))
                m: dict[str, float] = score_vs_truth(res, truth)
                accepted = bool(qualifies(res))
                metrics = arc_metrics(res, truth, qualified=accepted)

                planted_row: Row = {
                    'bg': bg_name,
                    'kind': kind,
                    'size': size,
                    'trial': trial,
                    'label': 'planted',
                    'nA': len(seqA),
                    'nB': len(seqB),
                    'score': res.score,
                    'length': len(res.matched_pairs),     # number of matched arc pairs
                    'agreement': res.structural_agreement,
                    'qualifies': int(accepted),
                    'background_match': None,
                    **metrics,
                    **m    # precision, recall, region_recall_A/B, iou_A/B
                }

                rows.append(planted_row)

                # NULL pair (size-matched)
                null_rng: random.Random = random.Random(seed + 10**6)

                a: list[Arc] = gen_arcs_index_space(len(seqA), null_rng, PK_PROB[bg_name])[0]
                b: list[Arc] = gen_arcs_index_space(len(seqB), null_rng, PK_PROB[bg_name])[0]

                sA: list[int] = to_seq([(x + 1, y + 1) for x, y in a])[0]
                sB: list[int] = to_seq([(x + 1, y + 1) for x, y in b])[0]

                null_res: NormalizedLocalAlignment = local_align(sA, sB, **BASE)

                null_accepted = bool(qualifies(null_res))
                null_row: Row = {
                    'bg': bg_name,
                    'kind': kind,
                    'size': size,
                    'trial': trial,
                    'label': 'null',
                    'nA': len(sA),
                    'nB': len(sB),
                    'score': null_res.score,
                    'length': len(null_res.matched_pairs),
                    'agreement': null_res.structural_agreement,
                    'qualifies': int(null_accepted),
                    'background_match': int(null_accepted),
                    **arc_metrics(null_res, None, qualified=null_accepted),
                    'precision': None, 'recall': None,
                    'region_recall_A': None, 'region_recall_B': None,
                    'iou_A': None, 'iou_B': None
                }

                rows.append(null_row)

        print(f"done bg={bg_name} kind={kind} elapsed {time.time()-t0:.0f}s", flush=True)

    # Save
    df = pd.DataFrame(rows)
    df.to_csv(results_path / f"planted_motifs_{bg_name}.csv", index=False)
    summarize_planted(df).to_csv(results_path / "summaries" / f"planted_motifs_{bg_name}_summary.csv", index=False)
    print("Saved", len(rows), "rows in", round(time.time() - t0), "s")
    return df


def summarize_planted(df: pd.DataFrame) -> pd.DataFrame:
    """Macro means over planted trials, not conditioned on qualification; null AUC secondary."""
    rows = []
    for (bg, kind, size), group in df.groupby(['bg', 'kind', 'size']):
        p, n = group[group.label == 'planted'], group[group.label == 'null']
        rows.append({
            'bg': bg, 'kind': kind, 'size': size,
            'n_planted': len(p), 'n_null': len(n),
            'n_eligible_references': int(p.arc_recall.notna().sum()),
            'n_defined_precision': int(p.arc_precision.notna().sum()),
            'mean_arc_precision': p.arc_precision.mean(),
            'mean_arc_recall': p.arc_recall.mean(),
            'mean_arc_f1': p.arc_f1.mean(),
            'mean_paired_region_iou': p.paired_region_iou.mean(),
            'mean_traceback_iou_A': p.traceback_iou_A.mean(),
            'mean_traceback_iou_B': p.traceback_iou_B.mean(),
            'localization_rate': p.localized_iou_ge_0_5.mean(),
            'qualified_motif_recovery_rate': p.qualified_motif_recovery.mean(),
            'exact_arc_recovery_rate': p.exact_arc_recovery.mean(),
            'qualified_exact_arc_recovery_rate': p.qualified_exact_arc_recovery.mean(),
            'planted_qualification_rate': p.qualifies.mean(),
            'background_match_rate': n.background_match.mean(),
            **{f'planted_vs_null_auc_{col}': binary_auc(p[col], n[col])
               for col in ('score', 'length', 'agreement')}
        })
    return pd.DataFrame(rows)



if __name__ == "__main__":
    run_planted_motifs("nested")
    run_planted_motifs("pk")