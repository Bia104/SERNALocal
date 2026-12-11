"""
Loads structural sequences and tunes or validates `local_align()`'s
scoring parameters against them.
"""

import os
import json
import random
import itertools
import pandas as pd

from pathlib import Path

from src.paths import RESULTS_DIR, ANALYSIS_DATA_DIR
from src.main.algorithms.normalized_algorithm import local_align


results_path: Path = RESULTS_DIR / "normalized" / "tuning"
os.makedirs(results_path / "summaries", exist_ok=True)


json_paths: dict[str, Path] = {
            "5S_PKF": ANALYSIS_DATA_DIR / "5S_PKF.json",
            "5S_PK": ANALYSIS_DATA_DIR / "5S_PK.json",
            "16S": ANALYSIS_DATA_DIR / "16S.json"
}



class LocalAlignParamTuner:
    """
    Loads structural sequences and grid-searches `local_align()` scoring parameters,
    reporting same-family and cross-family results separately.
    """

    DEFAULT_PARAMS = dict(
        match_score=3.0,
        mismatch_penalty=1.0,
        gap_penalty=1.5,
        diff_threshold=0.10
    )

    POSITIVE_PAIR_TYPES = {"5S_PKF-5S_PKF", "5S_PK-5S_PK", "16S-16S", "5S_PK-5S_PKF"}
    NEGATIVE_PAIR_TYPES = {"16S-5S_PK", "16S-5S_PKF"}


    def __init__(self, limit_per_group: int):
        self.sequences: dict[str, list[int]] = {}
        self.groups: dict[str, str] = {}
        self.errors: dict[str, str] = {}
        self.seed: int = 42

        for group, path in json_paths.items():
            self._load(path, group, limit_per_group)


    def _load(self, json_path: str, group: str, limit_per_group: int):
        with open(json_path) as f:
            data = json.load(f)
            rng = random.Random(f"{self.seed}:{group}")
            items = sorted(data.items())
            sample_size = min(limit_per_group, len(items))
            selected_items = sorted(rng.sample(items, sample_size))

        for identifier, sequence in selected_items:
            key = f"{group}:{identifier}"

            try:
                seq = json.loads(sequence) if isinstance(sequence, str) else sequence

            except (json.JSONDecodeError, TypeError) as e:
                self.errors[key] = f"Could not parse structural sequence: {e}"
                continue

            if not seq or len(seq) < 4:
                self.errors[key] = "Too few bonds to align meaningfully."
                continue

            self.sequences[key] = seq
            self.groups[key] = group


    def _pair_type(self, key_a: str, key_b: str) -> str:
        ga, gb = self.groups[key_a], self.groups[key_b]
        return "-".join(sorted([ga, gb]))


    def _role(self, pair_type: str) -> str:
        if pair_type in self.POSITIVE_PAIR_TYPES:
            return "Positive"

        if pair_type in self.NEGATIVE_PAIR_TYPES:
            return "Negative"

        return "Unclassified"



    def evaluate(
        self,
        min_length: int,
        min_structural_agreement: float,
        params: dict[str, float] = None
    ) -> list[dict]:
        """
        Run `local_align()` with one parameter combination over every
        pair of loaded structures, tagging each result with its pair_type.

        A pair "qualifies" only if it clears BOTH `min_length` AND
        `min_structural_agreement`.
        """

        params = params if params is not None else self.DEFAULT_PARAMS

        rows = []
        keys = list(self.sequences.keys())

        # Create pairs of all keys without repetition
        for key_a, key_b in itertools.combinations(keys, 2):
            seqA, seqB = self.sequences[key_a], self.sequences[key_b]

            result = local_align(
                seqA, seqB,
                **params
            )

            length = len(result.matched_pairs)
            qualifies = (
                length >= min_length
                and result.structural_agreement >= min_structural_agreement
            )

            rows.append({
                "pair": f"{key_a}-{key_b}",
                "pair_type": self._pair_type(key_a, key_b),
                "score": result.score,
                "length": length,
                "structural_agreement": result.structural_agreement,
                "agreeing_positions": length * result.structural_agreement,
                "accepted_agreeing_positions": length * result.structural_agreement if qualifies else 0.0,
                "qualifies": qualifies,
                "a_start": result.a_range[0],
                "a_end": result.a_range[1],
                "b_start": result.b_range[0],
                "b_end": result.b_range[1],
                "len_seqA": len(seqA),
                "len_seqB": len(seqB)
            })

        return rows



    def validate(
        self,
        params: dict = None,
        min_length: int = 15,
        min_structural_agreement: float = 0.81
    ) -> pd.DataFrame:
        """
        Runs `evaluate()` with a single fixed parameter set over every
        pair and returns the full per-pair results tagged with `role`.
        """

        params = params if params is not None else self.DEFAULT_PARAMS

        rows = self.evaluate(
            min_length=min_length,
            min_structural_agreement=min_structural_agreement,
            params=params
        )

        df = pd.DataFrame(rows)
        df["role"] = df["pair_type"].apply(self._role)
        return df



    @staticmethod
    def summarize(df: pd.DataFrame):
        totals = df.groupby("pair_type").agg(
            n_total=("length", "size"), n_qualifying=("qualifies", "sum"),
            mean_agreeing_positions_all=("agreeing_positions", "mean"),
            mean_agreeing_positions_accepted_all=("accepted_agreeing_positions", "mean")
        )

        qualified = df[df["qualifies"]].groupby("pair_type").agg(
            avg_length=("length", "mean"), avg_agreement=("structural_agreement", "mean"),
            mean_agreeing_positions_qualified=("agreeing_positions", "mean")
        )

        summary = totals.join(qualified)
        summary["qualification_rate"] = summary.n_qualifying / summary.n_total

        print(summary.to_string())
        return summary


    @staticmethod
    def compare_roles(df: pd.DataFrame):
        summary = df.groupby("role").agg(
            n=("length", "size"),
            avg_length=("length", "mean"),
            avg_agreement=("structural_agreement", "mean"),
            mean_agreeing_positions_all=("agreeing_positions", "mean"),
            mean_agreeing_positions_accepted_all=("accepted_agreeing_positions", "mean")
        )

        print(summary.to_string())
        return summary



    def grid_search(
        self,
        match_scores: list[float],
        mismatch_penalties: list[float],
        gap_penalties: list[float],
        diff_thresholds: list[float],
        primary_group: str,
        min_length: int,
        min_structural_agreement: float,
        rank_by: str = "constrained",
        max_negative_qualification_rate: float = 0.02
    ) -> pd.DataFrame:
        """
        Try every combination of the given parameter values. For each
        combination, aggregate SEPARATELY per pair_type, then flatten
        into one row per combination with columns prefixed by pair_type.

        `rank_by` controls how the sorting tradeoff is handled:

          - "naive": sort by combined_primary only.
          - "constrained": drop any combo whose macro-average negative qualification
                           rate exceeds `max_negative_qualification_rate`, then
                           sort survivors by combined_primary. Falls back to
                           "naive" (with a warning) if nothing survives.
          - "pareto": return only combos on the combined_primary maximized with
                      macro-average negative qualification rate minimized, sorted by
                      combined_primary.
        """

        # Evaluation
        df, primary_key = self.run_grid(
            match_scores, mismatch_penalties, gap_penalties, diff_thresholds,
            primary_group, min_length, min_structural_agreement
        )

        sort_col = f"combined_{primary_key}"

        if sort_col not in df.columns:
            print(f"Warning: no pairs found for primary group '{primary_group}'")

        else:
            # Ranking
            df = self.rank(
                df,
                sort_col=sort_col,
                rank_by=rank_by,
                max_negative_qualification_rate=max_negative_qualification_rate
            )

        self.warn_if_flat(df)
        return df


    def run_grid(
        self,
        match_scores: list[float],
        mismatch_penalties: list[float],
        gap_penalties: list[float],
        diff_thresholds: list[float],
        primary_group: str,
        min_length: int,
        min_structural_agreement: float
    ) -> tuple[pd.DataFrame, str]:
        """
        Runs every combination through `evaluate()` and returns the
        raw, unranked per-combo summary DataFrame plus the primary group's
        pair_type key.
        """

        summary_rows = []
        combos = list(itertools.product(
            match_scores, mismatch_penalties, gap_penalties, diff_thresholds
        ))

        primary_key = f"{primary_group}-{primary_group}"

        for idx, (ms, mp, gp, dt) in enumerate(combos, start=1):
            evals = self.evaluate(
                min_length=min_length,
                min_structural_agreement=min_structural_agreement,
                params={
                    "match_score": ms,
                    "mismatch_penalty": mp,
                    "gap_penalty": gp,
                    "diff_threshold": dt
                }
            )

            print(f"[{idx}/{len(combos)}] match={ms} mismatch={mp} "
                  f"gap={gp} threshold={dt} -> {len(evals)} total pairs evaluated")

            row = {
                "match_score": ms, "mismatch_penalty": mp,
                "gap_penalty": gp, "diff_threshold": dt
            }

            pair_types = sorted(set(e["pair_type"] for e in evals))

            negative_rates = []
            n_negative = n_negative_qualifying = 0

            for pt in pair_types:
                group_evals = [e for e in evals if e["pair_type"] == pt]
                qualifying = [e for e in group_evals if e["qualifies"]]

                n_pairs = len(group_evals)
                n_qualifying = len(qualifying)

                qualification_rate = n_qualifying / n_pairs if n_pairs else 0.0

                if qualifying:
                    avg_agreement = sum(e["structural_agreement"] for e in qualifying) / n_qualifying
                    avg_length = sum(e["length"] for e in qualifying) / n_qualifying
                    avg_score = sum(e["score"] for e in qualifying) / n_qualifying
                    combined = sum(e["agreeing_positions"] for e in qualifying) / n_qualifying

                else:
                    avg_agreement = avg_length = avg_score = combined = 0.0

                row[f"n_pairs_{pt}"] = n_pairs
                row[f"n_qualifying_{pt}"] = n_qualifying
                row[f"qualification_rate_{pt}"] = qualification_rate
                row[f"avg_structural_agreement_{pt}"] = avg_agreement
                row[f"avg_length_{pt}"] = avg_length
                row[f"avg_score_{pt}"] = avg_score
                row[f"combined_{pt}"] = combined
                row[f"mean_agreeing_positions_qualified_{pt}"] = combined if n_qualifying else None
                row[f"mean_agreeing_positions_all_{pt}"] = sum(e["agreeing_positions"] for e in group_evals) / n_pairs
                row[f"mean_agreeing_positions_accepted_all_{pt}"] = sum(e["accepted_agreeing_positions"] for e in group_evals) / n_pairs

                if pt in self.NEGATIVE_PAIR_TYPES:
                    negative_rates.append(qualification_rate)
                    n_negative += n_pairs
                    n_negative_qualifying += n_qualifying

            row["n_negative_pairs"] = n_negative
            row["n_negative_qualifying"] = n_negative_qualifying
            row["qualification_rate_negative_pooled"] = (
                n_negative_qualifying / n_negative if n_negative else float("nan")
            )
            row["qualification_rate_negative_macro"] = (
                sum(negative_rates) / len(negative_rates) if negative_rates else float("nan")
            )
            row["qualification_rate_negative_max"] = (
                max(negative_rates) if negative_rates else float("nan")
            )

            summary_rows.append(row)

        return pd.DataFrame(summary_rows), primary_key


    @staticmethod
    def rank(
        df: pd.DataFrame,
        sort_col: str,
        rank_by: str,
        max_negative_qualification_rate: float
    ) -> pd.DataFrame:
        """
        Use the original macro-averaged negative rate for the constraint/frontier.
        Apply one of "naive" / "constrained" / "pareto" ranking. See
        `grid_search`'s docstring for what each mode means.
        """

        if rank_by == "naive":
            return df.sort_values(sort_col, ascending=False)

        if rank_by == "constrained":
            survivors = df[
                df["qualification_rate_negative_macro"] <= max_negative_qualification_rate
            ]

            if survivors.empty:
                print(
                    f"Warning: no combo kept negative leakage <= {max_negative_qualification_rate}; falling back to naive."
                )
                return df.sort_values(sort_col, ascending=False)

            return survivors.sort_values(sort_col, ascending=False)

        if rank_by == "pareto":
            frontier = LocalAlignParamTuner._pareto_frontier(
                df,
                value_col=sort_col,
                cost_col="qualification_rate_negative_macro"
            )
            return frontier.sort_values(sort_col, ascending=False)

        raise ValueError(f"Unknown rank_by={rank_by!r}; expected naive/constrained/pareto")


    @staticmethod
    def _pareto_frontier(df: pd.DataFrame, value_col: str, cost_col: str) -> pd.DataFrame:
        """
        Keep only rows not dominated by another row: a row is dominated if
        some other row has >= value_col AND <= cost_col, with at least one
        strict inequality. Maximizes `value_col`, minimizes `cost_col`.
        """

        keep = []
        records = df.to_dict("records")

        for i, a in enumerate(records):
            dominated = False

            for j, b in enumerate(records):
                if i == j:
                    continue

                better_or_equal = b[value_col] >= a[value_col] and b[cost_col] <= a[cost_col]
                strictly_better = b[value_col] > a[value_col] or b[cost_col] < a[cost_col]

                if better_or_equal and strictly_better:
                    dominated = True
                    break

            if not dominated:
                keep.append(a)

        return pd.DataFrame(keep)


    @staticmethod
    def warn_if_flat(df: pd.DataFrame, rel_tol: float = 0.01):
        """
        Flag any `pair_type` which results barely vary across the whole grid.
        """

        combined_cols = [c for c in df.columns if c.startswith("combined_")]

        for col in combined_cols:
            values = df[col]
            spread = values.max() - values.min()
            center = values.mean() if values.mean() != 0 else 1.0

            if spread / abs(center) < rel_tol:
                pt = col[len("combined_"):]
                print(f"'{pt}' shows almost no variation across the grid.")



    @staticmethod
    def sweep_thresholds(
            df: pd.DataFrame,
            min_lengths: list[int],
            min_agreements: list[float]
    ) -> pd.DataFrame:
        """
        Scans the two qualification thresholds, `min_length` and `min_agreement`, over ONE set of alignments.
        `df` is the output of `validate()`; no alignment is recomputed.
        """

        pos = df[df["role"] == "Positive"]
        neg = df[df["role"] == "Negative"]

        rows = []
        for min_length, min_agreement in itertools.product(min_lengths, min_agreements):
            rows.append({
                "min_length": min_length,
                "min_agreement": min_agreement,
                "n_positive": len(pos),
                "n_positive_qualifying": int(
                    ((pos["length"] >= min_length)
                     & (pos["structural_agreement"] >= min_agreement)).sum()
                ),
                "n_negative": len(neg),
                "n_negative_qualifying": int(
                    ((neg["length"] >= min_length)
                     & (neg["structural_agreement"] >= min_agreement)).sum()
                )
            })

        return pd.DataFrame(rows)



limit = 20
tuner: LocalAlignParamTuner | None = None


def get_tuner() -> LocalAlignParamTuner:
    global tuner
    if tuner is None:
        tuner = LocalAlignParamTuner(limit_per_group=limit)
    return tuner

def run_validate() -> pd.DataFrame:
    """
    Loads structures from `json_paths`, runs a single fixed-parameter
    `validate()` pass, writes the results to CSV and prints the summary report.
    """

    t = get_tuner()
    min_length = 15
    min_structural_agreement = 0.81

    print(f"validating with params={LocalAlignParamTuner.DEFAULT_PARAMS}, "
          f"min_length= {min_length}, "
          f"min_structural_agreement= {min_structural_agreement}")
    print()

    df = t.validate(min_length=min_length, min_structural_agreement=min_structural_agreement)
    df.to_csv(results_path / "local_align_validation_pairs.csv", index=False)

    print()
    t.summarize(df).to_csv(results_path / "summaries" / "local_align_validation_summary.csv", index=False)
    return df



def run_tune(primary_group: str = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads structures from `json_paths`, runs `run_grid()` over a tuning grid,
    ranks them by all available criteria, writes the results to CSV and prints the top combinations.
    """

    t = get_tuner()
    if primary_group is None:
        primary_group = "5S_PK" if "5S_PK" in json_paths else next(iter(json_paths))
    print(f"Tuning against primary_group={primary_group!r}")
    print()

    raw_df, primary_key = t.run_grid(
        match_scores=[2.0, 3.0, 4.0, 5.0, 6.0],
        mismatch_penalties=[0.1, 0.25, 0.5, 1.0, 2.0],
        gap_penalties=[0.5, 0.75, 1.0, 1.5, 2.0],
        diff_thresholds=[0.02, 0.03, 0.05, 0.08, 0.10, 0.15],
        primary_group=primary_group,
        min_length=15,
        min_structural_agreement=0.81
    )

    raw_df.to_csv(results_path / "local_align_param_search_all.csv", index=False)

    sort_col = f"combined_{primary_key}"

    if sort_col not in raw_df.columns:
        print(f"Warning: no pairs found for primary group '{primary_group}'")
        return raw_df, pd.DataFrame(), pd.DataFrame()

    results = t.rank(
        raw_df, sort_col=sort_col,
        rank_by="constrained", max_negative_qualification_rate=0.02
    )
    t.warn_if_flat(results)

    results.to_csv(results_path / "local_align_param_search.csv", index=False)
    print()
    print("Top combinations:")
    print(results.head(10).to_string(index=False))

    all_results = t.rank(raw_df, sort_col=sort_col, rank_by="pareto",
                               max_negative_qualification_rate=0.02)

    all_results.to_csv(results_path / "local_align_param_search_pareto.csv", index=False)
    print()
    print("Pareto results:")
    cols = [
        "match_score", "mismatch_penalty", "gap_penalty", "diff_threshold",
        sort_col, "qualification_rate_negative_macro", "qualification_rate_negative_pooled", "qualification_rate_negative_max"
    ]
    print(all_results[cols].to_string(index=False))
    return raw_df, results, all_results



def run_threshold_sweep() -> pd.DataFrame:
    """
    Sweeps through a range of thresholds to find the optimal settings.
    """

    t = get_tuner()
    df = t.validate()
    out = t.sweep_thresholds(
        df,
        min_lengths=[8, 10, 12, 15, 20],
        min_agreements=[0.5, 0.7, 0.81, 0.9, 1.0]
    )
    out.to_csv(results_path / "local_align_threshold_sweep.csv", index=False)
    print(out.to_string(index=False))
    return out



## EXECUTION - COMMENT TUNE OUT IF YOU ONLY WANT VALIDATION AND THRESHOLD SWEEP (run_tune() is slow)

if __name__ == "__main__":
    run_validate()

    run_tune()

    run_threshold_sweep()