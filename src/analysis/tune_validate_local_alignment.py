"""
Loads structural sequences and tunes or validates `local_align()`'s
scoring parameters against them.
"""

import itertools
import json
import pandas as pd

from src.main.alignment.local_alignment import local_align


json_paths = {
            "5S_PKF": "../../utils/parsed_structures/5S_PKF.json",
            "5S_PK": "../../utils/parsed_structures/5S_PK.json",
            "16S": "../../utils/parsed_structures/16S.json",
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

        for group, path in json_paths.items():
            self._load(path, group, limit_per_group)


    def _load(self, json_path: str, group: str, limit_per_group: int):
        with open(json_path) as f:
            data = json.load(f)

        for identifier, sequence in list(data.items())[:limit_per_group]:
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
                "qualifies": qualifies,
                "a_start": result.a_range[0],
                "a_end": result.a_range[1],
                "b_start": result.b_range[0],
                "b_end": result.b_range[1],
                "len_seqA": len(seqA),
                "len_seqB": len(seqB),
            })

        return rows



    def validate(
        self,
        params: dict = None,
        min_length: int = 15,
        min_structural_agreement: float = 0.81,
    ) -> pd.DataFrame:
        """
        Runs `evaluate()` with a single fixed parameter set over every
        pair, and returns the full per-pair results tagged with `role`.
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
        qualifying = df[df["qualifies"]]

        if qualifying.empty:
            print("No pairs qualified.")
            return

        summary = qualifying.groupby("pair_type").agg(
            n_qualifying=("length", "size"),
            avg_length=("length", "mean"),
            avg_agreement=("structural_agreement", "mean"),
        )

        totals = df.groupby("pair_type").size().rename("n_total")

        summary = summary.join(totals)
        summary["qualification_rate"] = (
                summary["n_qualifying"] / summary["n_total"]
        )

        print(summary.to_string())

    @staticmethod
    def compare_roles(df: pd.DataFrame):
        summary = df.groupby("role").agg(
            n=("length", "size"),
            avg_length=("length", "mean"),
            avg_agreement=("structural_agreement", "mean"),
        )

        print(summary.to_string())



    def grid_search(
        self,
        match_scores: list[float],
        mismatch_penalties: list[float],
        gap_penalties: list[float],
        diff_thresholds: list[float],
        primary_group: str,
        min_length: int,
        min_structural_agreement: float,
    ) -> pd.DataFrame:
        """
        Try every combination of the given parameter values. For each
        combination, aggregate SEPARATELY per pair_type, then flatten
        into one row per combination with columns prefixed by pair_type.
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
                    "diff_threshold": dt,
                }
            )

            print(f"[{idx}/{len(combos)}] match={ms} mismatch={mp} "
                  f"gap={gp} threshold={dt} -> {len(evals)} total pairs evaluated")

            row = {
                "match_score": ms, "mismatch_penalty": mp,
                "gap_penalty": gp, "diff_threshold": dt,
            }

            pair_types = sorted(set(e["pair_type"] for e in evals))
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
                    combined = avg_agreement * avg_length

                else:
                    avg_agreement = avg_length = avg_score = combined = 0.0

                row[f"n_pairs_{pt}"] = n_pairs
                row[f"n_qualifying_{pt}"] = n_qualifying
                row[f"qualification_rate_{pt}"] = qualification_rate
                row[f"avg_structural_agreement_{pt}"] = avg_agreement
                row[f"avg_length_{pt}"] = avg_length
                row[f"avg_score_{pt}"] = avg_score
                row[f"combined_{pt}"] = combined

            summary_rows.append(row)

        df = pd.DataFrame(summary_rows)
        sort_col = f"combined_{primary_key}"

        if sort_col in df.columns:
            df = df.sort_values(sort_col, ascending=False)

        else:
            print(f"warning: no pairs found for primary group '{primary_group}'")

        self._warn_if_flat(df)
        return df


    @staticmethod
    def _warn_if_flat(df: pd.DataFrame, rel_tol: float = 0.01):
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





limit = 20
tuner = LocalAlignParamTuner(limit_per_group=limit)



def run_validate() -> None:
    """
    Loads structures from `json_paths`, runs a single fixed-parameter
    `validate()` pass, writes the results to CSV and prints the summary report.
    """

    min_length = 15
    min_structural_agreement = 0.81

    print(f"validating with params={LocalAlignParamTuner.DEFAULT_PARAMS}, "
          f"min_length= {min_length}, "
          f"min_structural_agreement= {min_structural_agreement}")
    print()

    df = tuner.validate(min_length=min_length, min_structural_agreement=min_structural_agreement)
    out_path = "results/local_align_validation_pairs.csv"
    df.to_csv(out_path, index=False)

    print()
    tuner.summarize(df)



def run_tune(primary_group: str = None) -> None:
    """
    Loads structures from `json_paths`, runs `grid_search()` over the
    current tuning grid, writes the results to CSV and prints the top 5 combinations.
    """

    if primary_group is None:
        primary_group = "5S_PK" if "5S_PK" in json_paths else next(iter(json_paths))
    print(f"tuning against primary_group={primary_group!r}")
    print()

    results = tuner.grid_search(
        match_scores=[2.0, 3.0, 4.0],
        mismatch_penalties=[0.5, 1.0, 2.0],
        gap_penalties=[1.0, 1.5, 2.0],
        diff_thresholds=[0.05, 0.10, 0.15],
        primary_group=primary_group,
        min_length=8,
        min_structural_agreement=0.81,
    )

    results.to_csv("results/local_align_param_search.csv", index=False)
    print()
    print("top 5 parameter combinations:")
    print(results.head(5).to_string(index=False))