"""
Scores every 16S structure's local similarity against every 5S sequence
(both PKF and PK variants) on local similarity, writing one CSV per 5S variant.
"""

import os
import json
import pandas

from pathlib import Path

from src.paths import ANALYSIS_DATA_DIR, RESULTS_DIR
from src.main.algorithms.distance_algorithms import serna_local_similarity



path: Path = RESULTS_DIR / "base_algorithm" / "full_sequence_search"
os.makedirs(path, exist_ok=True)



with open(ANALYSIS_DATA_DIR / "16S.json", "r") as f:
    S16 = json.load(f)

with open(ANALYSIS_DATA_DIR / "5S_PKF.json", "r") as f:
    PKF = json.load(f)

with open(ANALYSIS_DATA_DIR / "5S_PK.json", "r") as f:
    PK = json.load(f)



def iterate(i):
    """
    Score every 16S structure in `S16` against every (name, sequence) pair
    in `i` using local similarity and return one result row per pair.
    """

    results: list[dict[str, list[int] | int]] = []

    for _,s in S16.items():
        for _,t in i:
            struct = json.loads(s) if isinstance(s, str) else s
            test = json.loads(t) if isinstance(t, str) else t

            results.append({
                "molecule": struct,
                "test": test,
                "similarity": serna_local_similarity(struct, test).distance / len(test)
            })

    return results



if __name__ == "__main__":
    pandas.DataFrame(iterate(PK.items())).to_csv(path / "5S_PK.csv", index=False)
    pandas.DataFrame(iterate(PKF.items())).to_csv(path / "5S_PKF.csv", index=False)