"""
Runs both windowing strategies (fixed and mobile) over two sets of parsed
5S RNA structures (pseudoknotted `PK` and pseudoknot-free `PKF`),
comparing each molecule against a fixed list of short test sequences,
and writes one CSV per (structure set, strategy).
"""

import os
import json
import time

import pandas as pd

from pathlib import Path

from src.paths import RESULTS_DIR, ANALYSIS_DATA_DIR
from src.main.algorithms.windowed_algorithms import fixed_window_transform, mobile_window_transform


path: Path = RESULTS_DIR / "windowed" / "base_comparison"
os.makedirs(path, exist_ok=True)


with open(ANALYSIS_DATA_DIR / "5S_PKF.json", "r") as f:
    PKF = json.load(f)

with open(ANALYSIS_DATA_DIR / "5S_PK.json", "r") as f:
    PK = json.load(f)


# Comparing the sequences below with 5S sequences
test_sequences: list[list[int]] = [
    [1, 1, 1, 1, 1],
    [1, 2, 1, 1, 1],
    [1, 3, 5, 1, 8]
]



def iterate(items, mobile: bool):
    """
    Run every test sequence in `test_sequences` against every molecule in
    `items` (an iterable of (name, molecule) pairs), using the mobile
    window transform if `mobile` is True and the fixed window
    transform otherwise.

    Returns one identified row per evaluated window, without blank dividers.
    """

    results: list[dict[str, list[int] | float]] = []

    for name, molecule in items:
        for test in test_sequences:
            mol: list[int] = json.loads(molecule) if isinstance(molecule, str) else molecule

            t0 = time.perf_counter()
            if mobile:
                res: list[dict[str, list[int] | int]] = mobile_window_transform(mol, test, 3)

            else:
                res: list[dict[str, list[int] | int]] = fixed_window_transform(mol, test, 1)

            elapsed = time.perf_counter()-t0
            step = 3 if mobile else min(len(mol),len(test))+1
            for i, window in enumerate(res):
                start=i*step
                results.append(dict(window,molecule_id=name,query_json=json.dumps(test),
                                    window_start=start,window_end=start+len(window['molecule'])-1,
                                    n_windows=len(res),search_runtime_s=elapsed,
                                    query_length_capacity=min(len(window['molecule']),len(test))/len(test)))

    return results



if __name__ == "__main__":
    pd.DataFrame(iterate(PKF.items(), False)).to_csv(path / "PKF_fixed.csv", index=False)
    pd.DataFrame(iterate(PKF.items(), True)).to_csv(path / "PKF_mobile.csv", index=False)

    pd.DataFrame(iterate(PK.items(), False)).to_csv(path / "PK_fixed.csv", index=False)
    pd.DataFrame(iterate(PK.items(), True)).to_csv(path / "PK_mobile.csv", index=False)