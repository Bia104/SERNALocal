"""
Runs all three distance algorithms (edit, local, and global) from `distance_algorithms.py`
against two sets of parsed 5S RNA structures (pseudoknotted `PK` and pseudoknot-free `PKF`)
either full or divided in sub-sequences, each compared against a fixed list of short test sequences.
"""

import json
import os
import pandas as pd

from src.main.algorithms.distance_algorithms import serna_edit_distance, serna_local_similarity, serna_global_similarity
from src.main.serna_porting.structural_rebase import rebase


path: str = "results/alg_comp/"

# Creates folder.
if not os.path.exists(f"{path}"):
    os.makedirs(f"{path}")
# Clears folder.
filelist = [ f for f in os.listdir(f"{path}")]
for f in filelist:
    os.remove(os.path.join(f"{path}", f))


# Comparing the sequences below with 5S sequences.
test_sequences: list[list[int]] = [
    [1, 1, 1, 1, 1],
    [1, 2, 1, 1, 1],
    [1, 3, 5, 1, 8]
]


with open("../../utils/parsed_structures/5S_PKF.json", "r") as f:
    PKF = json.load(f)

with open("../../utils/parsed_structures/5S_PK.json", "r") as f:
    PK = json.load(f)



def compare(structure: list[int], results: list[dict[str, list[int] | float]]) -> None:
    """
    Score `structure` against every sequence in `test_sequences` with all
    three algorithms, appending one result row per test sequence to
    `results`.
    """

    for test in test_sequences:
        edit_result = serna_edit_distance(
            structure,
            test
        )

        local_result = serna_local_similarity(
            structure,
            test
        )

        global_result = serna_global_similarity(
            structure,
            test
        )

        results.append({
            "reference_sequence": structure,
            "test_sequence": test,
            "edit_distance": edit_result.distance,
            "local_similarity": local_result.distance,
            "global_similarity": global_result.distance
        })


def iteration(i, sub: bool) -> list[dict[str, list[int] | float]]:
    """
    Run `compare` over every (name, sequence) pair in `items`.
    If `sub` is True, each sequence is first split into subsequences
    and rebased via `rebase_test.rebase()` and each subsequence is compared
    separately; otherwise the whole sequence is compared as one unit.
    """

    results: list[dict[str, list[int] | float]] = []

    for sequence_name, sequence_str in i:
        sequence: list[int] = json.loads(sequence_str) if isinstance(sequence_str, str) else sequence_str

        if sub:
            # Create subsequences of 10 items each (or fewer).
            subsequences: list[list[int]] = [
                rebase(sequence, start, min(start + 10, len(sequence) - 1))
                for start in range(0, len(sequence), 10)
            ]

            for subsequence in subsequences:
                compare(subsequence, results)

        else:
            compare(sequence, results)

        # Trailing empty dict to represent end of current molecule analysis.
        results.append({})

    return results



pd.DataFrame(iteration(PKF.items(), False)).to_csv(f"{path}PKF_full.csv", index=False)
pd.DataFrame(iteration(PKF.items(), True)).to_csv(f"{path}PKF_divided.csv", index=False)

pd.DataFrame(iteration(PK.items(), False)).to_csv(f"{path}PK_full.csv", index=False)
pd.DataFrame(iteration(PK.items(), True)).to_csv(f"{path}PK_divided.csv", index=False)