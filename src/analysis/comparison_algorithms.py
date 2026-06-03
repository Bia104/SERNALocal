import json
import os
import pandas as pd

from src.main import distance_algorithms, transformer


path = "results/alg_comp/"

# Creates folder
if not os.path.exists(f"{path}"):
    os.makedirs(f"{path}")
# Clears folder
filelist = [ f for f in os.listdir(f"{path}")]
for f in filelist:
    os.remove(os.path.join(f"{path}", f))


# Comparing the sequences below with the 5S_CRW2.json sequences
test_sequences: list[list[int]] = [
    [1, 1, 1, 1, 1],
    [1, 2, 1, 1, 1],
    [1, 3, 5, 1, 8]
]

with open("../utils/parsed_structures/5S_PKF.json", "r") as f:
    CRW2 = json.load(f)

with open("../utils/parsed_structures/5S_PK.json", "r") as f:
    PDB_PK = json.load(f)



def compare(structure: list[int]) -> None:
    for test in test_sequences:
        edit_result = distance_algorithms.serna_edit_distance(
            structure,
            test
        )

        local_result = distance_algorithms.serna_local_similarity(
            structure,
            test
        )

        global_result = distance_algorithms.serna_global_similarity(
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


def iteration(i, sub: bool) -> pd.DataFrame:
    for sequence_name, sequence_str in i:
        sequence = json.loads(sequence_str)

        if sub:
            subsequences = transformer.divide(sequence, 0)

            for subsequence in subsequences:
                compare(subsequence)

        else:
            compare(sequence)

    return pd.DataFrame(results)



results = []
iteration(CRW2.items(), False).to_csv(f"{path}crw_alg_comp.csv", index=False)

results = []
iteration(PDB_PK.items(), False).to_csv(f"{path}db_alg_comp.csv", index=False)

results = []
iteration(CRW2.items(), True).to_csv(f"{path}crw_divided_alg_comp.csv", index=False)

results = []
iteration(PDB_PK.items(), True).to_csv(f"{path}pdb_divided_alg_comp.csv", index=False)
