import os
import json
import pandas as pd

from src.main import windowed_algorithms

path = "results/window_comp/"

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

with open("../utils/parsed_structures/5S_CRW2.json", "r") as f:
    CRW2 = json.load(f)

with open("../utils/parsed_structures/5S_PDB_PK.json", "r") as f:
    PDB_PK = json.load(f)



def iterate(items, i: bool):
    results = []

    for name, molecule in items:
        for test in test_sequences:
            mol = json.loads(molecule)

            if i:
                results.extend((windowed_algorithms.mobile_window_transform(test, mol, 3)))
            else:
                results.extend((windowed_algorithms.fixed_window_transform(test, mol, 1)))

    return results



pd.DataFrame(iterate(CRW2.items(), False)).to_csv(f"{path}fixed_CRW.csv", index=False)
pd.DataFrame(iterate(CRW2.items(), True)).to_csv(f"{path}mobile_CRW.csv", index=False)
pd.DataFrame(iterate(PDB_PK.items(), True)).to_csv(f"{path}fixed_PDB.csv", index=False)
pd.DataFrame(iterate(PDB_PK.items(), True)).to_csv(f"{path}mobile_PDB.csv", index=False)

