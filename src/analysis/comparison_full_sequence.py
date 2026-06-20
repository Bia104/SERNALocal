import os
import json
import pandas

from main import distance_algorithms, transformer

path = "results"

# Creates folder
if not os.path.exists(f"{path}"):
    os.makedirs(f"{path}")


with open("../utils/parsed_structures/16S.json", "r") as f:
    S16 = json.load(f)

with open("../utils/parsed_structures/5S_PKF.json", "r") as f:
    PKF_5S = json.load(f)

with open("../utils/parsed_structures/5S_PK.json", "r") as f:
    PK_5S = json.load(f)



def iterate(i):
    results: list[dict[str, list[int] | int]] = []

    for _,s in S16.items():
        for _,t in i:
            struct = json.loads(s)
            test = json.loads(t)

            results.append({
                "molecule": struct,
                "test": test,
                "similarity_percentage": distance_algorithms.serna_local_similarity(struct, test).distance / len(test)
            })
    return results



pandas.DataFrame(iterate(PK_5S.items())).to_csv(f"{path}/5S_PK.csv", index=False)
pandas.DataFrame(iterate(PKF_5S.items())).to_csv(f"{path}/5S_PKF.csv", index=False)