import os
import json

import pandas

from main import distance_algorithms, transformer

path = "results/cores_comp"

# Creates folder
if not os.path.exists(f"{path}"):
    os.makedirs(f"{path}")
# Clears folder
filelist = [ f for f in os.listdir(f"{path}")]
for f in filelist:
    os.remove(os.path.join(f"{path}", f))


with open("../utils/cores/avg_cores.json", "r") as f:
    cores = json.load(f)

with open("../utils/parsed_structures/16S.core.json", "r") as f:
     cores_16S = json.load(f)



full_results = []
divided_results = []


for name, molecule in cores_16S.items():
    for n, test in cores.items():
        m = json.loads(molecule)
        t = json.loads(test)

        match n:

            case "16S":
                full_results.append({
                    "molecule": m,
                    "test": t,
                    "similarity_percentage": distance_algorithms.serna_local_similarity(m, t).distance / len(t)
                })

            case _:
                k = 0
                while k < len(m)-len(t):
                    mol = m[k:k+len(t)]
                    transformer.rebase(mol, m[k]-1)

                    divided_results.append({
                        "original": m[k:k+len(t)],
                        "molecule": mol,
                        "test": t,
                        "similarity_percentage": distance_algorithms.serna_local_similarity(mol, t).distance / len(t)
                    })
                    k += 1

        divided_results.append({})


pandas.DataFrame(full_results).to_csv(f"{path}/full.csv", index=False)
pandas.DataFrame(divided_results).to_csv(f"{path}/divided.csv", index=False)

