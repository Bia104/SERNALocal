"""
Compares each 16S core structure against a set of reference "avg cores"
sequences, that represent the most common core sequence in various structures.
For the 16S reference specifically, the whole molecule is scored against
it directly. For every other reference, the molecule is instead scanned with
a sliding window the same length as the reference, and each window is
scored separately.
"""

import os
import json
import pandas

from src.main.algorithms.distance_algorithms import serna_local_similarity
from src.main.algorithms.windowed_algorithms import mobile_window_transform


path: str = "results/cores_comp"

# Creates folder.
if not os.path.exists(f"{path}"):
    os.makedirs(f"{path}")
# Clears folder.
filelist = [ f for f in os.listdir(f"{path}")]
for f in filelist:
    os.remove(os.path.join(f"{path}", f))


with open("../../utils/cores/avg_cores.json", "r") as f:
    cores = json.load(f)

with open("../../utils/parsed_structures/16S.core.json", "r") as f:
     cores_16S = json.load(f)


full_results: list[dict[str, float]] = []
divided_results: list[dict[str, list[int] | float]] = []

# Walk every 16S core molecule, and for each one compare it against every
# reference core sequence in `cores`.
for name, molecule in cores_16S.items():
    m = json.loads(molecule) if isinstance(molecule, str) else molecule
    if len(m) == 1:
        continue

    for n, test in cores.items():
        t = json.loads(test) if isinstance(test, str) else test

        match n:

            # The "16S" reference is handled as a single whole-molecule comparison
            case "16S":
                full_results.append({
                    "molecule": m,
                    "test": t,
                    "similarity": serna_local_similarity(m, t).distance / len(t)
                })

            # All other references are handled as a sliding window comparison
            case _:
                divided_results.extend(mobile_window_transform(m, t, min(len(m), len(t)) // 2))

    # Trailing empty dict to represent end of current molecule analysis.
    divided_results.append({})

pandas.DataFrame(full_results).to_csv(f"{path}/full.csv", index=False)
pandas.DataFrame(divided_results).to_csv(f"{path}/divided.csv", index=False)

