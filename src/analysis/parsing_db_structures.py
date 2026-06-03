import json
import os

from collections import Counter
from src.main import transformer

# Paths
folder_path: str = "../utils"
results_path: str = "../utils/parsed_structures"

struct_name: list[str] = [
    "5S_PKF",
    "5S_PK",
    "16S"
]


def parse(mol: str = struct_name[0]):
    if not os.path.exists(results_path):
        os.makedirs(results_path)

    if not os.path.exists(f"{results_path}/{mol}.json"):
        transformer.transform_db_folder(f"{folder_path}/structures/{mol}", f"{results_path}/{mol}.json")


def parse_cores(mol: str = struct_name[2]):
    path = f"{folder_path}/cores"
    json_path = f"{path}/avg_cores.json"

    avg = find_average_core(path, mol)

    if os.path.exists(json_path):
        with open(json_path, "r") as file:
            data = json.load(file)
    else:
        data = {}

    if mol not in data:
        data[mol] = avg

        with open(json_path, "w") as file:
            json.dump(data, file, indent=4)



### SUPPORTING METHODS

def find_average_core(path: str, mol: str) -> list[int]:
    structures: dict[str, str] = {}

    for f in os.listdir(f"{path}/{mol}"):

        if f.endswith(".txt"):
            filepath = os.path.join(f"{path}/{mol}", f)

            with open(filepath, "r") as file:
                content = file.read().strip()
                structures[f] = content

    avg = Counter(structures.items()).most_common(1)[0][0]
    transformer.transform_db_structures(structures, f"{results_path}/{mol}.core.json")
    return transformer.transform_single_db(avg[1])