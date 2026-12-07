"""
Parses .db structures or folders into SERNA structural sequences, also generates core
files from them.
"""

import json
import os

from collections import Counter

from src.main.serna_porting.structural_sequence import (RNASecondaryStructure, parse_connection_table,
                                                        parse_dotbracket, build_structural_sequence)


# Paths
folder_path: str = "../../utils"
results_path: str = "../../utils/parsed_structures"

# Structure Types
struct_name: list[str] = [
    "5S_PKF",
    "5S_PK",
    "16S",
    "16S_Bio",
    "23S"
]



def parse(mol: str = struct_name[0]) -> None:
    """
    Ensure `{results_path}/{mol}.json` exists, generating it via `transform_db_folder()`
    if it doesn't and parses all the `mol` folder in SERNA notation.
    A no-op if the file's already there.
    """

    if not os.path.exists(results_path):
        os.makedirs(results_path)

    if not os.path.exists(f"{results_path}/{mol}.json"):
        transform_db_folder(f"{folder_path}/structures/{mol}", mol)


def parse_cores(mol: str = struct_name[0]) -> None:
    """
    Compute all of `mol`'s core structures and saves them.
    Also find its average core structure and record it in the shared `avg_cores.json`, keyed by `mol`.
    A no-op if `mol` is already present in that file.
    """

    path: str = f"{folder_path}/cores"
    json_path: str = f"{path}/avg_cores.json"

    avg: list[int] = find_average_core(path, mol)

    if os.path.exists(json_path):
        with open(json_path, "r") as file:
            data: dict[str, list[int]] = json.load(file)
    else:
        data: dict[str, list[int]] = {}

    if mol not in data:
        data[mol] = avg

        with open(json_path, "w") as file:
            json.dump(data, file, indent=4)



### SUPPORTING METHODS

def transform_db_folder(parse_path: str, mol: str) -> None:
    """
    Parse every .db file in `parse_path` into an RNASecondaryStructure and
    write each one's structural sequence out on a collective `<mol>.json` in
    `results_path`.
    """

    structures: dict[str, list[str]] = {}
    ext: list[str] = []

    for f in os.listdir(parse_path):

        ext.append(f.split(".")[-1])

        try:
            filepath: str = os.path.join(parse_path, f)

            with open(filepath, "r") as file:
                content: list[str] = file.read().strip().splitlines()
                structures[f] = content

        except Exception as e:
            print(f"Error processing {f}: {e}")

    if len(structures) > 0:
        transform_db_structures(structures, mol, ext)



def find_average_core(path: str, mol: str) -> list[int]:
    """
    Find the average core structure of `mol` and return it as a structural sequence.
    Also parses all of `mol`'s core structures and saves them in `results_path/<mol>.core.json`.
    """

    structures: dict[str, str] = {}

    for f in os.listdir(f"{path}/{mol}"):

        if f.endswith(".txt"):
            filepath: str = os.path.join(f"{path}/{mol}", f)

            with open(filepath, "r") as file:
                content: str = file.read().strip()
                structures[f] = content

    avg: str = Counter(structures.items()).most_common(1)[0][0]
    transform_db_structures(structures, f"{mol}.core", ["db"] * len(structures))
    return transform_single(avg[1], ".db")


def transform_db_structures(structures: dict[str, list[str]], mol: str, ext: list[str]) -> None:
    """
    Parse a list of raw structures string into a list of structural sequences
    and saves them in `results_path/<mol>.json`.
    """

    results: dict[str, str] = {}

    for e, (name, structure) in enumerate(structures.items()):
        results[name] = transform_single(structure, ext[e])
        print(f"Processed {name} successfully")

    with open(f"{results_path}/{mol}.json", "w") as f:
        json.dump(results, f, indent=4)


def transform_single(structure: list[str], e: str) -> list[int]:
    """
    Parse a raw structure string into a structural sequence based on its extension `e`.
    """
    parsed: RNASecondaryStructure

    match e:
        case "db":
            parsed = parse_dotbracket(structure[-1])
        case "ct":
            parsed = parse_connection_table(structure)
        case _:
            raise ValueError(f"Unsupported file extension: {e}")

    return build_structural_sequence(parsed)