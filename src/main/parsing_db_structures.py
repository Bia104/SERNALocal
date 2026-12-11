"""
Parses .db structures or folders into SERNA structural sequences, also generates core
files from them.
"""

import json
import os

from collections import Counter
from pathlib import Path

from src.paths import UTILS_DIR, PARSED_DIR
from src.main.serna_porting.structural_sequence import (RNASecondaryStructure, parse_connection_table,
                                                        parse_dotbracket, build_structural_sequence)


analysis: bool = False

# Paths
folder_path: Path = UTILS_DIR
results_path: Path = PARSED_DIR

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
    Generates or updates `{results_path}/{mol}.json` it via `transform_db_folder()`,
    parsing all the `mol` folder into SERNA notation.
    """

    if not os.path.exists(results_path):
        os.makedirs(results_path)

    transform_db_folder(folder_path / "structures" / mol, mol)



def parse_cores(mol: str = struct_name[0]) -> None:
    """
    Compute all of `mol`'s core structures and saves them.
    Also find its average core structure and record it in the shared `avg_cores.json`, keyed by `mol`.
    A no-op if `mol` is already present in that file.
    """

    path: Path = folder_path / "cores"
    json_path: Path = path / "avg_cores.json"

    avg: list[int] = find_average_core(path, mol)

    if os.path.exists(json_path):
        with open(json_path, "r") as file:
            data: dict[str, list[int]] = json.load(file)

    else:
        data: dict[str, list[int]] = {}

    if mol not in data:

        if not avg:
            print(f"Could not find average core for {mol}, skipping")
            return

        data[mol] = avg
        with open(json_path, "w") as file:
            json.dump(data, file, indent=4)



### SUPPORTING METHODS

def transform_db_folder(parse_path: Path, mol: str) -> None:
    """
    Parse every .db file in `parse_path` into an RNASecondaryStructure and
    write each one's structural sequence out on a collective `<mol>.json` in
    `results_path`. If `analysis` is True, parse into the `results_path/analysis`
    folder instead.
    """

    structures: dict[str, list[str]] = {}
    ext: list[str] = []

    for f in os.listdir(parse_path):
        ext.append(f.split(".")[-1])

        try:
            filepath: Path = parse_path / f

            with open(filepath, "r") as file:
                content: list[str] = file.read().strip().splitlines()
                structures[f] = content

        except Exception as e:
            print(f"Error processing {f}: {e}")

    if len(structures) > 0:
        transform_db_structures(structures, mol, ext)


def transform_db_structures(structures: dict[str, list[str]], mol: str, ext: list[str]) -> None:
    """
    Parse a list of raw structures string into a list of structural sequences
    and saves them in `results_path/<mol>.json`. If `analysis` is True, parse
    into the `results_path/analysis/<mol>.json` file instead.
    """

    analyzed_path: Path = results_path / f"{mol}.json" if not analysis else results_path / "analysis" / f"{mol}.json"

    results: dict[str, list[int]] = json.load(open(analyzed_path)) if os.path.exists(analyzed_path) else {}

    for e, (name, structure) in enumerate(structures.items()):

        if name in results:
            print(f"Skipping {name}, already processed")
            continue

        results[name] = transform_single(structure, ext[e])
        print(f"Processed {name} successfully")

    with open(analyzed_path, "w") as f:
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




def find_average_core(path: Path, mol: str) -> list[int]:
    """
    Find the average core structure of `mol` and return it as a structural sequence.
    Also parses all of `mol`'s core structures and saves them in `results_path/<mol>.core.json`.
    """

    structures: dict[str, list[str]] = {}

    for f in os.listdir(path / mol):

        try:
            filepath: Path = path / mol / f

            with open(filepath, "r") as file:
                content: list[str] = file.read().strip().splitlines()
                structures[f] = content

        except Exception as e:
            print(f"Error processing {f}: {e}")

    if not structures:
        print(f"No core structures found for {mol}")
        return []

    avg: str = Counter(lines[-1] for lines in structures.values()).most_common(1)[0][0]

    transform_db_structures(structures, f"{mol}.core", ["db"] * len(structures))

    return transform_single([avg], ".db")



# Toggle Analysis Flag and Main

def toggle_analysis() -> None:
    """
    Toggle the `analysis` flag, which controls whether to parse in the `analysis` folder or not.
    """

    global analysis

    analysis = not analysis
    print("Analysis mode is now", "ON" if analysis else "OFF")


def _ensure_structure_folders() -> None:
    structure_types = ("16S", "16S_Bio", "23S", "5S_PK", "5S_PKF")

    for folder in ("structures", "cores"):
        for structure_type in structure_types:
            os.makedirs(folder_path / folder / structure_type, exist_ok=True)



if __name__ == "__main__":
    _ensure_structure_folders()