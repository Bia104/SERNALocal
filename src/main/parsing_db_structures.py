"""
Parses .db structures or folders into SERNA structural sequences, also generates core
files from them.
"""

import json
import os

from collections import Counter
from pathlib import Path

from src.paths import UTILS_DIR, PARSED_DIR, ANALYSIS_DATA_DIR, CORES_DIR
from src.main.serna_porting.structural_sequence import (RNASecondaryStructure, parse_connection_table,
                                                        parse_dotbracket, build_structural_sequence)


analysis: bool = False

# Paths
folder_path: Path = UTILS_DIR
results_path: Path = PARSED_DIR
analysis_results_path: Path = ANALYSIS_DATA_DIR
cores_path: Path = CORES_DIR

os.makedirs(analysis_results_path, exist_ok=True)
os.makedirs(cores_path, exist_ok=True)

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

    transform_db_folder(folder_path / "structures" / mol, mol)



def parse_cores(mol: str = struct_name[0]) -> None:
    """
    Compute all of `mol`'s core structures and saves them.
    Also find its average core structure and record it in the shared `avg_cores.json`, keyed by `mol`.
    New core files are parsed on each run. An existing family reference is preserved.
    """
    json_path: Path = cores_path / "avg_cores.json"
    os.makedirs(cores_path / mol, exist_ok=True)

    if os.path.exists(json_path):
        with open(json_path, "r") as file:
            data: dict[str, list[int]] = json.load(file)

    else:
        data: dict[str, list[int]] = {}

    avg: list[int] = find_average_core(cores_path, mol, mol in data)

    if mol not in data:

        if not avg:
            print(f"Could not find average core for {mol}, skipping")
            return

        data[mol] = avg
        with open(json_path, "w") as file:
            json.dump(data, file, indent=4)

    print(f"Average core for {mol} is {data[mol]}")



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

        if not f.endswith((".db", ".ct")):
            continue

        try:
            filepath: Path = parse_path / f

            with open(filepath, "r") as file:
                content: list[str] = file.read().strip().splitlines()

                if content:
                    structures[f] = content
                    ext.append(f.split(".")[-1])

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

    analyzed_path: Path = results_path / f"{mol}.json" if not analysis else analysis_results_path / f"{mol}.json"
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




def find_average_core(path: Path, mol: str, avg_found: bool) -> list[int]:
    """
    Find the average core structure of `mol` and return it as a structural sequence.
    Also parses all of `mol`'s core structures and saves them in `results_path/<mol>.core.json`.
    """

    parsing_structures: dict[str, list[str]] = {}
    avg_structures: list[str] = []

    current_structures_path: Path = results_path / f"{mol}.core.json" if not analysis else analysis_results_path / f"{mol}.core.json"
    current_structures: dict[str, list[int]] = json.load(open(current_structures_path)) if os.path.exists(current_structures_path) else {}

    for f in os.listdir(path / mol):

        try:
            filepath: Path = path / mol / f

            with (open(filepath, "r") as file):
                content: list[str] = file.read().strip().splitlines()

                if content:
                    avg_structures.append(content[-1])

                    if f not in current_structures:
                        parsing_structures[f] = content

        except Exception as e:
            print(f"Error processing {f}: {e}")

    if not avg_structures:
        print(f"No core structures found for {mol}")
        return []

    transform_db_structures(parsing_structures, f"{mol}.core", ["db"] * len(parsing_structures))

    if not avg_found:
        avg: str = Counter(avg_structures).most_common(1)[0][0]
        return transform_single([avg], "db")

    return []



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