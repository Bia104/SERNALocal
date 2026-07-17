import os
import random
import pandas as pd

from main.divide_structure import *
from rebase_test import rebase

path = "results/"
structures_path = "../utils/structures/16S"
limit = 20

# Creates folder
if not os.path.exists(f"{path}"):
    os.makedirs(f"{path}")


files = [f for f in os.listdir(structures_path) if f.endswith(".db")]

if len(files) > limit:
    random.seed(0)
    files = random.sample(files, limit)

contents = {}
for f in files:
    with open(os.path.join(structures_path, f), "r") as file:
        contents[f] = file.read().strip()


def read_dotbracket(text: str) -> tuple[str | None, str]:
    seq = None
    struct = None

    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith((">", "#", ";")):
            continue
        if struct is None and any(ch in ".()[]{}<>" for ch in s):
            struct = s
        elif seq is None and s.isalpha():
            seq = s

    if struct is None:
        struct = text.strip()

    return seq, struct


def iterate(structures: dict[str, str]) -> list[dict]:
    rows = []

    for name, text in structures.items():
        _, struct = read_dotbracket(text)

        try:
            original: RNASecondaryStructure = parse_dotbracket(struct)

        except Exception as e:
            rows.append({"name": name, "error": str(e)})
            continue

        n = len(original.get_bonds())

        original_sequence = build_structural_sequence(original)

        # Take the middle part of the structure
        start = n // 4
        end = n - 1 - n // 4
        if end <= start:
            start, end = 0, n - 1

        divided: RNASecondaryStructure = divide_bonds(original, start, end)

        serna_parsing = build_structural_sequence(divided)

        rebase_parsing = rebase(original_sequence, start, end)

        rows.append({
            "name": name,
            "original_db": dotbracket_from_bonds(original),
            "original_structural_sequence": original_sequence,
            "divide_range": (start, end),
            "divided_db": dotbracket_from_bonds(divided),
            "serna_parsing": serna_parsing,
            "rebase_parsing": rebase_parsing,
            "match": serna_parsing == rebase_parsing,
        })

    return rows


rows = iterate(contents)

pd.DataFrame(rows).to_csv(f"{path}16S_rebase_validation.csv", index=False)

n_ok = sum(1 for r in rows if r.get("match"))
print(f"{n_ok}/{len(rows)} structures matched")