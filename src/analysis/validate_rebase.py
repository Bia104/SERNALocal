"""
Cross-validates two independent ways of getting the structural sequence
of a sub-range of a structure, across a random sample of real 16S .db
files:

1. `divide_bonds()` + `build_structural_sequence()`: slice the bond list
   directly and re-derive the structural sequence from scratch.
2. `rebase()`: build the structural sequence for the FULL structure once,
   then rebase just the [start, end] slice of it.

If both paths were implemented correctly, they should always agree.
"""

import os
import random
import pandas as pd

from src.paths import STRUCTURES_DIR, RESULTS_DIR
from src.main.serna_porting.divide_structure import RNASecondaryStructure, divide_bonds, parse_dotbracket, dotbracket_from_bonds, build_structural_sequence
from src.main.serna_porting.structural_rebase import rebase


path = RESULTS_DIR
os.makedirs(path, exist_ok=True)


structures_path = STRUCTURES_DIR / "16S"
limit = 20


files = [f for f in os.listdir(structures_path) if f.endswith(".db")]

if len(files) > limit:
    random.seed(0)
    files = random.sample(files, limit)

contents = {}
for f in files:
    with open(os.path.join(structures_path, f), "r") as file:
        contents[f] = file.read().strip()


def read_dotbracket(text: str) -> tuple[str | None, str]:
    """
    Pull the sequence and dot-bracket lines out of a raw .db file's text,
    skipping blank lines and FASTA-style comment/header lines (">", "#",
    ";"). The sequence line is identified as the first all-alphabetic
    line seen; the structure line as the first line containing any
    recognized pairing/unpaired symbol.

    Falls back to treating the whole text as the structure if no
    dedicated structure line was found.
    """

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
    """
    For every (name, raw file text) pair in `structures`: parse the
    structure, take its middle half by bond count, compute that
    sub-range's structural sequence both via `divide_bonds()` +
    `build_structural_sequence()` and via `rebase()` on the full sequence,
    and record whether they match.
    Any failure along the way is captured as an "error" row instead of
    stopping the whole run.
    """

    rows = []

    for name, text in structures.items():
        _, struct = read_dotbracket(text)

        try:
            original: RNASecondaryStructure = parse_dotbracket(struct)

            n = len(original.bonds)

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
                "match": serna_parsing == rebase_parsing
            })

        except Exception as e:
            rows.append({"name": name, "error": str(e)})

    return rows



if __name__ == "__main__":
    computed_rows = iterate(contents)
    pd.DataFrame(computed_rows).to_csv(RESULTS_DIR / "16S_rebase_validation.csv", index=False)

    n_ok = sum(1 for r in computed_rows if r.get("match"))
    print(f"{n_ok}/{len(computed_rows)} structures matched.")