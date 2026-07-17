import os
import json
import subprocess
import tempfile

jar_path = "../utils/SERNAlign.jar"

### Transforms .db structures into a List[int]
def transform_db_structures(structures: dict[str, str], results_path: str):
    results: dict[str, str] = {}

    for name,structure in structures.items():
        results[name] = transform_single_db(structure)
        print(f"Processed {name} successfully")

    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)



def transform_db_folder(folder_path: str, results_path: str):
    results: dict[str, str] = {}

    for file_name in os.listdir(folder_path):
        if file_name.endswith(".db"):
            file_path = os.path.join(folder_path, file_name)

            process = subprocess.run(
                ["java", "-jar", jar_path, "-s", file_path],
                capture_output=True,
                text=True
            )

            results[file_name] = process.stdout.strip()

            print(f"Processed {file_name} successfully.")

    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Parsing completed. Results saved in {results_path}")


def transform_single_db(structure: str) -> list[int]:
    with tempfile.NamedTemporaryFile(mode="w", delete=True, suffix=".txt") as f:
        f.write(structure)
        f.flush()

        return subprocess.run([
            "java", "-jar", jar_path, "-s", f.name],
                    capture_output=True,
                    text=True).stdout.strip()



### When 1+ Concatenations are present the sequence is split
def divide(molecule: list[int], x: int) -> list[list[int]]:
    res: list[list[int]] = []

    m = []
    n = min(molecule)

    if n != 1:
        rebase(molecule, n-1)

    n = 1

    for k in range(0, len(molecule)-1):
        m.append(molecule[k])

        if molecule[k+1] == 2 * (x + 1) + 1 or molecule[k+1] < n:
            res.append(m)
            m = []

            if len(res) > 1:
                rebase(res[len(res) - 1], n - 1)

            n = molecule[k+1]

        x += 1

    m.append(molecule[len(molecule)-1])
    res.append(m)

    if len(res) > 1:
        rebase(res[len(res) - 1], n - 1)

    return res


### SUPPORTING METHODS

def rebase(molecule: list[int], n: int):
    for i in range(len(molecule)):
        molecule[i] = molecule[i] - n
        if molecule[i] < 0:
            molecule[i] = 1


def find_lowest_num(molecule: list[int]) -> int:
    lowest = molecule[0]

    for i in molecule[1:]:
        if i < lowest:
            lowest = i

    return lowest