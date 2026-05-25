import os

from src.main import transformer

# Paths
jar_path = "../utils/SERNAlign.jar"
folder_path = "../utils/"
results_path = "../utils/parsed_structures/"

mol1 = "5S_CRW2"
mol2 = "5S_PDB_PK"


def parse():
    if not os.path.exists(results_path):
        os.makedirs(results_path)

    if not os.path.exists(f"{results_path}{mol1}"):
        transformer.transform_db(jar_path, f"{folder_path}{mol1}", f"{results_path}{mol1}")

    if not os.path.exists(f"{results_path}{mol2}"):
        transformer.transform_db(jar_path, f"{folder_path}{mol2}", f"{results_path}{mol2}")




if __name__ == "__main__":
    parse()