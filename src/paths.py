from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

UTILS_DIR = REPO_ROOT / "utils"
STRUCTURES_DIR = UTILS_DIR / "structures"
CORES_DIR = UTILS_DIR / "cores"

PARSED_DIR = UTILS_DIR / "parsed_structures"
ANALYSIS_DATA_DIR = PARSED_DIR / "analysis"

RESULTS_DIR = REPO_ROOT / "src" / "analysis" / "results"