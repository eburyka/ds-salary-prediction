from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "salary_prediction.ipynb"

if __name__ == "__main__":
    if not (ROOT / "data" / "data_boosting.csv").is_file():
        raise SystemExit("Place data_boosting.csv in data/ before running.")
    os.chdir(ROOT)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "2")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    NotebookClient(nb, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(nb, NOTEBOOK)
    print("Done: notebook, results/ and images/ updated.")
