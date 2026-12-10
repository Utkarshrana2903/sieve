import zipfile
from pathlib import Path
import requests

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
ZIP_PATH = RAW_DIR / "ml-1m.zip"
EXTRACT_DIR = RAW_DIR / "ml-1m"


def download_ml1m() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if (EXTRACT_DIR / "ratings.dat").exists():
        print(f"[skip] MovieLens 1M already exists at {EXTRACT_DIR}")
        return

    print(f"[download] Fetching {ML1M_URL} ...")
    resp = requests.get(ML1M_URL, stream=True, timeout=60)
    resp.raise_for_status()

    with open(ZIP_PATH, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 64):
            if chunk:
                f.write(chunk)

    print(f"[extract] Unzipping into {RAW_DIR} ...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(RAW_DIR)

    ZIP_PATH.unlink()  # Clean up zip archive after extraction
    print(f"[done] Extracted files: {[p.name for p in EXTRACT_DIR.iterdir()]}")


if __name__ == "__main__":
    download_ml1m()