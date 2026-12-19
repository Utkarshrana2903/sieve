import hashlib
import shutil
import ssl
import subprocess
import zipfile
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw" / "ml-32m"
ZIP_PATH = ROOT_DIR / "data" / "raw" / "ml-32m.zip"
PART_PATH = ROOT_DIR / "data" / "raw" / "ml-32m.zip.part"
ML32M_URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"

EXPECTED_MD5 = {
    "links.csv": "8f033867bcb4e6be8792b21468b4fa6e",
    "movies.csv": "0df90835c19151f9d819d0822e190797",
    "ratings.csv": "cf12b74f9ad4b94a011f079e26d4270a",
    "tags.csv": "963bf4fa4de6b8901868fddd3eb54567",
}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_extracted(raw_dir: Path) -> bool:
    for fname, expected in EXPECTED_MD5.items():
        fpath = raw_dir / fname
        if not fpath.exists():
            return False
        actual = md5_file(fpath)
        if actual != expected:
            print(f"[checksum mismatch] {fname}: expected {expected}, got {actual}")
            return False
    return True


def _download_with_httpx(dest: Path) -> None:
    headers = {"User-Agent": "Sieve-RecSys/1.0"}
    with httpx.stream("GET", ML32M_URL, headers=headers, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        last_pct = -10
        with open(dest, "wb") as out:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct >= last_pct + 10:
                        print(f"  {pct:3d}% ({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB)")
                        last_pct = pct


def _download_with_system_curl(dest: Path) -> None:
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if not curl_bin:
        raise RuntimeError("System curl not found on PATH.")
    print("[download] Python SSL rejected GroupLens chain; falling back to system curl (OS cert store)...")
    subprocess.run(
        [curl_bin, "-fL", "--progress-bar", "-o", str(dest), ML32M_URL],
        check=True,
    )


def download_ml32m(keep_zip: bool = False) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if verify_extracted(RAW_DIR):
        print(f"[ok] MovieLens 32M already present and MD5-verified at {RAW_DIR}")
        return RAW_DIR

    if not ZIP_PATH.exists():
        print(f"[download] Fetching {ML32M_URL} -> {ZIP_PATH}")
        if PART_PATH.exists():
            PART_PATH.unlink()
        try:
            _download_with_httpx(PART_PATH)
        except (httpx.ConnectError, ssl.SSLCertVerificationError) as exc:
            if "CERTIFICATE_VERIFY_FAILED" in str(exc) or isinstance(exc, ssl.SSLCertVerificationError):
                _download_with_system_curl(PART_PATH)
            else:
                raise
        PART_PATH.replace(ZIP_PATH)

    print(f"[extract] Extracting {ZIP_PATH} -> {RAW_DIR.parent}")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(RAW_DIR.parent)

    print("[verify] Checking MD5 hashes for links.csv, movies.csv, ratings.csv, tags.csv...")
    if not verify_extracted(RAW_DIR):
        raise RuntimeError("MovieLens 32M MD5 verification failed. Delete ml-32m.zip and retry.")

    if not keep_zip and ZIP_PATH.exists():
        ZIP_PATH.unlink()
        print("[cleanup] Removed ml-32m.zip after verification.")

    print(f"[done] Verified MovieLens 32M ready at {RAW_DIR}")
    return RAW_DIR


if __name__ == "__main__":
    download_ml32m()