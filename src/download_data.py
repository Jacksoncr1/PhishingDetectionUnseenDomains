"""Download the frozen PhiUSIIL CSV from UCI and prepare the local Phase 1 input."""

import argparse
import hashlib
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile, is_zipfile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
UCI_ARCHIVE = "https://archive.ics.uci.edu/static/public/967/phiusiil%2Bphishing%2Burl%2Bdataset.zip"
UCI_FILENAME = "PhiUSIIL_Phishing_URL_Dataset.csv"
UCI_SHA256 = "a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6"
RAW_SHA256 = "cd7d4168c992fb78157b79a5a8df5efaacd53371b880e440fb7f54c228e13413"


def verify_file(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path.name} differs from the PhiUSIIL version used in this project (SHA-256 mismatch).")


def extract_source(source, destination):
    if is_zipfile(source):
        with ZipFile(source) as archive:
            matches = [entry for entry in archive.infolist()
                       if not entry.is_dir() and PurePosixPath(entry.filename).name == UCI_FILENAME]
            if len(matches) != 1:
                raise ValueError(f"The UCI archive must contain exactly one {UCI_FILENAME}.")
            with archive.open(matches[0]) as csv, destination.open("wb") as output:
                shutil.copyfileobj(csv, output)
    else:
        shutil.copyfile(source, destination)
    verify_file(destination, UCI_SHA256)


def prepare_data(data_dir=ROOT / "data", source=None):
    official = data_dir / UCI_FILENAME
    raw = data_dir / "raw" / "phiusiil.csv"
    if official.exists():
        verify_file(official, UCI_SHA256)
    if raw.exists():
        verify_file(raw, RAW_SHA256)
    if official.exists() and raw.exists():
        return official, raw

    data_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data_dir, prefix=".phiusiil-") as temporary:
        staging = Path(temporary)
        csv = official
        if not official.exists():
            if source is None:
                source = staging / "uci.zip"
                print("Downloading PhiUSIIL from the UCI Machine Learning Repository.", flush=True)
                with urlopen(UCI_ARCHIVE, timeout=60) as download, source.open("wb") as output:
                    shutil.copyfileobj(download, output)
            csv = staging / UCI_FILENAME
            extract_source(source, csv)

        if not raw.exists():
            staged_raw = staging / raw.name
            data = pd.read_csv(csv, low_memory=False)
            labels = data.pop("label")
            data = data.drop(columns="FILENAME")
            data["is_phishing"] = labels.eq(0).astype(int)
            data.to_csv(staged_raw, index=False, lineterminator="\r\n", encoding="utf-8")
            verify_file(staged_raw, RAW_SHA256)
            raw.parent.mkdir(parents=True, exist_ok=True)
            staged_raw.rename(raw)

        if csv != official:
            csv.rename(official)
    return official, raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Path to the official UCI ZIP or CSV for offline setup.")
    arguments = parser.parse_args()
    try:
        official, raw = prepare_data(source=arguments.source)
    except (OSError, ValueError, BadZipFile) as error:
        raise SystemExit(f"Could not prepare PhiUSIIL: {error}") from error
    print(f"Verified official data at {official}")
    print(f"Verified preprocessor input at {raw}")
