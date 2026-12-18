"""Download the pinned PaleoRAG demonstration subset. Python 3, standard library."""
import csv
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REVISION = "6dbb4413d3b8206b8bb710e35cb7f93aa94d64b7"
BASE = "https://huggingface.co/spaces/ML4Paleontology/Dinosaur-Track-Classifier/resolve/"


def download(relative, expected):
    target = ROOT / "data" / "raw" / "marques_pilot" / relative
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return
    with urlopen(BASE + REVISION + "/" + quote(relative), timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {relative}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        temp.write(content)
    Path(temp.name).replace(target)


def main():
    with (ROOT / "data" / "pilot_manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for kind in ("photo", "mask"):
            download(row[kind + "_path"], row[kind + "_sha256"])
        print(row["id"], "OK", flush=True)
    print(f"Verified {len(rows)} pairs ({len(rows) * 2} files).")


if __name__ == "__main__":
    main()
