"""Generate paired top occlusions on the normalized pilot grid."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/marques_pilot"
OUT = ROOT / "data/processed/masked_pilot"
LEVELS = (0, 10, 25, 50, 75)


def process(sample):
    with Image.open(RAW / sample["mask_path"]) as image:
        mask = np.array(image.convert("L")) >= 128
    with Image.open(RAW / sample["photo_path"]) as image:
        photo = np.array(image.convert("RGB").resize(mask.shape[::-1], Image.Resampling.BILINEAR))
    positions = np.flatnonzero(mask)
    area = len(positions)
    if not area:
        raise ValueError(f"Empty mask: {sample['id']}")
    for level in LEVELS:
        count = round(area * level / 100)
        stop = int(positions[count - 1]) + 1 if count else 0
        hidden = int(mask.ravel()[:stop].sum())
        if hidden != count:
            raise ValueError(f"Mask area mismatch for {sample['id']}, {level}%")
        output = photo.copy()
        output.reshape(-1, 3)[:stop] = 128
        path = OUT / f"{sample['id']}_p{level:02d}.png"
        Image.fromarray(output).save(path)
        yield dict(sample_id=sample["id"], label=sample["class"], target_pct=level,
                   footprint_px=area, hidden_footprint_px=hidden, actual_pct=round(100*hidden/area, 6),
                   covered_frame_pct=round(100*stop/mask.size, 6), review=sample["review"],
                   image_path=path.relative_to(ROOT).as_posix())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "data/pilot_manifest.csv").open(newline="", encoding="utf-8") as file:
        samples = list(csv.DictReader(file))
    rows = [row for sample in samples for row in process(sample)]
    report = ROOT / "results/pilot_masking.csv"
    report.parent.mkdir(exist_ok=True)
    with report.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    error = max(abs(row["actual_pct"] - row["target_pct"]) for row in rows)
    print(f"{len(samples)} samples, {len(rows)} variants. Max error: {error:.6f} percentage points.")


if __name__ == "__main__":
    main()
