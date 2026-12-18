"""Generate the FP002 masking check from the downloaded pilot data."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
with (root / "data/pilot_manifest.csv").open(encoding="utf-8") as stream:
    row = next(item for item in csv.DictReader(stream) if item["id"] == "FP002")
raw = root / "data/raw/marques_pilot"
with Image.open(raw / row["mask_path"]) as image:
    mask = np.array(image.convert("L")) >= 128
with Image.open(raw / row["photo_path"]) as image:
    photo = np.array(image.convert("RGB").resize(mask.shape[::-1], Image.Resampling.BILINEAR))

# Cover a contiguous region from the top. Count only its overlap with the footprint.
area = int(mask.sum())
target = round(area / 4)
ys, xs = np.nonzero(mask)
y, x = ys[target - 1], xs[target - 1]
cover = np.zeros_like(mask)
cover[:y] = True
cover[y, :x + 1] = True
damaged = photo.copy()
damaged[cover] = 128
hidden = int((cover & mask).sum())
assert hidden == target
report = dict(sample=row["id"], footprint_pixels=area, hidden_pixels=hidden,
              image_pixels=int(mask.size), covered_image_pixels=int(cover.sum()),
              hidden_footprint_percent=100 * hidden / area)

fig, axes = plt.subplots(1, 4, figsize=(12, 4.1))
for ax, data, title in zip(axes, [photo, mask, photo, damaged],
                          ["Фотография", "Маска следа", "Проверка контура", "Скрытая верхняя часть"]):
    ax.imshow(data, cmap="gray", interpolation="nearest")
    ax.set_title(title, fontsize=12)
    ax.axis("off")
axes[2].contour(mask.astype(int), levels=[0.5], colors=["#ff4455"], linewidths=1)
fig.suptitle("FP002  |  Проверка маскирования следа", fontsize=17)
fig.text(.5, .13, f"Скрыто {hidden} из {area} пикселей маски ({100*hidden/area:.3f} %).",
         ha="center", fontsize=12)
fig.text(.5, .055, "Изображения: Marques et al., ML4Paleontology / Castanera et al. (2020a), ICNO.03. Адаптация: PaleoRAG.",
         ha="center", fontsize=9)
fig.subplots_adjust(left=.01, right=.99, top=.84, bottom=.22, wspace=.06)
out = root / "results"
out.mkdir(exist_ok=True)
fig.savefig(out / "FP002_masking.png", dpi=160)
plt.close(fig)
(out / "FP002_masking.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report))
