"""Plot saved pilot metrics with one RAG line when the three modes coincide."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


rag = read("rag_metrics.csv")
baseline = read("pilot_baseline_metrics.csv")
levels = [0, 10, 25, 50, 75]
modes = ("none", "text", "multimodal")
scores = {(row["mode"], int(row["target_pct"])): float(row["macro_f1"]) for row in rag}
series = {mode: [scores[mode, level] for level in levels] for mode in modes}
base = {int(row["target_pct"]): float(row["macro_f1"]) for row in baseline}
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
labels = {"none": "Без поиска", "text": "Поиск по текстам", "multimodal": "Поиск по текстам и фото"}
if all(series[mode] == series["none"] for mode in modes):
    ax.plot(levels, series["none"], "o-", color="#005e69", label="SmolVLM: все три режима")
else:
    for mode in modes:
        ax.plot(levels, series[mode], "o-", label=labels[mode])
ax.plot(levels, [base[level] for level in levels], "s--",
        color="#9b4a12", label="Логистическая регрессия")
ax.set(title="Классификация следов при маскировании", xlabel="Скрытая площадь следа, %",
       ylabel="Macro-F1", xticks=levels, ylim=(0, 1))
ax.grid(axis="y", alpha=.25)
ax.legend(loc="upper right", frameon=False)
out = RESULTS / "pilot_quality.png"
fig.savefig(out, dpi=180)
print(out.relative_to(RESULTS.parent))
