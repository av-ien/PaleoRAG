"""Evaluate saved PaleoRAG predictions against pilot labels."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODES = ("none", "text", "multimodal")
LEVELS = (0, 10, 25, 50, 75)
CLASSES = ("ornithopod", "theropod")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def main():
    labels = {
        row["id"]: row["class"]
        for row in read_csv(ROOT / "data/pilot_manifest.csv")
    }
    cases = {
        (row["query"], int(row["target_pct"]))
        for row in read_csv(RESULTS / "pilot_neighbors.csv")
    }
    samples = sorted({sample for sample, _ in cases})
    if len(samples) != 17 or cases != {
        (sample, level) for sample in samples for level in LEVELS
    }:
        raise ValueError("Expected 17 footprints at each of the five levels.")

    predictions = {}
    for sample, level in sorted(cases):
        path = RESULTS / f"rag_{sample}_p{level:02d}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["sample"] != sample or data["level"] != level:
            raise ValueError(f"Incorrect sample or level in {path.name}")
        if labels[sample] not in CLASSES:
            raise ValueError(f"Unknown reference label for {sample}")
        for mode in MODES:
            label = data["answers"][mode]["answer"]["label"]
            if label not in CLASSES:
                raise ValueError(f"Unknown prediction in {path.name}: {mode}")
            predictions[sample, level, mode] = label

    rows = []
    print(f"Checked {len(cases)} queries and {len(predictions)} predictions.\n")
    print("Mask  Mode         Macro-F1   Correct   Ornithopod   Theropod")
    for level in LEVELS:
        for mode in MODES:
            pairs = [(labels[s], predictions[s, level, mode]) for s in samples]
            class_scores = {}
            correct_by_class = {}
            for label in CLASSES:
                tp = sum(y == p == label for y, p in pairs)
                actual = sum(y == label for y, _ in pairs)
                predicted = sum(p == label for _, p in pairs)
                class_scores[label] = 2 * tp / (actual + predicted)
                correct_by_class[label] = f"{tp}/{actual}"

            macro_f1 = sum(class_scores.values()) / len(CLASSES)
            correct = sum(y == p for y, p in pairs)
            orn = correct_by_class["ornithopod"]
            ther = correct_by_class["theropod"]
            rows.append({
                "target_pct": level, "mode": mode, "n": len(pairs),
                "correct": correct, "accuracy": correct / len(pairs),
                "macro_f1": macro_f1, "ornithopod_correct": orn,
                "theropod_correct": ther,
            })
            print(f"{level:>3}%  {mode:<12} {macro_f1:>8.3f}   "
                  f"{correct:>2}/{len(pairs)}     {orn:>7}     {ther:>7}")

    path = RESULTS / "rag_metrics.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
