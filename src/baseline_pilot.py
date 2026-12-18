"""Run a grouped out-of-fold visual baseline on the PaleoRAG pilot."""
import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["ornithopod", "theropod"]
LEVELS = (0, 10, 25, 50, 75)


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_results(name, rows):
    with (ROOT / "results" / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def features(path):
    with Image.open(ROOT / path) as image:
        gray = image.convert("L").resize((16, 16), Image.Resampling.BOX)
        return np.asarray(gray, dtype=np.float64).ravel() / 255


def main():
    variants = read_csv("results/pilot_masking.csv")
    samples = read_csv("data/pilot_manifest.csv")
    # Keep one representative of the suspected duplicate pair FP014 / FP015.
    samples = [s for s in samples if s["id"] != "FP015"]
    lookup = {(r["sample_id"], int(r["target_pct"])): r for r in variants}
    if len(lookup) != len(variants):
        raise ValueError("Duplicate sample/level keys")
    groups = {}
    labels = {}
    vectors = {}
    for s in samples:
        sid = s["id"]
        match = re.search(r"_(20\d{2}[a-z]?)_", Path(s["photo_path"]).name)
        if not match:
            raise ValueError(f"Unknown source series for {sid}")
        groups[sid] = match.group(1)
        labels[sid] = s["class"]
        for level in LEVELS:
            r = lookup[sid, level]
            assert r["label"] == labels[sid]
            vectors[sid, level] = features(r["image_path"])

    predictions = []
    for group in sorted(set(groups.values())):
        train = [sid for sid in groups if groups[sid] != group]
        test = [sid for sid in groups if groups[sid] == group]
        assert set(labels[sid] for sid in train) == set(LABELS)
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=1, class_weight="balanced", solver="liblinear", random_state=0))
        model.fit([vectors[sid, 0] for sid in train], [labels[sid] for sid in train])
        for level in LEVELS:
            guessed = model.predict([vectors[sid, level] for sid in test])
            for sid, guess in zip(test, guessed):
                predictions.append(dict(sample_id=sid, held_out_series=group, n_train=len(train),
                                        target_pct=level, true=labels[sid], predicted=guess))
    metrics = []
    for level in LEVELS:
        rows = [r for r in predictions if r["target_pct"] == level]
        assert Counter(r["sample_id"] for r in rows) == Counter(list(groups))
        y = [r["true"] for r in rows]
        pred = [r["predicted"] for r in rows]
        f1 = f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)
        if level == 0:
            reference = f1
        oo, ot, to, tt = confusion_matrix(y, pred, labels=LABELS).ravel()
        metrics.append(dict(target_pct=level, n=len(y), correct=int(oo+tt),
                            accuracy=round(accuracy_score(y, pred), 6), macro_f1=round(f1, 6),
                            drop_vs_clean=round(reference-f1, 6), orn_as_orn=oo, orn_as_ther=ot,
                            ther_as_orn=to, ther_as_ther=tt))
    write_results("pilot_baseline_predictions.csv", predictions)
    write_results("pilot_baseline_metrics.csv", metrics)
    print("Occlusion  Correct  Macro-F1")
    for row in metrics:
        print(f"{row['target_pct']:>8}%  {row['correct']:>2}/{row['n']}    {row['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
