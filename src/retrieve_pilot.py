"""Rank clean reference photos from other source series by image similarity."""
from math import comb
from pathlib import Path
import re
import numpy as np
from baseline_pilot import LEVELS, features, read_csv, write_results


def descriptor(path):
    vector = features(path)
    vector -= vector.mean()
    return vector / max(np.linalg.norm(vector), 1e-12)


def main():
    samples = {s["id"]: s for s in read_csv("data/pilot_manifest.csv") if s["id"] != "FP015"}
    series = {i: re.search(r"_(20\d{2}[a-z]?)_", Path(s["photo_path"]).name).group(1)
              for i, s in samples.items()}
    desc = {(r["sample_id"], int(r["target_pct"])): descriptor(r["image_path"])
            for r in read_csv("results/pilot_masking.csv") if r["sample_id"] in samples}
    neighbors, metrics = [], []
    for level in LEVELS:
        hits, chance, top1 = [], [], []
        for sid, sample in samples.items():
            pool = [i for i in samples if series[i] != series[sid]]
            label = sample["class"]
            relevant = sum(samples[i]["class"] == label for i in pool)
            chance.append(1 - comb(len(pool)-relevant, 3)/comb(len(pool), 3))
            ranked = sorted(((float(desc[sid, level] @ desc[i, 0]), i) for i in pool),
                            key=lambda pair: (-pair[0], pair[1]))[:3]
            matches = []
            for rank, (similarity, i) in enumerate(ranked, 1):
                matches.append(samples[i]["class"] == label)
                neighbors.append(dict(query=sid, target_pct=level, rank=rank, neighbor=i,
                                      query_series=series[sid], neighbor_series=series[i],
                                      cosine=round(similarity, 8), same_class=int(matches[-1])))
            top1.append(matches[0])
            hits.append(any(matches))
        metrics.append(dict(target_pct=level, n=len(hits), hit1=sum(top1), hit3=sum(hits),
                            hit3_rate=round(np.mean(hits), 6), random_hit3=round(np.mean(chance), 6)))
    write_results("pilot_neighbors.csv", neighbors)
    write_results("pilot_retrieval_metrics.csv", metrics)
    for m in metrics:
        print(f"{m['target_pct']:>2}%: Hit@3 {m['hit3']}/{m['n']}, random {m['random_hit3']:.3f}")


if __name__ == "__main__":
    main()
