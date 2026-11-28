"""Validate completeness, no split leakage and every reported classification count."""

import argparse, csv, hashlib, json
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    root = Path(args.results)
    manifest = list(csv.DictReader((root / "manifest.csv").open()))
    by_category = defaultdict(list)
    for row in manifest:
        by_category[row["category"]].append(row)
    checks = {}
    overlaps = []
    for category, items in by_category.items():
        split = {
            s: {r["path"] for r in items if r["split"] == s}
            for s in ["fit", "calibration", "test"]
        }
        assert not split["fit"] & split["calibration"]
        assert not (split["fit"] | split["calibration"]) & split["test"]
        hash_split = defaultdict(set)
        for r in items:
            hash_split[r["sha256"]].add(r["split"])
        for h, s in hash_split.items():
            if len(s) > 1:
                overlaps.append(
                    {"category": category, "sha256": h, "splits": sorted(s)}
                )
        checks[category] = {s: len(v) for s, v in split.items()}
    assert not overlaps, f"Duplicate image content across splits: {overlaps}"
    metrics = list(csv.DictReader((root / "metrics.csv").open()))
    assert len(metrics) == 3 * len(by_category)
    for row in metrics:
        dest = root / row["experiment"] / row["category"]
        pred = list(csv.DictReader((dest / "predictions.csv").open()))
        assert len(pred) == int(row["test_images"])
        assert {r["path"] for r in pred} == {
            r["path"] for r in by_category[row["category"]] if r["split"] == "test"
        }
        counts = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
        for p in pred:
            gt = int(p["label"])
            pr = int(p["predicted"])
            assert pr == int(float(p["score"]) > float(row["image_threshold"]))
            counts[
                {(0, 0): "tn", (0, 1): "fp", (1, 0): "fn", (1, 1): "tp"}[gt, pr]
            ] += 1
        assert all(v == int(row[k]) for k, v in counts.items())
        assert all(
            0 <= float(row[k]) <= 1
            for k in ["image_auroc", "pixel_auroc", "image_f1", "pixel_dice"]
        )
        splits = json.loads((dest / "split.json").read_text())
        assert set(splits["fit"]) <= set(
            r["path"] for r in by_category[row["category"]] if r["split"] == "fit"
        )
        assert set(splits["calibration"]) == set(
            r["path"]
            for r in by_category[row["category"]]
            if r["split"] == "calibration"
        )
    result = {
        "passed": True,
        "images": len(manifest),
        "categories": len(by_category),
        "experiments": len(metrics),
        "cross_split_duplicate_hashes": overlaps,
        "splits": checks,
    }
    (root / "audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
