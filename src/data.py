import csv, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image

CATEGORIES = "bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper".split()
EXPECTED = {
    "bottle": (209, 83),
    "cable": (224, 150),
    "capsule": (219, 132),
    "carpet": (280, 117),
    "grid": (264, 78),
    "hazelnut": (391, 110),
    "leather": (245, 124),
    "metal_nut": (220, 115),
    "pill": (267, 167),
    "screw": (320, 160),
    "tile": (230, 117),
    "toothbrush": (60, 42),
    "transistor": (213, 100),
    "wood": (247, 79),
    "zipper": (240, 151),
}


def inventory(root, category):
    root = Path(root)
    base = root / category
    train = sorted((base / "train" / "good").glob("*.png"))
    test = sorted((base / "test").glob("*/*.png"))
    if (len(train), len(test)) != EXPECTED[category]:
        raise ValueError(
            f"{category}: incomplete dataset {(len(train),len(test))}; expected {EXPECTED[category]}"
        )
    for p in test:
        if p.parent.name != "good" and not mask_path(p).exists():
            raise FileNotFoundError(mask_path(p))
    return train, test


def mask_path(p):
    return p.parents[2] / "ground_truth" / p.parent.name / (p.stem + "_mask.png")


def masks(paths, size):
    out = []
    for p in paths:
        if p.parent.name == "good":
            out.append(np.zeros((size, size), bool))
        else:
            with Image.open(mask_path(p)) as im:
                out.append(
                    np.asarray(
                        im.convert("L").resize((size, size), Image.Resampling.NEAREST)
                    )
                    > 0
                )
    return np.stack(out)


def split_normals(n, seed=42, fraction=0.2):
    order = np.random.default_rng(seed).permutation(n)
    count = max(2, int(np.ceil(n * fraction)))
    return np.sort(order[count:]), np.sort(order[:count])


def write_manifest(root, categories, path, seed=42, fraction=0.2):
    rows = []
    for category in categories:
        train, test = inventory(root, category)
        fit, cal = split_normals(len(train), seed, fraction)
        fit = set(fit)
        for i, p in enumerate(train):
            rows.append((category, "fit" if i in fit else "calibration", p))
        for p in test:
            rows.append((category, "test", p))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["category", "split", "path", "label", "sha256"])
        for cat, split, p in rows:
            with Image.open(p) as im:
                im.verify()
            w.writerow(
                [
                    cat,
                    split,
                    p.relative_to(root).as_posix(),
                    int(split == "test" and p.parent.name != "good"),
                    hashlib.sha256(p.read_bytes()).hexdigest(),
                ]
            )
    return len(rows)
