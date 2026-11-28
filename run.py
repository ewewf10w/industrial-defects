"""Fit, calibrate and evaluate declared experiments; no test-driven tuning."""

import argparse, csv, json, platform, time
from pathlib import Path
import numpy as np
import torch, torchvision, yaml
from src.data import CATEGORIES, inventory, masks, split_normals, write_manifest
from src.padim import Features, fit_gaussian, anomaly_maps, save_model
from src.metrics import evaluate
from src.visualize import panel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/experiments.yaml")
    p.add_argument("--data", default="data/mvtec_ad")
    p.add_argument("--output", default="results")
    p.add_argument("--models", default="models")
    p.add_argument("--categories", nargs="+", choices=CATEGORIES)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--weights")
    p.add_argument("--wait-for-data", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    cats = a.categories or cfg["categories"]
    cfg["categories"] = cats
    root = Path(a.data)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    models = Path(a.models)
    models.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    (out / "config_used.json").write_text(json.dumps(cfg, indent=2))
    (out / "environment.json").write_text(
        json.dumps(
            {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "numpy": np.__version__,
                "device": "cpu",
                "threads": a.threads,
            },
            indent=2,
        )
    )
    print("Verifying dataset and split manifest...", flush=True)
    if not a.wait_for_data:
        write_manifest(
            root, cats, out / "manifest.csv", cfg["seed"], cfg["calibration_fraction"]
        )
    ext = Features(
        cfg["image_size"],
        cfg["seed"],
        max(e["dimensions"] for e in cfg["experiments"]),
        a.weights,
    )
    rows = []
    for category in cats:
        if a.wait_for_data:
            wait_start = time.monotonic()
            while True:
                try:
                    inventory(root, category)
                    break
                except (ValueError, FileNotFoundError):
                    if time.monotonic() - wait_start > 3600:
                        raise TimeoutError(
                            f"Dataset incomplete for {category} after one hour"
                        )
                    time.sleep(5)
            write_manifest(
                root,
                [category],
                out / "manifests" / f"{category}.csv",
                cfg["seed"],
                cfg["calibration_fraction"],
            )
        tr, te = inventory(root, category)
        fit_idx, cal_idx = split_normals(
            len(tr), cfg["seed"], cfg["calibration_fraction"]
        )
        t = time.perf_counter()
        print(f"{category}: extracting {len(tr)+len(te)} images", flush=True)
        train_emb = ext.extract(tr, cfg["batch_size"])
        test_emb = ext.extract(te, cfg["batch_size"])
        extract_sec = time.perf_counter() - t
        labels = np.array([int(x.parent.name != "good") for x in te])
        truth = masks(te, cfg["image_size"])
        for exp in cfg["experiments"]:
            name = exp["name"]
            dest = out / name / category
            dest.mkdir(parents=True, exist_ok=True)
            d = exp["dimensions"]
            subset = fit_idx
            if exp["fit_fraction"] < 1:
                subset = np.sort(
                    np.random.default_rng(cfg["seed"]).permutation(fit_idx)[
                        : max(2, int(len(fit_idx) * exp["fit_fraction"]))
                    ]
                )
            t = time.perf_counter()
            mean, inv = fit_gaussian(train_emb[subset, :, :d], cfg["regularization"])
            fit_sec = time.perf_counter() - t
            cal = anomaly_maps(
                train_emb[cal_idx, :, :d], mean, inv, cfg["image_size"], cfg["sigma"]
            )
            ith = float(
                np.quantile(
                    cal.max(axis=(1, 2)), cfg["image_quantile"], method="higher"
                )
            )
            pth = float(np.quantile(cal, cfg["pixel_quantile"], method="higher"))
            del cal
            t = time.perf_counter()
            maps = anomaly_maps(
                test_emb[:, :, :d], mean, inv, cfg["image_size"], cfg["sigma"]
            )
            score_sec = time.perf_counter() - t
            met, scores, pred = evaluate(labels, truth, maps, ith, pth)
            met.update(
                {
                    "experiment": name,
                    "category": category,
                    "fit_images": len(subset),
                    "calibration_images": len(cal_idx),
                    "test_images": len(te),
                    "test_good": int((labels == 0).sum()),
                    "test_defective": int(labels.sum()),
                    "dimensions": d,
                    "image_threshold": ith,
                    "pixel_threshold": pth,
                    "feature_extraction_seconds_shared": extract_sec,
                    "gaussian_fit_seconds": fit_sec,
                    "test_scoring_seconds_excluding_features": score_sec,
                }
            )
            rows.append(met)
            (dest / "metrics.json").write_text(json.dumps(met, indent=2))
            (dest / "split.json").write_text(
                json.dumps(
                    {
                        "fit": [str(tr[i].relative_to(root)) for i in subset],
                        "calibration": [str(tr[i].relative_to(root)) for i in cal_idx],
                    },
                    indent=2,
                )
            )
            sample = []
            for i, path in enumerate(te):
                bm = maps[i] > pth
                tp = (bm & truth[i]).sum()
                den = bm.sum() + truth[i].sum()
                sample.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "defect_type": path.parent.name,
                        "label": int(labels[i]),
                        "score": float(scores[i]),
                        "predicted": int(pred[i]),
                        "correct": bool(pred[i] == labels[i]),
                        "dice": float(2 * tp / den) if den else 1.0,
                        "gt_pixels": int(truth[i].sum()),
                        "predicted_pixels": int(bm.sum()),
                    }
                )
            with (dest / "predictions.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=sample[0])
                w.writeheader()
                w.writerows(sample)
            # Examples: first of each defect type + all classification errors (up to 8).
            chosen = []
            for kind in sorted({x.parent.name for x in te}):
                chosen.append(
                    next(i for i, x in enumerate(te) if x.parent.name == kind)
                )
            chosen += list(np.flatnonzero(pred != labels)[:8])
            chosen = list(dict.fromkeys(chosen))
            if name == cfg["final_experiment"]:
                for i in chosen:
                    panel(
                        te[i],
                        maps[i],
                        pth,
                        dest / f"{te[i].parent.name}_{te[i].stem}.png",
                        truth[i],
                        f"{category}/{te[i].parent.name}/{te[i].name} | score {scores[i]:.2f} / threshold {ith:.2f} | predicted {int(pred[i])}",
                    )
                metadata = {
                    **cfg,
                    "category": category,
                    "dimensions": d,
                    "image_threshold": ith,
                    "pixel_threshold": pth,
                    "backbone_weights": "ResNet18_Weights.IMAGENET1K_V1",
                }
                save_model(
                    models / f"{category}.npz", mean, inv, ext.indices[:d], metadata
                )
            print(
                f'{name}/{category}: image AUROC={met["image_auroc"]:.4f}, pixel AUROC={met["pixel_auroc"]:.4f}, F1={met["image_f1"]:.4f}',
                flush=True,
            )
            with (out / "metrics.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
            del maps, mean, inv
        del train_emb, test_emb, truth
    if a.wait_for_data:
        write_manifest(
            root, cats, out / "manifest.csv", cfg["seed"], cfg["calibration_fraction"]
        )
    macro = []
    for exp in cfg["experiments"]:
        subset = [r for r in rows if r["experiment"] == exp["name"]]
        macro.append(
            {
                "experiment": exp["name"],
                "categories": len(subset),
                **{
                    key: float(np.mean([r[key] for r in subset]))
                    for key in [
                        "image_auroc",
                        "pixel_auroc",
                        "image_ap",
                        "pixel_ap",
                        "image_f1",
                        "pixel_dice",
                        "pixel_iou",
                    ]
                },
            }
        )
    (out / "summary.json").write_text(json.dumps(macro, indent=2))
    print(json.dumps(macro, indent=2), flush=True)


if __name__ == "__main__":
    main()
