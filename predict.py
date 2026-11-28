import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from src.padim import Features, load_model, anomaly_maps
from src.visualize import panel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--output", default="prediction")
    p.add_argument("--weights")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    mean, inv, idx, meta = load_model(a.model)
    ext = Features(meta["image_size"], meta["seed"], meta["dimensions"], a.weights)
    ext.indices = torch.from_numpy(idx)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    emb = ext.extract([Path(a.image)])
    amap = anomaly_maps(emb, mean, inv, meta["image_size"], meta["sigma"])[0]
    seconds = time.perf_counter() - t
    score = float(amap.max())
    result = {
        "category": meta["category"],
        "score": score,
        "threshold": meta["image_threshold"],
        "defective": bool(score > meta["image_threshold"]),
        "seconds_preprocess_features_scoring": seconds,
        "map_size": [meta["image_size"]] * 2,
    }
    (out / "prediction.json").write_text(json.dumps(result, indent=2))
    np.save(out / "anomaly_map.npy", amap)
    Image.fromarray((amap > meta["pixel_threshold"]).astype("uint8") * 255).save(
        out / "mask.png"
    )
    panel(
        a.image,
        amap,
        meta["pixel_threshold"],
        out / "visualization.png",
        title=f'{meta["category"]} | defective={result["defective"]} | score={score:.2f}',
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
