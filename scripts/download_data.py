"""Download the original-layout MVTec AD mirror at an immutable revision."""

import argparse, concurrent.futures, json, time, urllib.request, urllib.error, threading
from pathlib import Path

REPO = "foersben/mvtec-ad"
REVISION = "c75b39616f84db43677bcc8228caaafaf5096d7f"
CATEGORIES = "bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper".split()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/mvtec_ad")
    p.add_argument("--categories", nargs="+", default=CATEGORIES, choices=CATEGORIES)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    req = f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}"
    meta = json.load(urllib.request.urlopen(req, timeout=90))
    files = [
        x["rfilename"]
        for x in meta["siblings"]
        if (
            x["rfilename"].split("/")[0] in a.categories
            and (
                len(x["rfilename"].split("/")) == 2
                or x["rfilename"].split("/")[1] in ("train", "test", "ground_truth")
            )
        )
        or x["rfilename"] in ("license.txt", "readme.txt")
    ]

    cooldown = [0.0]
    cooldown_lock = threading.Lock()

    def download(name):
        dst = root / name
        if dst.exists() and dst.stat().st_size:
            return name
        dst.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(15):
            while time.monotonic() < cooldown[0]:
                time.sleep(min(5, max(0, cooldown[0] - time.monotonic())))
            try:
                with urllib.request.urlopen(
                    f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}",
                    timeout=90,
                ) as src:
                    data = src.read()
                tmp = dst.with_suffix(dst.suffix + ".part")
                tmp.write_bytes(data)
                tmp.replace(dst)
                return name
            except urllib.error.HTTPError as error:
                if error.code == 429:
                    delay = max(5, int(error.headers.get("Retry-After", "60"))) + 2
                    with cooldown_lock:
                        if time.monotonic() >= cooldown[0]:
                            print(
                                f"Rate limit: pausing downloads for {delay}s",
                                flush=True,
                            )
                        cooldown[0] = max(cooldown[0], time.monotonic() + delay)
                elif error.code not in (500, 502, 503, 504):
                    raise
                if attempt == 14:
                    raise
                time.sleep(min(30, 2**attempt))
            except (OSError, TimeoutError):
                if attempt == 14:
                    raise
                time.sleep(min(30, 2**attempt))

    print(f"Downloading {len(files)} files at {REVISION}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i, _ in enumerate(pool.map(download, files), 1):
            if i % 100 == 0 or i == len(files):
                print(f"{i}/{len(files)}", flush=True)
    (root / "source.json").write_text(
        json.dumps(
            {
                "repo": REPO,
                "revision": REVISION,
                "categories": a.categories,
                "files": len(files),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
