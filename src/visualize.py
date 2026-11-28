import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def panel(path, amap, threshold, out, mask=None, title=""):
    with Image.open(path) as im:
        image = im.convert("RGB").resize((amap.shape[1], amap.shape[0]))
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.4))
    axs[0].imshow(image)
    axs[0].set_title("Input")
    axs[1].imshow(
        mask if mask is not None else np.zeros_like(amap), cmap="gray", vmin=0, vmax=1
    )
    axs[1].set_title("Ground truth" if mask is not None else "No ground truth")
    axs[2].imshow(image)
    hm = axs[2].imshow(
        amap, cmap="turbo", alpha=0.55, vmin=0, vmax=max(threshold * 2, 1e-6)
    )
    axs[2].set_title("Anomaly heatmap")
    fig.colorbar(hm, ax=axs[2], fraction=0.04, pad=0.02)
    axs[3].imshow(amap > threshold, cmap="gray", vmin=0, vmax=1)
    axs[3].set_title("Predicted mask")
    for ax in axs:
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
