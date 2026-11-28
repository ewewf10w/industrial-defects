"""PaDiM: frozen ImageNet ResNet18 + one Gaussian per spatial location."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image


class Features:
    def __init__(self, size=224, seed=42, channels=100, weights_path=None):
        self.size = size
        self.net = resnet18(
            weights=None if weights_path else ResNet18_Weights.IMAGENET1K_V1
        ).eval()
        if weights_path:
            self.net.load_state_dict(
                torch.load(weights_path, map_location="cpu", weights_only=True)
            )
        self.net.requires_grad_(False)
        self.indices = torch.randperm(
            448, generator=torch.Generator().manual_seed(seed)
        )[:channels]
        self.mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    def load(self, path):
        with Image.open(path) as im:
            x = np.array(
                im.convert("RGB").resize(
                    (self.size, self.size), Image.Resampling.BILINEAR
                ),
                copy=True,
            )
        return (
            torch.from_numpy(x).permute(2, 0, 1).float() / 255 - self.mean
        ) / self.std

    @torch.inference_mode()
    def __call__(self, images):
        x = self.net.maxpool(self.net.relu(self.net.bn1(self.net.conv1(images))))
        a = self.net.layer1(x)
        b = self.net.layer2(a)
        c = self.net.layer3(b)
        emb = torch.cat(
            [
                a,
                F.interpolate(b, size=a.shape[-2:], mode="nearest"),
                F.interpolate(c, size=a.shape[-2:], mode="nearest"),
            ],
            dim=1,
        )
        return emb[:, self.indices].flatten(2).permute(0, 2, 1).contiguous()

    def extract(self, paths, batch=16):
        return torch.cat(
            [
                self(torch.stack([self.load(p) for p in paths[i : i + batch]]))
                for i in range(0, len(paths), batch)
            ]
        )


def fit_gaussian(emb, regularization=0.01, chunk=128):
    """emb shape [normal images, spatial positions, channels]."""
    if len(emb) < 2:
        raise ValueError("At least two normal training images required")
    mean = emb.mean(0)
    d = emb.shape[-1]
    inv = []
    for start in range(0, emb.shape[1], chunk):
        x = (emb[:, start : start + chunk] - mean[start : start + chunk]).permute(
            1, 2, 0
        )
        cov = (x @ x.transpose(1, 2)) / (len(emb) - 1) + regularization * torch.eye(d)
        chol = torch.linalg.cholesky(cov)
        inv.append(torch.cholesky_inverse(chol))
    return mean, torch.cat(inv)


@torch.inference_mode()
def anomaly_maps(emb, mean, inverse, size, sigma=4.0, batch=8):
    h = int(round(emb.shape[1] ** 0.5))
    out = []
    for start in range(0, len(emb), batch):
        delta = emb[start : start + batch] - mean
        dist = (
            torch.einsum("bpd,pde,bpe->bp", delta, inverse, delta).clamp_min(0).sqrt()
        )
        maps = F.interpolate(
            dist.reshape(-1, 1, h, h),
            size=(size, size),
            mode="bilinear",
            align_corners=False,
        )[:, 0].numpy()
        out.extend(gaussian_filter(m, sigma=sigma) for m in maps)
    return np.stack(out).astype(np.float32)


def save_model(path, mean, inverse, indices, metadata):
    import json

    d = inverse.shape[-1]
    tri = np.tril_indices(d)
    np.savez_compressed(
        path,
        mean=mean.numpy(),
        inverse_lower=inverse.numpy()[:, tri[0], tri[1]],
        indices=np.asarray(indices),
        metadata=json.dumps(metadata),
    )


def load_model(path):
    import json

    with np.load(path, allow_pickle=False) as f:
        mean = torch.from_numpy(f["mean"].copy())
        d = mean.shape[-1]
        tri = np.tril_indices(d)
        v = f["inverse_lower"]
        inv = np.zeros((len(mean), d, d), np.float32)
        inv[:, tri[0], tri[1]] = v
        inv[:, tri[1], tri[0]] = v
        return (
            mean,
            torch.from_numpy(inv),
            f["indices"].copy(),
            json.loads(str(f["metadata"])),
        )
