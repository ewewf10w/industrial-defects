import numpy as np
import torch
from src.padim import fit_gaussian, save_model, load_model, anomaly_maps
from src.data import split_normals
from src.metrics import evaluate


def test_mahalanobis_matches_numpy(tmp_path):
    torch.manual_seed(7)
    x = torch.randn(16, 4, 3)
    mean, inv = fit_gaussian(x, 0.01)
    for p in range(4):
        expected = np.linalg.inv(
            np.cov(x[:, p].numpy(), rowvar=False) + 0.01 * np.eye(3)
        )
        np.testing.assert_allclose(inv[p], expected, rtol=1e-5, atol=1e-5)
    save_model(tmp_path / "m.npz", mean, inv, [1, 2, 3], {"test": True})
    m, v, idx, meta = load_model(tmp_path / "m.npz")
    torch.testing.assert_close(m, mean)
    torch.testing.assert_close(v, inv)
    assert meta["test"] and list(idx) == [1, 2, 3]
    normal = anomaly_maps(x[:1], mean, inv, 16, 0)
    shifted = anomaly_maps(x[:1] + 20, mean, inv, 16, 0)
    assert shifted.mean() > normal.mean() * 5


def test_no_overlap_and_reproducibility():
    a, b = split_normals(209)
    c, d = split_normals(209)
    assert not set(a) & set(b)
    assert set(a) | set(b) == set(range(209))
    assert np.array_equal(a, c) and np.array_equal(b, d)


def test_perfect_metrics_and_fixed_threshold():
    masks = np.zeros((2, 4, 4), bool)
    masks[1, 1:3, 1:3] = 1
    maps = masks.astype("float32") * 10
    result, score, pred = evaluate([0, 1], masks, maps, 5, 5)
    for k in ["image_auroc", "image_f1", "pixel_auroc", "pixel_dice", "pixel_iou"]:
        assert result[k] == 1
    assert result["tn"] == 1 and result["tp"] == 1
