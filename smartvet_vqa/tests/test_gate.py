"""Species gate logic (smartvet/gate.py) and its config."""
import numpy as np
from smartvet.gate import (load_gate_config, l2n, class_centroids, centroid_sims, fit_s_min, decide, route, goes_to,
                           kmeans_cos, wilson)

def _blobs(seed=0):
    rng = np.random.default_rng(seed); centers = np.eye(3, 8) * 5
    X = np.concatenate([centers[c] + rng.normal(0, 0.3, (40, 8)) for c in range(3)]); y = np.repeat(np.arange(3), 40)
    return X, y, centers

def test_config_routes_every_species_and_unknown():
    cfg = load_gate_config()
    assert set(cfg["species"]) <= set(cfg["route"]) and "unknown" in cfg["route"]
    assert cfg["route"]["cattle"] == "pack:cattle" and cfg["false_reject_target"]["cattle"] <= 0.01
    assert set(cfg["prompts"]) == set(cfg["species"])

def test_centroids_shape_and_unit_length():
    X, y, _ = _blobs(); C = class_centroids(X, y, 4, k=5)
    assert C.shape == (4, 5, 8) and np.allclose(np.linalg.norm(C[:3], axis=-1), 1, atol=1e-5) and not C[3].any()
    assert len(kmeans_cos(X[:3], 5)) == 3

def test_far_photo_is_unknown_and_known_photo_is_accepted():
    X, y, centers = _blobs(); classes = ["cattle", "dog", "person"]
    C = class_centroids(X, y, 3, k=4); S = centroid_sims(X, C)
    s_min = fit_s_min(S, y, classes, {"cattle": 0.01, "default": 0.05})
    P = S.copy()                                                     # stand-in logits
    lab = decide(P, S, classes, s_min)
    assert (lab[y == 0] == "cattle").mean() >= 0.97                  # cut-off keeps about 99% of cattle
    far = l2n(np.ones((1, 8)) - 2 * np.eye(1, 8, 7))                 # direction unlike every class
    assert decide(centroid_sims(far, C), centroid_sims(far, C), classes, s_min)[0] == "unknown"

def test_routes_and_pack_selection():
    cfg = load_gate_config()
    r = route(np.array(["cattle", "buffalo", "goat", "person", "unknown", "something_new"], dtype=object), cfg)
    assert list(goes_to(r, "cattle")) == [True, True, False, False, False, False]
    assert r[-1] == "reject_unknown"

def test_wilson():
    p, lo, hi = wilson(1, 100); assert lo <= p <= hi and hi < 0.06
