import numpy as np

from mcu.array import ArrayGeometry
from mcu.attention import dense_attention, sparse_attention
from mcu.config import load_config
from mcu.tracks import discretize_segments, synthetic_alpha, synthetic_neutron


def _geometry(cfg):
    a = cfg["array"]
    return ArrayGeometry(
        rows=a["rows"],
        cols_per_word=a["cols_per_word"],
        words_per_row=a["words_per_row"],
        pitch_x_um=a["pitch_x_um"],
        pitch_y_um=a["pitch_y_um"],
        tap_spacing_rows=a["tap_spacing_rows"],
    )


def test_sparse_equals_dense_alpha():
    cfg = load_config()
    geom = _geometry(cfg)
    rng = np.random.default_rng(1)
    alpha_cfg = dict(cfg["synthetic_alpha"])
    alpha_cfg["_step_um"] = cfg["discretization"]["step_um"]
    track = synthetic_alpha(rng, "evt-a", geom.extent_um, alpha_cfg)
    mids, lens, dqs = discretize_segments(track, cfg["discretization"]["step_um"])

    depth = cfg["collection"]["depth_um"]
    dense = dense_attention(geom, mids, dqs, cfg["attention"], depth)
    sparse = sparse_attention(geom, mids, dqs, cfg["attention"], depth)

    max_diff = np.max(np.abs(dense.charge_fC - sparse.charge_fC))
    assert max_diff < 1e-9, f"max diff {max_diff} fC exceeds tolerance"
    # sparse should touch far fewer cell-step pairs than dense for a localized track
    assert sparse.cells_evaluated < dense.cells_evaluated


def test_sparse_equals_dense_neutron():
    cfg = load_config()
    geom = _geometry(cfg)
    rng = np.random.default_rng(7)
    neutron_cfg = dict(cfg["synthetic_neutron"])
    neutron_cfg["_step_um"] = cfg["discretization"]["step_um"]
    track = synthetic_neutron(rng, "evt-n", geom.extent_um, neutron_cfg)
    mids, lens, dqs = discretize_segments(track, cfg["discretization"]["step_um"])

    depth = cfg["collection"]["depth_um"]
    dense = dense_attention(geom, mids, dqs, cfg["attention"], depth)
    sparse = sparse_attention(geom, mids, dqs, cfg["attention"], depth)

    max_diff = np.max(np.abs(dense.charge_fC - sparse.charge_fC))
    assert max_diff < 1e-9, f"max diff {max_diff} fC exceeds tolerance"


def test_charge_is_nonnegative_and_localized():
    cfg = load_config()
    geom = _geometry(cfg)
    rng = np.random.default_rng(3)
    alpha_cfg = dict(cfg["synthetic_alpha"])
    alpha_cfg["_step_um"] = cfg["discretization"]["step_um"]
    track = synthetic_alpha(rng, "evt-a2", geom.extent_um, alpha_cfg)
    mids, lens, dqs = discretize_segments(track, cfg["discretization"]["step_um"])
    depth = cfg["collection"]["depth_um"]
    result = sparse_attention(geom, mids, dqs, cfg["attention"], depth)
    assert np.all(result.charge_fC >= 0.0)
    assert result.charge_fC.sum() > 0.0
