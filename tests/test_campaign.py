from mcu.campaign import run_campaign
from mcu.config import load_config
from mcu.ecc import SECDED_64


def test_baseline_flips_same_total_bits_as_track_driven():
    cfg = load_config()
    result = run_campaign(cfg, n_events=200)
    assert result.total_bits_flipped_track == result.total_bits_flipped_baseline


def test_campaign_runs_under_a_minute_full_size():
    cfg = load_config()
    result = run_campaign(cfg)  # full default n_events from config
    assert result.wall_time_s < 60.0
    assert result.n_events == cfg["campaign"]["n_events"]


def test_64bit_array_campaign_runs_and_baseline_matches():
    """32 words x 64 data bits, SECDED_64 (73-bit codewords), same attention
    pipeline and the same baseline-matches-track-driven-bit-count property
    as the 39-bit array, just on the new geometry/ECC pair."""
    cfg = load_config()
    result = run_campaign(
        cfg,
        n_events=200,
        array_key="array_64",
        campaign_key="campaign_64",
        ecc=SECDED_64,
    )
    assert result.n_events == 200
    assert result.total_bits_flipped_track == result.total_bits_flipped_baseline
    # words_per_row=1 means interleave_degrees is just [1] in config.
    assert set(result.track_tallies.keys()) == {1}
