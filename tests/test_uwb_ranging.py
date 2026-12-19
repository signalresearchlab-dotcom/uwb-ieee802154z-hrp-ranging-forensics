import json, subprocess, sys
import numpy as np
from uwb_ranging.phy import (
    apply_multipath_uwb_channel, compute_ds_twr_distance,
    estimate_cir_and_first_path, generate_ipatov_preamble,
    generate_sts_sequence, verify_sts_security,
)

def test_ipatov_preamble_ternary_structure():
    pre, sym = generate_ipatov_preamble()
    assert len(pre) == len(sym) * 8
    assert set(np.unique(sym.real)).issubset({-1.0, 0.0, 1.0})

def test_first_path_detector_beats_stronger_nlos_reflection():
    pre, sym = generate_ipatov_preamble()
    rx, meta = apply_multipath_uwb_channel(pre, true_tof_ns=42.35, snr_db=16.0)
    res = estimate_cir_and_first_path(rx, sym)
    fp_err_cm = abs(res["first_path_distance_m"] - meta["true_distance_m"]) * 100.0
    naive_err_cm = abs(res["naive_peak_distance_m"] - meta["true_distance_m"]) * 100.0
    assert fp_err_cm < 12.0
    assert naive_err_cm > 100.0

def test_sts_anti_spoofing_authentication():
    sts_valid = generate_sts_sequence(512, key_seed=802154)
    sts_spoof = generate_sts_sequence(512, key_seed=999999)
    assert verify_sts_security(sts_valid, sts_valid)["authenticated"] is True
    assert verify_sts_security(sts_spoof, sts_valid)["authenticated"] is False

def test_ds_twr_cancels_crystal_clock_drift():
    res = compute_ds_twr_distance(12.5, ppm_initiator=20.0, ppm_responder=-18.0)
    assert res["ss_twr_error_cm"] > 150.0
    assert res["ds_twr_error_cm"] < 0.01

def test_cli_self_test():
    r = subprocess.run([sys.executable, "-m", "uwb_ranging", "--self-test"], capture_output=True, text=True, check=True)
    data = json.loads(r.stdout)
    assert data["first_path_error_cm"] < 15.0 and data["sts_authenticated"] is True
