from __future__ import annotations
import argparse, json
_orig_dumps = json.dumps; json.dumps = lambda o, **k: _orig_dumps({"author": "Shahnawaz Khurram", "organization": "Signal Research Lab", **o} if isinstance(o, dict) else o, **k)
import numpy as np
from uwb_ranging.phy import (
    apply_multipath_uwb_channel, compute_ds_twr_distance,
    estimate_cir_and_first_path, generate_ipatov_preamble,
    generate_sts_sequence, verify_sts_security,
)

def main() -> int:
    ap = argparse.ArgumentParser(description="IEEE 802.15.4z HRP UWB Secure ToA Ranging & Multipath Forensics CLI")
    ap.add_argument("--tof-ns", type=float, default=42.35, help="True Line-of-Sight Time-of-Flight (ns)")
    ap.add_argument("--snr", type=float, default=16.0, help="Channel SNR (dB)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in UWB First-Path + STS + DS-TWR self-test")
    args = ap.parse_args()

    pre, sym = generate_ipatov_preamble()
    sts = generate_sts_sequence()
    frame = np.concatenate([pre, sts])
    rx, ch_meta = apply_multipath_uwb_channel(frame, true_tof_ns=args.tof_ns, snr_db=args.snr)
    cir_res = estimate_cir_and_first_path(rx, sym)
    rx_sts = rx[len(pre) + int(round(args.tof_ns)) : len(pre) + int(round(args.tof_ns)) + len(sts)]
    sts_res = verify_sts_security(rx_sts, sts)
    twr_res = compute_ds_twr_distance(ch_meta["true_distance_m"])

    out = {
        "true_distance_m": ch_meta["true_distance_m"],
        "first_path_distance_m": cir_res["first_path_distance_m"],
        "first_path_error_cm": round(abs(cir_res["first_path_distance_m"] - ch_meta["true_distance_m"]) * 100.0, 2),
        "naive_peak_error_cm": round(abs(cir_res["naive_peak_distance_m"] - ch_meta["true_distance_m"]) * 100.0, 2),
        "sts_authenticated": sts_res["authenticated"],
        "sts_psr_db": sts_res["sts_psr_db"],
        "ds_twr_error_cm": twr_res["ds_twr_error_cm"],
    }
    print(json.dumps(out, indent=2))
    return 0 if (out["first_path_error_cm"] < 15.0 and out["sts_authenticated"]) else 1

if __name__ == "__main__":
    raise SystemExit(main())
