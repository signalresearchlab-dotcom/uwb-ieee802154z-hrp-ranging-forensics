import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from uwb_ranging.phy import (
    C_MPS, apply_multipath_uwb_channel, compute_ds_twr_distance,
    estimate_cir_and_first_path, generate_ipatov_preamble,
    generate_sts_sequence, sha256_file, verify_sts_security,
)

def main():
    pre, sym = generate_ipatov_preamble()
    sts = generate_sts_sequence()
    frame = np.concatenate([pre, sts])
    rx, ch_meta = apply_multipath_uwb_channel(frame, true_tof_ns=42.35, snr_db=16.0, seed=99)

    iq_path = Path("data/uwb_802154z_multipath_1gsps.cf32")
    rx.astype(np.complex64).tofile(iq_path)

    cir_res = estimate_cir_and_first_path(rx, sym)
    rx_sts = rx[len(pre) + 42 : len(pre) + 42 + len(sts)]
    sts_valid = verify_sts_security(rx_sts, sts)
    sts_spoof = verify_sts_security(rx_sts, generate_sts_sequence(key_seed=111111))
    twr_res = compute_ds_twr_distance(ch_meta["true_distance_m"])

    # Plot 1: Multipath CIR & First-Path Leading-Edge Lock vs Biased NLOS Peak
    t_ns = np.arange(120, dtype=np.float64)
    plt.figure(figsize=(8.6, 4.3), dpi=140)
    plt.plot(t_ns, cir_res["cir_mag"][:120], lw=1.6, color="#1f77b4", label="Coherent Ipatov CIR |h(tau)|")
    plt.axhline(cir_res["threshold"], color="gray", ls=":", lw=1.1, label="Leading-Edge Detection Threshold")
    plt.axvline(cir_res["first_path_tof_ns"], color="#2ca02c", ls="--", lw=1.8, label=f"First-Path LOS Lock ({cir_res['first_path_tof_ns']:.2f} ns)")
    plt.axvline(cir_res["naive_peak_tof_ns"], color="#d62728", ls="--", lw=1.5, label=f"Biased NLOS Reflection Peak ({cir_res['naive_peak_tof_ns']:.2f} ns)")
    plt.grid(True, alpha=0.3); plt.xlabel("Propagation Delay tau (ns)"); plt.ylabel("Normalized CIR Magnitude")
    plt.title("IEEE 802.15.4z Multipath Channel Impulse Response & First-Path ToA Lock")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/01_uwb_ipatov_and_sts_cir_first_path.png"); plt.close()

    # Plot 2: Cryptographic STS Anti-Spoofing Correlation
    plt.figure(figsize=(8.4, 4.1), dpi=140)
    plt.plot(sts_valid["sts_corr_curve"][:256], lw=1.3, color="#2ca02c", label=f"Valid AES-DRBG STS Key (PSR={sts_valid['sts_psr_db']:.1f} dB)")
    plt.plot(sts_spoof["sts_corr_curve"][:256], lw=1.1, color="#d62728", alpha=0.85, label=f"Spoofed / Wrong STS Key (PSR={sts_spoof['sts_psr_db']:.1f} dB)")
    plt.grid(True, alpha=0.3); plt.xlabel("Chip Lag"); plt.ylabel("Normalized Correlation")
    plt.title("IEEE 802.15.4z Scrambled Timestamp Sequence (STS) Relay-Attack Rejection")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/02_sts_anti_spoofing_correlation.png"); plt.close()

    # Plot 3: Single-Sided vs Double-Sided TWR Across Crystal Clock Drift
    ppms = np.linspace(-25.0, 25.0, 21)
    ss_errs = [compute_ds_twr_distance(12.5, ppm_initiator=p, ppm_responder=-p)["ss_twr_error_cm"] for p in ppms]
    ds_errs = [compute_ds_twr_distance(12.5, ppm_initiator=p, ppm_responder=-p)["ds_twr_error_cm"] for p in ppms]
    plt.figure(figsize=(8.2, 4.2), dpi=140)
    plt.plot(ppms, ss_errs, "o--", color="#d62728", label="Single-Sided TWR Error (Uncompensated Clock Drift)")
    plt.plot(ppms, ds_errs, "s-", lw=2.0, color="#1f77b4", label="Asymmetric Double-Sided TWR (DS-TWR)")
    plt.grid(True, alpha=0.3); plt.xlabel("Crystal Oscillator Frequency Offset (±ppm)"); plt.ylabel("Ranging Error (cm)")
    plt.title("Clock-Drift-Immune Double-Sided Two-Way Ranging (DS-TWR) Accuracy")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/03_ds_twr_clock_drift_cancellation.png"); plt.close()

    # Plot 4: Ranging RMSE vs SNR (First-Path Detector vs Naive Peak)
    snrs = [6.0, 10.0, 14.0, 18.0, 22.0]
    fp_rmse, naive_rmse = [], []
    for s_db in snrs:
        e_fp, e_nv = [], []
        for sd in range(15):
            r_ch, m_ch = apply_multipath_uwb_channel(pre, true_tof_ns=42.35, snr_db=s_db, seed=500 + sd)
            out_c = estimate_cir_and_first_path(r_ch, sym)
            e_fp.append((out_c["first_path_distance_m"] - m_ch["true_distance_m"]) * 100.0)
            e_nv.append((out_c["naive_peak_distance_m"] - m_ch["true_distance_m"]) * 100.0)
        fp_rmse.append(round(float(np.sqrt(np.mean(np.square(e_fp)))), 2))
        naive_rmse.append(round(float(np.sqrt(np.mean(np.square(e_nv)))), 2))

    plt.figure(figsize=(8.0, 4.3), dpi=140)
    plt.plot(snrs, naive_rmse, "o--", color="#d62728", label="Naive Global Peak Detector (NLOS Biased)")
    plt.plot(snrs, fp_rmse, "s-", lw=2.1, color="#2ca02c", label="Leading-Edge First-Path CIR Detector")
    plt.axhline(15.0, color="gray", ls=":", label="Sub-Decimeter / 15 cm Industrial Target")
    plt.grid(True, alpha=0.35); plt.xlabel("Channel SNR (dB)"); plt.ylabel("Ranging RMSE (cm)")
    plt.title("Multipath UWB Ranging RMSE Across SNR Sweep")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/04_uwb_ranging_rmse_vs_snr.png"); plt.close()

    rep = {
        "capture_file": str(iq_path),
        "capture_sha256": sha256_file(iq_path),
        "sample_rate_hz": 1_000_000_000.0,
        "true_distance_m": ch_meta["true_distance_m"],
        "first_path_distance_m": cir_res["first_path_distance_m"],
        "first_path_error_cm": round(abs(cir_res["first_path_distance_m"] - ch_meta["true_distance_m"]) * 100.0, 2),
        "naive_peak_error_cm": round(abs(cir_res["naive_peak_distance_m"] - ch_meta["true_distance_m"]) * 100.0, 2),
        "sts_psr_db": sts_valid["sts_psr_db"],
        "sts_authenticated": sts_valid["authenticated"],
        "ds_twr": twr_res,
        "snr_sweep_rmse_cm": {"snr_db": snrs, "first_path_rmse_cm": fp_rmse, "naive_rmse_cm": naive_rmse},
        "hardware_status": "NOT_EXECUTED (synthetic 1 GSPS complex64 IEEE 802.15.4z HRP UWB benchmark)",
    }
    Path("reports/uwb_ranging_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "snr_sweep_rmse_cm"}, indent=2))

if __name__ == "__main__":
    main()
