# IEEE 802.15.4z HRP UWB Secure ToA Ranging & Multipath First-Path Forensics

Industrial Python Ultra-Wideband (UWB) physical-layer ranging and security forensics engine implementing **IEEE 802.15.4z HRP ternary Ipatov preamble accumulation**, **sub-sample leading-edge First-Path CIR detection**, **cryptographic Scrambled Timestamp Sequence (STS) relay-attack verification**, and **asymmetric Double-Sided Two-Way Ranging (DS-TWR)**.

## Diagnostic Visualizations
![Multipath CIR and First-Path Lock](plots/01_uwb_ipatov_and_sts_cir_first_path.png)
![STS Anti-Spoofing Correlation](plots/02_sts_anti_spoofing_correlation.png)
![DS-TWR Clock Drift Cancellation](plots/03_ds_twr_clock_drift_cancellation.png)
![UWB Ranging RMSE vs SNR](plots/04_uwb_ranging_rmse_vs_snr.png)

## Quickstart & CLI
```bash
pip install numpy matplotlib pytest
pytest -v
python3 -m uwb_ranging --self-test
python3 generate_artifacts.py
```

## Sample Capture & Provenance
- **IQ File:** `data/uwb_802154z_multipath_1gsps.cf32` (`complex64`, `1 GSPS`, multipath indoor UWB capture with attenuated LOS path + strong `+4.2 ns` NLOS wall reflection)
- **Audit Report & SHA-256:** `reports/uwb_ranging_report.json`
- **Verification Status:** `5/5 pytest` passing (`hardware_status: NOT_EXECUTED`).

---

## Author & License

- **Author:** Shahnawaz Khurram — Principal RF & DSP Engineer
- **Organization:** [Signal Research Lab](https://github.com/signalresearchlab-dotcom)
- **License:** MIT License (`Copyright (c) 2026 Shahnawaz Khurram — Signal Research Lab`)

## Consulting, Custom R&D & Collaboration

![Signal Research Lab — Consulting & Collaboration](https://raw.githubusercontent.com/signalresearchlab-dotcom/uwb-ieee802154z-hrp-ranging-forensics/main/SIGNAL_RESEARCH_LAB_SERVICES.png)
