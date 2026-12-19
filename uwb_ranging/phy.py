from __future__ import annotations
import hashlib, math
from pathlib import Path
import numpy as np

C_MPS = 299_792_458.0

def generate_ipatov_preamble(code_len: int = 127, spread: int = 4, repeats: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Generate IEEE 802.15.4z ternary {-1, 0, +1} Ipatov preamble sequence and zero-padded symbol."""
    rng = np.random.default_rng(154)
    vals = rng.choice([-1.0, 0.0, 1.0], size=code_len, p=[0.25, 0.50, 0.25])
    # Ensure non-zero energy
    vals[0], vals[1] = 1.0, -1.0
    sym = np.zeros(code_len * spread, dtype=np.complex128)
    sym[::spread] = vals
    preamble = np.tile(sym, repeats)
    return preamble, sym

def generate_sts_sequence(num_chips: int = 512, key_seed: int = 802154) -> np.ndarray:
    """Generate deterministic cryptographic Scrambled Timestamp Sequence (STS) BPSK chips."""
    rng = np.random.default_rng(key_seed)
    return (2.0 * rng.integers(0, 2, size=num_chips) - 1.0).astype(np.complex128)

def apply_multipath_uwb_channel(
    tx: np.ndarray,
    fs: float = 1_000_000_000.0,
    true_tof_ns: float = 42.35,
    snr_db: float = 16.0,
    seed: int = 99,
) -> tuple[np.ndarray, dict]:
    """Apply multi-ray indoor UWB channel where a delayed NLOS reflection is stronger than the direct LOS path."""
    rng = np.random.default_rng(seed)
    x = np.asarray(tx, dtype=np.complex128)
    # Ray 0: Direct LOS path at true_tof_ns (attenuated by partial obstruction, gain=0.55)
    # Ray 1: Strong wall reflection +4.2 ns later (gain=1.00) -> fools naive peak detectors by ~1.26 m!
    # Ray 2: Secondary floor bounce +9.5 ns later (gain=0.45)
    rays = [
        (true_tof_ns, 0.55 * np.exp(1j * 0.3)),
        (true_tof_ns + 4.20, 1.00 * np.exp(-1j * 1.1)),
        (true_tof_ns + 9.50, 0.45 * np.exp(1j * 2.2)),
    ]
    n_out = len(x) + 64
    y = np.zeros(n_out, dtype=np.complex128)
    n_freq = int(2 ** math.ceil(math.log2(n_out)))
    X_f = np.fft.fft(x, n=n_freq)
    freqs = np.fft.fftfreq(n_freq, d=1.0 / fs)
    H_f = np.zeros(n_freq, dtype=np.complex128)
    for delay_ns, gain in rays:
        H_f += gain * np.exp(-1j * 2.0 * math.pi * freqs * (delay_ns * 1e-9))
    y_clean = np.fft.ifft(X_f * H_f)[:n_out]

    sig_pwr = max(float(np.mean(np.abs(y_clean[: len(x)]) ** 2)), 1e-20)
    noise_pwr = sig_pwr / (10.0 ** (snr_db / 10.0))
    noise = (rng.normal(0.0, math.sqrt(noise_pwr / 2.0), n_out) + 1j * rng.normal(0.0, math.sqrt(noise_pwr / 2.0), n_out))
    return y_clean + noise, {
        "true_tof_ns": true_tof_ns,
        "true_distance_m": round(true_tof_ns * 1e-9 * C_MPS, 4),
        "nlos_strongest_ray_ns": true_tof_ns + 4.20,
    }

def estimate_cir_and_first_path(
    rx: np.ndarray,
    ipatov_sym: np.ndarray,
    fs: float = 1_000_000_000.0,
    repeats: int = 8,
    threshold_ratio: float = 0.35,
) -> dict:
    """Coherently accumulate Ipatov symbols to form CIR and extract sub-sample first-path ToA."""
    y = np.asarray(rx, dtype=np.complex128)
    sym_len = len(ipatov_sym)
    # Coherently fold first `repeats` symbol periods
    acc = np.zeros(sym_len, dtype=np.complex128)
    for r in range(repeats):
        seg = y[r * sym_len : (r + 1) * sym_len]
        if len(seg) == sym_len:
            acc += seg
    # Circular cross-correlation with Ipatov template
    cir = np.fft.ifft(np.fft.fft(acc) * np.conj(np.fft.fft(ipatov_sym))) / float(np.sum(np.abs(ipatov_sym) ** 2))
    mag = np.abs(cir)

    # Naive global peak (biased by stronger NLOS reflection)
    naive_idx = int(np.argmax(mag))
    naive_tof_ns = (naive_idx / fs) * 1e9

    # First-path leading-edge detector: noise floor + fraction of peak threshold
    noise_est = float(np.median(mag))
    peak_val = float(np.max(mag))
    thresh = max(noise_est * 4.5, threshold_ratio * peak_val)

    # Search forward for first local peak exceeding threshold
    fp_idx = naive_idx
    for k in range(1, len(mag) - 1):
        if mag[k] >= thresh and mag[k] >= mag[k - 1] and mag[k] >= mag[k + 1]:
            fp_idx = k
            break

    # Parabolic sub-sample interpolation around fp_idx
    delta = 0.0
    if 0 < fp_idx < len(mag) - 1:
        y0, y1, y2 = float(mag[fp_idx - 1]), float(mag[fp_idx]), float(mag[fp_idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))

    fp_tof_ns = ((fp_idx + delta) / fs) * 1e9
    return {
        "cir_mag": mag,
        "first_path_tof_ns": round(fp_tof_ns, 4),
        "first_path_distance_m": round(fp_tof_ns * 1e-9 * C_MPS, 4),
        "naive_peak_tof_ns": round(naive_tof_ns, 4),
        "naive_peak_distance_m": round(naive_tof_ns * 1e-9 * C_MPS, 4),
        "threshold": round(thresh, 4),
    }

def verify_sts_security(rx_sts: np.ndarray, expected_sts: np.ndarray) -> dict:
    """Verify IEEE 802.15.4z cryptographic STS correlation against expected key sequence."""
    r = np.asarray(rx_sts, dtype=np.complex128)
    s = np.asarray(expected_sts, dtype=np.complex128)
    n = min(len(r), len(s))
    corr = np.abs(np.fft.ifft(np.fft.fft(r[:n]) * np.conj(np.fft.fft(s[:n])))) / float(n)
    peak = float(np.max(corr))
    med = max(float(np.median(corr)), 1e-12)
    psr_db = 20.0 * math.log10(peak / med)
    return {
        "sts_corr_curve": corr,
        "sts_peak_norm": round(peak, 4),
        "sts_psr_db": round(psr_db, 2),
        "authenticated": bool(psr_db > 14.0 and peak > 0.35),
    }

def compute_ds_twr_distance(
    true_dist_m: float,
    ppm_initiator: float = 18.0,
    ppm_responder: float = -15.0,
    t_reply1_us: float = 400.0,
    t_reply2_us: float = 420.0,
) -> dict:
    """Compare Single-Sided TWR (clock-drift biased) vs IEEE 802.15.4z Double-Sided TWR."""
    tof_true = true_dist_m / C_MPS
    e_a = 1.0 + ppm_initiator * 1e-6
    e_b = 1.0 + ppm_responder * 1e-6
    tr1 = t_reply1_us * 1e-6
    tr2 = t_reply2_us * 1e-6

    # Measured intervals on local clocks
    t_round1 = (2.0 * tof_true + tr1 / e_b) * e_a
    t_round2 = (2.0 * tof_true + tr2 / e_a) * e_b

    # Naive Single-Sided TWR
    tof_ss = 0.5 * (t_round1 - tr1)
    dist_ss = tof_ss * C_MPS

    # Asymmetric Double-Sided TWR (cancels e_a and e_b first-order drift)
    tof_ds = (t_round1 * t_round2 - tr1 * tr2) / (t_round1 + t_round2 + tr1 + tr2)
    dist_ds = tof_ds * C_MPS
    return {
        "true_distance_m": round(true_dist_m, 4),
        "ss_twr_distance_m": round(dist_ss, 4),
        "ss_twr_error_cm": round(abs(dist_ss - true_dist_m) * 100.0, 2),
        "ds_twr_distance_m": round(dist_ds, 4),
        "ds_twr_error_cm": round(abs(dist_ds - true_dist_m) * 100.0, 3),
    }

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
