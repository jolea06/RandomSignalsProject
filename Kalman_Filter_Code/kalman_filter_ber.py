
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc

import kalman_filter


# ============================================================
# SIMULATION SETTINGS
# ============================================================

SEED = 5523
N_TRIALS = 40
N_SAMPLES = 20000
PILOT_EVERY = 5

EBN0_DB_LIST = np.arange(0, 31, 3)

rng = np.random.default_rng(SEED)


# ============================================================
# BPSK SOURCE GENERATOR
# ============================================================

def bpsk_signal(trials, N):

    bits = rng.integers(0, 2, size=(trials, N))

    s = 2 * bits - 1

    return s.astype(complex)


# ============================================================
# BER CALCULATION
# ============================================================

def calculate_ber(s, s_hat, data_mask):

    detected = np.sign(np.real(s_hat))

    errors = np.count_nonzero(
        detected[:, data_mask]
        != s[:, data_mask].real
    )

    total_bits = s[:, data_mask].size

    ber = errors / total_bits

    return ber, errors

# ============================================================
# THEORETICAL BER CURVES
# ============================================================

def ber_bpsk_awgn_theoretical(ebn0_db):

    gamma = 10 ** (ebn0_db / 10.0)

    return 0.5 * erfc(np.sqrt(gamma))


def ber_bpsk_rayleigh_theoretical(ebn0_db):

    gamma = 10 ** (ebn0_db / 10.0)

    return 0.5 * (
        1 - np.sqrt(gamma / (1 + gamma))
    )

# ============================================================
# CONSTELLATION PLOTS
# ============================================================

def plot_constellations():

    s = bpsk_signal(N_TRIALS, N_SAMPLES)

    ebn0_db = 10.0

    noise_var = 10 ** (-ebn0_db / 10)

    r_awgn = kalman_filter.channel_awgn(
        s, noise_var
    )

    r_rayleigh = kalman_filter.channel_rayleigh(
        s, noise_var
    )

    r_phase = kalman_filter.channel_phase_drift(
        s, noise_var
    )

    plot_samples = 6000

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    signals = [
        s,
        r_awgn,
        r_rayleigh,
        r_phase
    ]

    titles = [
        "Clean BPSK Signal",
        "AWGN Channel",
        "Rayleigh Fading Channel",
        "Phase Drift Channel"
    ]

    for ax, signal, title in zip(
        axes.flat, signals, titles
    ):

        samples = signal[0, :plot_samples]

        ax.scatter(
            np.real(samples),
            np.imag(samples),
            s=5,
            alpha=0.3
        )

        ax.set_title(title)
        ax.set_xlabel("In-Phase (Real)")
        ax.set_ylabel("Quadrature (Imaginary)")
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.set_aspect("equal")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.grid(True)

    fig.suptitle(
        f"BPSK Channel Corruption at {ebn0_db} dB Eb/N0",
        fontsize=16
    )

    plt.tight_layout()

# ============================================================
# BER EXPERIMENT FOR AWGN, RAYLEIGH, AND PHASE DRIFT CHANNELS
# ============================================================

def main_ber_awgn():

    raw_ber_results = []
    kalman_ber_results = []
    theoretical_ber_results = []

    # Define pilot locations
    pilot_mask = (
        np.arange(N_SAMPLES) % PILOT_EVERY
    ) == 0

    # Exclude pilots from BER calculations
    data_mask = ~pilot_mask

    # Discard first 10% of each trial
    data_mask[:N_SAMPLES // 10] = False

    total_bits = N_TRIALS * np.count_nonzero(data_mask)

    print("\n========== AWGN BPSK BER ==========")
    print(f"Evaluated bits per Eb/N0: {total_bits}")

    # --------------------------------------------------------
    # Eb/N0 sweep
    # --------------------------------------------------------

    for ebn0_db in EBN0_DB_LIST:

        noise_var = 10 ** (-ebn0_db / 10.0)

        # Generate clean BPSK signal
        s = bpsk_signal(N_TRIALS, N_SAMPLES)

        # Corrupt signal
        r = kalman_filter.channel_awgn(
            s, noise_var
        )

        # Kalman filter with independent BPSK model
        s_hat = kalman_filter.kalman_awgn(
            r,
            noise_var,
            rho=0.0
        )

        # Calculate raw BER
        ber_raw, errors_raw = calculate_ber(
            s, r, data_mask
        )

        # Calculate filtered BER
        ber_filtered, errors_filtered = calculate_ber(
            s, s_hat, data_mask
        )

        # Theoretical BER
        ber_theoretical = ber_bpsk_awgn_theoretical(
            ebn0_db
        )

        # Store results
        raw_ber_results.append(ber_raw)
        kalman_ber_results.append(ber_filtered)
        theoretical_ber_results.append(ber_theoretical)

        # Display results
        print(
            f"Eb/N0: {ebn0_db:2d} dB | "
            f"Raw BER: {ber_raw:.6e} | "
            f"Kalman BER: {ber_filtered:.6e} | "
            f"Errors: {errors_raw} -> {errors_filtered}"
        )

    # --------------------------------------------------------
    # BER versus Eb/N0 plot
    # --------------------------------------------------------

    raw_ber_results = np.asarray(raw_ber_results)
    kalman_ber_results = np.asarray(kalman_ber_results)
    theoretical_ber_results = np.asarray(theoretical_ber_results)

    plt.figure(figsize=(9, 6))

    plt.semilogy(
        EBN0_DB_LIST,
        theoretical_ber_results,
        'k:',
        linewidth=1.5,
        label="Theory: coherent BPSK, AWGN"
    )

    plt.semilogy(
        EBN0_DB_LIST,
        np.where(raw_ber_results > 0,
                 raw_ber_results, np.nan),
        'o-',
        label="Unfiltered BPSK"
    )

    plt.semilogy(
        EBN0_DB_LIST,
        np.where(kalman_ber_results > 0,
                 kalman_ber_results, np.nan),
        'x--',
        label="Kalman Filter"
    )

    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("Bit Error Rate")
    plt.title("AWGN Channel: BPSK BER")
    plt.ylim(1e-7, 1)
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

def main_ber_rayleigh():

    raw_ber_results = []
    kalman_ber_results = []
    theoretical_ber_results = []

    # Define pilot locations
    pilot_mask = (
        np.arange(N_SAMPLES) % PILOT_EVERY
    ) == 0

    # Exclude pilots from BER calculations
    data_mask = ~pilot_mask

    # Discard first 10% of each trial
    data_mask[:N_SAMPLES // 10] = False

    total_bits = N_TRIALS * np.count_nonzero(data_mask)

    print("\n========== RAYLEIGH BPSK BER ==========")
    print(f"Evaluated bits per Eb/N0: {total_bits}")

    # --------------------------------------------------------
    # Eb/N0 sweep
    # --------------------------------------------------------

    for ebn0_db in EBN0_DB_LIST:

        noise_var = 10 ** (-ebn0_db / 10.0)

        # Generate clean BPSK signal
        s = bpsk_signal(N_TRIALS, N_SAMPLES)

        # Corrupt signal
        r = kalman_filter.channel_rayleigh(
            s, noise_var
        )

        # Extract known transmitted pilot symbols
        pilot_symbols = s[:, pilot_mask]

        # Estimate Rayleigh channel coefficient
        h_hat = kalman_filter.kalman_rayleigh_bpsk(
            r,
            pilot_symbols,
            pilot_mask,
            noise_var
        )

        # ----------------------------------------------------
        # Recover transmitted signal
        # ----------------------------------------------------

        s_hat = np.zeros_like(r, dtype=complex)

        np.divide(
            r,
            h_hat,
            out=s_hat,
            where=np.abs(h_hat) > 1e-10
        )

        # ----------------------------------------------------
        # Calculate BER
        # ----------------------------------------------------

        ber_raw, errors_raw = calculate_ber(
            s, r, data_mask
        )

        ber_filtered, errors_filtered = calculate_ber(
            s, s_hat, data_mask
        )

        # Theoretical BER
        ber_theoretical = ber_bpsk_rayleigh_theoretical(
            ebn0_db
        )

        # Store results
        raw_ber_results.append(ber_raw)
        kalman_ber_results.append(ber_filtered)
        theoretical_ber_results.append(ber_theoretical)

        # Display results
        print(
            f"Eb/N0: {ebn0_db:2d} dB | "
            f"Raw BER: {ber_raw:.6e} | "
            f"Kalman BER: {ber_filtered:.6e} | "
            f"Errors: {errors_raw} -> {errors_filtered}"
        )

    # --------------------------------------------------------
    # BER versus Eb/N0 plot
    # --------------------------------------------------------

    raw_ber_results = np.asarray(raw_ber_results)
    kalman_ber_results = np.asarray(kalman_ber_results)
    theoretical_ber_results = np.asarray(theoretical_ber_results)

    plt.figure(figsize=(9, 6))

    plt.semilogy(
        EBN0_DB_LIST,
        theoretical_ber_results,
        'k:',
        linewidth=1.5,
        label="Theory: coherent BPSK, Rayleigh"
    )

    plt.semilogy(
        EBN0_DB_LIST,
        np.where(raw_ber_results > 0,
                 raw_ber_results, np.nan),
        'o-',
        label="Unfiltered BPSK"
    )

    plt.semilogy(
        EBN0_DB_LIST,
        np.where(kalman_ber_results > 0,
                 kalman_ber_results, np.nan),
        'x--',
        label="Pilot-Aided Kalman Filter"
    )

    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("Bit Error Rate")
    plt.title("Rayleigh Channel: BPSK BER")
    plt.ylim(1e-7, 1)
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

def main_ber_phase():

    raw_ber_results = []
    kalman_ber_results = []
    theoretical_ber_results = []

    # Define pilot locations
    pilot_mask = (
        np.arange(N_SAMPLES) % PILOT_EVERY
    ) == 0

    # Exclude pilots from BER calculations
    data_mask = ~pilot_mask

    # Discard first 10% of each trial
    data_mask[:N_SAMPLES // 10] = False

    total_bits = N_TRIALS * np.count_nonzero(data_mask)

    print("\n========== PHASE DRIFT BPSK BER ==========")
    print(f"Evaluated bits per Eb/N0: {total_bits}")

    # --------------------------------------------------------
    # Eb/N0 sweep
    # --------------------------------------------------------

    for ebn0_db in EBN0_DB_LIST:

        noise_var = 10 ** (-ebn0_db / 10.0)

        # Generate clean BPSK signal
        s = bpsk_signal(N_TRIALS, N_SAMPLES)

        # Corrupt signal
        r = kalman_filter.channel_phase_drift(
            s, noise_var
        )

        # Extract known transmitted pilot symbols
        pilot_symbols = s[:, pilot_mask]

        # Estimate phase drift using pilot-aided EKF
        theta_hat = kalman_filter.ekf_phase_bpsk(
            r,
            pilot_symbols,
            pilot_mask,
            noise_var
        )

        # ----------------------------------------------------
        # Recover transmitted signal through derotation
        # ----------------------------------------------------

        s_hat = r * np.exp(-1j * theta_hat)

        # ----------------------------------------------------
        # Calculate BER
        # ----------------------------------------------------

        ber_raw, errors_raw = calculate_ber(
            s, r, data_mask
        )

        ber_filtered, errors_filtered = calculate_ber(
            s, s_hat, data_mask
        )

        # Theoretical BER
        ber_theoretical = ber_bpsk_awgn_theoretical(
            ebn0_db
        )

        # Store results
        raw_ber_results.append(ber_raw)
        kalman_ber_results.append(ber_filtered)
        theoretical_ber_results.append(ber_theoretical)

        # Display results
        print(
            f"Eb/N0: {ebn0_db:2d} dB | "
            f"Raw BER: {ber_raw:.6e} | "
            f"EKF BER: {ber_filtered:.6e} | "
            f"Errors: {errors_raw} -> {errors_filtered}"
        )

    # --------------------------------------------------------
    # BER versus Eb/N0 plot
    # --------------------------------------------------------

    raw_ber_results = np.asarray(raw_ber_results)
    kalman_ber_results = np.asarray(kalman_ber_results)
    theoretical_ber_results = np.asarray(theoretical_ber_results)

    plt.figure(figsize=(9, 6))

    plt.semilogy(
        EBN0_DB_LIST,
        theoretical_ber_results,
        'k:',
        linewidth=1.5,
        label="Theory: coherent BPSK, perfect phase compensation"
    )

    plt.semilogy(
        EBN0_DB_LIST,
        np.where(raw_ber_results > 0,
                 raw_ber_results, np.nan),
        'o-',
        label="Unfiltered BPSK"
    )

    plt.semilogy(
        EBN0_DB_LIST,
        np.where(kalman_ber_results > 0,
                 kalman_ber_results, np.nan),
        'x--',
        label="Pilot-Aided Extended Kalman Filter"
    )

    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("Bit Error Rate")
    plt.title("Phase Drift Channel: BPSK BER")
    plt.ylim(1e-7, 1)
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

# ============================================================
# MAIN
# ============================================================

def main():

    main_ber_awgn()

    main_ber_rayleigh()

    main_ber_phase()

    plot_constellations()

    plt.show()


if __name__ == "__main__":
    main()
