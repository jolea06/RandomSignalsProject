import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j0


# ---------------------------------------------------------------------
# Reproducible simulations
# ---------------------------------------------------------------------
rng = np.random.default_rng(5523)

RHO = 0.95
PHASE_STD = 0.01
FD_T = 0.002
SNR_DB_LIST = [0, 5, 10, 15, 20, 25, 30]

# ---------------------------------------------------------------------
# Complex Gaussian noise
# ---------------------------------------------------------------------
def cgauss(shape, var=1.0):
    """Complex Gaussian noise with total power var."""
    return np.sqrt(var / 2.0) * (
        rng.standard_normal(shape)
        + 1j * rng.standard_normal(shape)
    )


# ---------------------------------------------------------------------
# Signal generator: unit-power complex AR(1)
# ---------------------------------------------------------------------
def ar1_signal(trials, N, rho=RHO):
    """
    Complex AR(1):
        s[n] = rho*s[n-1] + sqrt(1-rho^2)*u[n]

    Produces unit-power complex signals.
    """
    s = np.empty((trials, N), dtype=complex)

    v = cgauss((trials, N))
    s[:, 0] = v[:, 0]

    g = np.sqrt(1.0 - rho**2)

    for n in range(1, N):
        s[:, n] = rho * s[:, n-1] + g * v[:, n]

    return s


# ---------------------------------------------------------------------
# AWGN channel
# ---------------------------------------------------------------------
def channel_awgn(s, noise_var):
    """r[n] = s[n] + v[n]"""
    return s + cgauss(s.shape, noise_var)


# ---------------------------------------------------------------------
# Phase-drift channel
# ---------------------------------------------------------------------
def channel_phase_drift(s, noise_var, phase_std=PHASE_STD):
    """
    theta[n] = theta[n-1] + w[n]
    w[n] ~ N(0, phase_std^2)

    Includes random initial phase and AWGN.
    """
    theta0 = rng.uniform(
        -np.pi, np.pi, size=(s.shape[0], 1)
    )

    steps = phase_std * rng.standard_normal(s.shape)
    theta = theta0 + np.cumsum(steps, axis=1)

    return s * np.exp(1j * theta) + cgauss(s.shape, noise_var)


# ---------------------------------------------------------------------
# Rayleigh fading channel
# ---------------------------------------------------------------------
def rayleigh_gain(trials, N, fd_t=FD_T):
    """
    AR(1) approximation of Clarke Rayleigh fading.

    a = J0(2*pi*fd_t)
    h[n] = a*h[n-1] + sqrt(1-a^2)*q[n]
    """
    from scipy.special import j0

    a = j0(2.0 * np.pi * fd_t)

    h = np.empty((trials, N), dtype=complex)
    q = cgauss((trials, N))

    h[:, 0] = q[:, 0]

    g = np.sqrt(1.0 - a**2)

    for n in range(1, N):
        h[:, n] = a * h[:, n-1] + g * q[:, n]

    return h


def channel_rayleigh(s, noise_var, fd_t=FD_T):
    """r[n] = h[n]*s[n] + v[n]"""
    h = rayleigh_gain(*s.shape, fd_t=fd_t)

    return h * s + cgauss(s.shape, noise_var)

# ---------------------------------------------------------------------
# Kalman Filter: AWGN Channel
# ---------------------------------------------------------------------

def kalman_awgn(r, noise_var, rho=RHO, return_cov=False):
    F = rho
    H = 1.0
    Q = 1.0 - rho**2
    R = noise_var
    I = 1.0

    F_H = np.conjugate(F)
    H_H = np.conjugate(H)

    r = np.asarray(r)
    if r.ndim == 1:
        r = r[np.newaxis, :]

    trials, N = r.shape

    x_hat = np.zeros((trials, N), dtype=complex)
    P_history = np.zeros((trials, N))

    for trial in range(trials):
        x_est_prev = 0.0 + 0.0j
        P_prev = 1e6

        for n in range(N):
            # Prediction step
            x_pred = F * x_est_prev
            P_pred = F * P_prev * F_H + Q

            # Measurement update
            y = r[trial, n] - H * x_pred
            S = H * P_pred * H_H + R
            K = P_pred * H_H * (1.0 / S)

            x_est = x_pred + K * y
            P = (I - K * H) * P_pred

            # Store signal estimate and posterior covariance
            x_hat[trial, n] = x_est
            P_history[trial, n] = np.real(P)

            x_est_prev = x_est
            P_prev = P

    if return_cov:
        return x_hat, P_history

    return x_hat


def main_kalman_awgn():
    # For covariance plot
    plot_covariance = None

    # Simulation settings
    N_TRIALS = 60
    N_SAMPLES = 6000

    SNR_DB_LIST = [0, 5, 10, 15, 20, 25, 30]

    mse_results = []
    snr_improvement_results = []

    # Save a representative signal at 20 dB for plotting
    plot_s = None
    plot_s_hat = None

    # Run the Kalman filter at each SNR
    for snr_db in SNR_DB_LIST:

        # Convert SNR from dB to linear noise variance
        noise_var = 10 ** (-snr_db / 10)

        # Generate clean AR(1) signal
        s = ar1_signal(N_TRIALS, N_SAMPLES)

        # Pass signal through AWGN channel
        r = channel_awgn(s, noise_var)

        # Estimate clean signal using Kalman filter
        # s_hat = kalman_awgn(r, noise_var)

        if snr_db == 20:
            s_hat, P_history = kalman_awgn(
                r, noise_var, return_cov=True
            )

            plot_s = s[0, :].copy()
            plot_s_hat = s_hat[0, :].copy()
            plot_covariance = P_history[0, :].copy()

        else:
            s_hat = kalman_awgn(r, noise_var)

        # Calculate squared estimation error
        error = np.abs(s - s_hat) ** 2

        # Use last 50% of samples for steady-state measurements
        start_index = N_SAMPLES // 2

        s_steady = s[:, start_index:]
        r_steady = r[:, start_index:]
        s_hat_steady = s_hat[:, start_index:]

        # Calculate steady-state MSE
        mse = np.mean(np.abs(s_steady - s_hat_steady) ** 2)

        # Convert MSE to dB
        mse_db = 10 * np.log10(mse)

        mse_results.append(mse_db)

        # Calculate input SNR
        input_noise = r_steady - s_steady

        signal_power = np.mean(np.abs(s_steady) ** 2)
        input_noise_power = np.mean(np.abs(input_noise) ** 2)

        input_snr = 10 * np.log10(signal_power / input_noise_power)

        # Calculate output SNR
        output_error = s_steady - s_hat_steady

        output_noise_power = np.mean(np.abs(output_error) ** 2)

        output_snr = 10 * np.log10(signal_power / output_noise_power)

        # Calculate SNR improvement
        snr_improvement = output_snr - input_snr

        snr_improvement_results.append(snr_improvement)

        print(
            f"SNR: {snr_db:2d} dB | "
            f"MSE: {mse_db:.2f} dB | "
            f"Input SNR: {input_snr:.2f} dB | "
            f"Output SNR: {output_snr:.2f} dB | "
            f"Improvement: {snr_improvement:.2f} dB"
        )

        # # Save the 20 dB signal for the separate comparison figure
        # if snr_db == 20:
        #     plot_s = s[0, :]
        #     plot_s_hat = s_hat[0, :]

    # Figure 1: Steady-state MSE versus SNR
    plt.figure(figsize=(8, 5))

    plt.plot(
        SNR_DB_LIST,
        mse_results,
        'o-',
        label="Kalman Filter"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Steady-State MSE (dB)")
    plt.title("Kalman Filter Performance on AWGN Channel")

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # Figure 2: SNR improvement versus SNR
    plt.figure(figsize=(8, 5))

    plt.plot(
        SNR_DB_LIST,
        snr_improvement_results,
        'o-',
        label="SNR Improvement"
    )

    plt.xlabel("Input SNR (dB)")
    plt.ylabel("SNR Improvement (dB)")
    plt.title("Kalman Filter SNR Improvement on AWGN Channel")

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # Figure 3: Filtered signal versus true signal at 20 dB
    if plot_s is not None:

        plot_samples = 300
        sample_index = np.arange(plot_samples)

        plt.figure(figsize=(10, 6))

        # Real component
        plt.subplot(2, 1, 1)

        plt.plot(
            sample_index,
            np.real(plot_s[:plot_samples]),
            label="True Signal"
        )

        plt.plot(
            sample_index,
            np.real(plot_s_hat[:plot_samples]),
            '--',
            label="Kalman Estimate"
        )

        plt.ylabel("Amplitude")
        plt.title("True Signal vs. Kalman Estimate (20 dB SNR)")
        plt.legend()
        plt.grid(True)

        # Imaginary component
        plt.subplot(2, 1, 2)

        plt.plot(
            sample_index,
            np.imag(plot_s[:plot_samples]),
            label="True Signal"
        )

        plt.plot(
            sample_index,
            np.imag(plot_s_hat[:plot_samples]),
            '--',
            label="Kalman Estimate"
        )

        plt.xlabel("Sample")
        plt.ylabel("Amplitude")
        plt.legend()
        plt.grid(True)

        plt.tight_layout()

    # Figure 4: Posterior covariance convergence
    if plot_covariance is not None:
        plt.figure()

        # Display only the first 200 samples
        zoom_samples = 10

        plt.semilogy(
            np.arange(zoom_samples),
            plot_covariance[:zoom_samples]
        )

        plt.xlabel("Sample")
        plt.ylabel("Posterior Covariance P[n]")
        plt.title("AWGN Kalman Filter: Posterior Covariance Convergence")
        plt.grid(True)

    plt.show()

# ---------------------------------------------------------------------
# Kalman Filter: Rayleigh Faded Channel
# ---------------------------------------------------------------------

def kalman_rayleigh(r, s, noise_var, fd_t=FD_T, return_cov=False):
    F = j0(2 * np.pi * fd_t)

    # Ensure inputs are 2D: (trials, samples)
    if s.ndim == 1:
        s = s[np.newaxis, :]
    H = s

    Q = 1.0 - F**2
    R = noise_var
    I = 1.0

    F_H = np.conjugate(F)

    r = np.asarray(r)
    s = np.asarray(s)

    if r.ndim == 1:
        r = r[np.newaxis, :]
    if s.ndim == 1:
        s = s[np.newaxis, :]

    trials, N = r.shape

    h_hat = np.zeros((trials, N), dtype=complex)
    P_history = np.zeros((trials, N))

    for trial in range(trials):
        h_est_prev = 0.0 + 0.0j
        P_prev = 1.0

        for n in range(N):
            # Prediction step
            h_pred = F * h_est_prev
            P_pred = F * P_prev * F_H + Q

            # Measurement update
            H_n = H[trial, n]
            H_n_H = np.conjugate(H_n)

            y = r[trial, n] - H_n * h_pred
            S = H_n * P_pred * H_n_H + R
            K = P_pred * H_n_H * (1.0 / S)

            h_est = h_pred + K * y
            P = (I - K * H_n) * P_pred

            # Store channel estimate and posterior covariance
            h_hat[trial, n] = h_est
            P_history[trial, n] = np.real(P)

            h_est_prev = h_est
            P_prev = P

    if return_cov:
        return h_hat, P_history

    return h_hat

def main_kalman_rayleigh():
    # For covariance plot
    plot_covariance = None


    N_TRIALS = 60
    N_SAMPLES = 6000
    SNR_DB_LIST = [0, 5, 10, 15, 20, 25, 30]

    mse_results = []
    snr_improvement_results = []

    # Store one realization for the signal comparison plot
    plot_s = None
    plot_s_hat = None

    for snr_db in SNR_DB_LIST:
        noise_var = 10 ** (-snr_db / 10)

        # Generate original transmitted signals
        s = ar1_signal(N_TRIALS, N_SAMPLES)

        # Pass signals through the Rayleigh fading channel
        r = channel_rayleigh(s, noise_var)

        # Estimate the Rayleigh channel coefficients
        # h_hat = kalman_rayleigh(r, s, noise_var)

        if snr_db == 20:
            h_hat, P_history = kalman_rayleigh(
                r, s, noise_var, return_cov=True
            )

            plot_s = s[0, :].copy()
            plot_s_hat = np.zeros_like(plot_s)

            plot_covariance = P_history[0, :].copy()

        else:
            h_hat = kalman_rayleigh(r, s, noise_var)

        # Recover the original transmitted signals
        s_hat = np.zeros_like(r, dtype=complex)

        np.divide(
            r,
            h_hat,
            out=s_hat,
            where=np.abs(h_hat) > 1e-10
        )

        # Use the last 50% of samples for steady-state measurements
        start_idx = N_SAMPLES // 2

        s_steady = s[:, start_idx:]
        r_steady = r[:, start_idx:]
        s_hat_steady = s_hat[:, start_idx:]

        # Calculate steady-state MSE across all trials
        error = np.abs(s_steady - s_hat_steady)**2
        mse = np.mean(error)
        mse_db = 10 * np.log10(mse)

        mse_results.append(mse_db)

        # Calculate effective input SNR before channel compensation
        input_error = r_steady - s_steady

        signal_power = np.mean(np.abs(s_steady)**2)
        input_error_power = np.mean(np.abs(input_error)**2)

        input_snr = 10 * np.log10(signal_power / input_error_power)

        # Calculate output SNR after channel compensation
        output_error = s_steady - s_hat_steady
        output_error_power = np.mean(np.abs(output_error)**2)

        output_snr = 10 * np.log10(signal_power / output_error_power)

        snr_improvement = output_snr - input_snr
        snr_improvement_results.append(snr_improvement)

        print(
            f"SNR: {snr_db:2d} dB | "
            f"MSE: {mse_db:7.2f} dB | "
            f"Input SNR: {input_snr:7.2f} dB | "
            f"Output SNR: {output_snr:7.2f} dB | "
            f"SNR Improvement: {snr_improvement:7.2f} dB"
        )

        # Save trial 0 at 20 dB for the waveform comparison
        if snr_db == 20:
            plot_s = s[0, :].copy()
            plot_s_hat = s_hat[0, :].copy()

    # Figure 1: MSE vs. SNR
    plt.figure()
    plt.plot(SNR_DB_LIST, mse_results, marker='o')
    plt.xlabel("SNR (dB)")
    plt.ylabel("Steady-State MSE (dB)")
    plt.title("Rayleigh Kalman Filter: MSE vs. SNR")
    plt.grid(True)

    # Figure 2: SNR improvement vs. SNR
    plt.figure()
    plt.plot(SNR_DB_LIST, snr_improvement_results, marker='o')
    plt.xlabel("SNR (dB)")
    plt.ylabel("SNR Improvement (dB)")
    plt.title("Rayleigh Kalman Filter: SNR Improvement vs. SNR")
    plt.grid(True)

    # Figure 3: Recovered signal vs. original signal
    if plot_s is not None:
        samples_to_plot = 6000
        n = np.arange(samples_to_plot)

        plt.figure(figsize=(12, 8))

        # Real components
        plt.subplot(2, 1, 1)
        plt.plot(n, np.real(plot_s[:samples_to_plot]),
                 label="Original Signal")
        plt.plot(n, np.real(plot_s_hat[:samples_to_plot]),
                 label="Recovered Signal", alpha=0.8)
        plt.xlabel("Sample")
        plt.ylabel("Amplitude")
        plt.title("Real Component")
        plt.legend()
        plt.grid(True)

        # Imaginary components
        plt.subplot(2, 1, 2)
        plt.plot(n, np.imag(plot_s[:samples_to_plot]),
                 label="Original Signal")
        plt.plot(n, np.imag(plot_s_hat[:samples_to_plot]),
                 label="Recovered Signal", alpha=0.8)
        plt.xlabel("Sample")
        plt.ylabel("Amplitude")
        plt.title("Imaginary Component")
        plt.legend()
        plt.grid(True)

        plt.suptitle("Rayleigh Kalman Filter: Signal Recovery at 20 dB")
        plt.tight_layout()

    # Figure 4: Rayleigh posterior covariance convergence
    if plot_covariance is not None:
        zoom_samples = 6000

        plt.figure()

        plt.semilogy(
            np.arange(zoom_samples),
            plot_covariance[:zoom_samples]
        )

        plt.xlabel("Sample")
        plt.ylabel("Posterior Covariance P[n]")
        plt.title("Rayleigh Kalman Filter: Posterior Covariance Convergence")
        plt.grid(True)

    plt.show()


# ---------------------------------------------------------------------
# Pilot-Aided Kalman Filter: Rayleigh BPSK Channel
# ---------------------------------------------------------------------

def kalman_rayleigh_bpsk(
    r,
    pilot_symbols,
    pilot_mask,
    noise_var,
    fd_t=FD_T
):

    # State-space model parameters
    F = j0(2 * np.pi * fd_t)
    Q = 1.0 - F**2
    R = noise_var
    I = 1.0

    F_H = np.conjugate(F)

    r = np.asarray(r)
    pilot_symbols = np.asarray(pilot_symbols)

    trials, N = r.shape

    # Store estimated channel coefficients
    h_hat = np.zeros((trials, N), dtype=complex)

    # Initialize state estimates
    h_est_prev = np.zeros(trials, dtype=complex)

    # Initialize posterior covariance
    P_prev = np.ones(trials)

    pilot_index = 0

    for n in range(N):

        # -----------------------------------------------------
        # Prediction step (performed for every symbol)
        # -----------------------------------------------------

        h_pred = F * h_est_prev

        P_pred = F * P_prev * F_H + Q

        # -----------------------------------------------------
        # Measurement update (performed only at pilots)
        # -----------------------------------------------------

        if pilot_mask[n]:

            # Known transmitted pilot symbol
            H = pilot_symbols[:, pilot_index]

            H_H = np.conjugate(H)

            # Measurement innovation
            y = r[:, n] - H * h_pred

            # Innovation covariance
            S = H * P_pred * H_H + R

            # Kalman gain
            K = P_pred * H_H * (1.0 / S)

            # State update
            h_est = h_pred + K * y

            # Posterior covariance update
            P = (I - K * H) * P_pred

            pilot_index += 1

        else:

            # No known transmitted symbol:
            # retain the predictions
            h_est = h_pred

            P = P_pred

        # Store channel estimate
        h_hat[:, n] = h_est

        # Prepare for next iteration
        h_est_prev = h_est

        P_prev = P

    return h_hat

# ---------------------------------------------------------------------
# ExtendedKalman Filter: Phase Drift Channel
# ---------------------------------------------------------------------

def ekf_phase(r, s, noise_var, phase_std=PHASE_STD, return_cov=False):
    F = 1.0
    Q = phase_std**2
    R = noise_var / 2.0

    r = np.asarray(r)
    s = np.asarray(s)

    if r.ndim == 1:
        r = r[np.newaxis, :]
    if s.ndim == 1:
        s = s[np.newaxis, :]

    trials, N = r.shape

    theta_hat = np.zeros((trials, N))
    P_history = np.zeros((trials, N))

    for trial in range(trials):
        theta_est_prev = 0.0
        P_prev = np.pi**2 / 3.0

        for n in range(N):
            # Prediction step
            theta_pred = F * theta_est_prev
            P_pred = F * P_prev * F + Q

            # Predicted measurement
            s_rotated = s[trial, n] * np.exp(1j * theta_pred)

            z_pred = np.array([
                np.real(s_rotated),
                np.imag(s_rotated)
            ])

            z = np.array([
                np.real(r[trial, n]),
                np.imag(r[trial, n])
            ])

            # Measurement Jacobian
            H = np.array([
                [-np.imag(s_rotated)],
                [np.real(s_rotated)]
            ])

            R_matrix = R * np.eye(2)

            # Innovation
            y = z - z_pred

            # Kalman gain
            S = H * P_pred @ H.T + R_matrix
            K = P_pred * H.T @ np.linalg.inv(S)

            # State update
            theta_est = theta_pred + (K @ y).item()

            # Posterior covariance update
            P = (1.0 - (K @ H).item()) * P_pred

            # Store phase estimate and posterior covariance
            theta_hat[trial, n] = theta_est
            P_history[trial, n] = P

            theta_est_prev = theta_est
            P_prev = P

    if return_cov:
        return theta_hat, P_history

    return theta_hat

def main_ekf_phase():
    # For covariance plot
    plot_covariance = None

    N_TRIALS = 60
    N_SAMPLES = 6000
    SNR_DB_LIST = [0, 5, 10, 15, 20, 25, 30]

    mse_results = []
    snr_improvement_results = []

    # Store one realization for the signal comparison plot
    plot_s = None
    plot_s_hat = None

    for snr_db in SNR_DB_LIST:
        noise_var = 10 ** (-snr_db / 10)

        # Generate original transmitted signals
        s = ar1_signal(N_TRIALS, N_SAMPLES)

        # Generate phase drift using partner's channel model
        theta0 = rng.uniform(
            -np.pi, np.pi, size=(N_TRIALS, 1)
        )

        steps = PHASE_STD * rng.standard_normal(s.shape)
        theta = theta0 + np.cumsum(steps, axis=1)

        # Apply phase drift and add AWGN
        r = s * np.exp(1j * theta) + cgauss(s.shape, noise_var)

        # # Estimate phase using the EKF
        # theta_hat = ekf_phase(r, s, noise_var)

        if snr_db == 20:
            theta_hat, P_history = ekf_phase(
                r, s, noise_var, return_cov=True
            )

            plot_s = s[0, :].copy()
            plot_covariance = P_history[0, :].copy()

        else:
            theta_hat = ekf_phase(r, s, noise_var)

        # Remove estimated phase drift (derotation)
        s_hat = r * np.exp(-1j * theta_hat)

        # Use the last 50% of samples for steady-state measurements
        start_idx = N_SAMPLES // 2

        s_steady = s[:, start_idx:]
        r_steady = r[:, start_idx:]
        s_hat_steady = s_hat[:, start_idx:]

        # Calculate steady-state MSE across all trials
        error = np.abs(s_steady - s_hat_steady)**2
        mse = np.mean(error)
        mse_db = 10 * np.log10(mse)

        mse_results.append(mse_db)

        # Calculate effective input SNR before phase compensation
        input_error = r_steady - s_steady

        signal_power = np.mean(np.abs(s_steady)**2)
        input_error_power = np.mean(np.abs(input_error)**2)

        input_snr = 10 * np.log10(
            signal_power / input_error_power
        )

        # Calculate output SNR after phase compensation
        output_error = s_steady - s_hat_steady
        output_error_power = np.mean(np.abs(output_error)**2)

        output_snr = 10 * np.log10(
            signal_power / output_error_power
        )

        snr_improvement = output_snr - input_snr
        snr_improvement_results.append(snr_improvement)

        print(
            f"SNR: {snr_db:2d} dB | "
            f"MSE: {mse_db:7.2f} dB | "
            f"Input SNR: {input_snr:7.2f} dB | "
            f"Output SNR: {output_snr:7.2f} dB | "
            f"SNR Improvement: {snr_improvement:7.2f} dB"
        )

        # Save trial 0 at 20 dB for waveform comparison
        if snr_db == 20:
            plot_s = s[0, :].copy()
            plot_s_hat = s_hat[0, :].copy()

    # Figure 1: MSE vs. SNR
    plt.figure()
    plt.plot(SNR_DB_LIST, mse_results, marker='o')
    plt.xlabel("SNR (dB)")
    plt.ylabel("Steady-State MSE (dB)")
    plt.title("Phase EKF: MSE vs. SNR")
    plt.grid(True)

    # Figure 2: SNR improvement vs. SNR
    plt.figure()
    plt.plot(SNR_DB_LIST, snr_improvement_results, marker='o')
    plt.xlabel("SNR (dB)")
    plt.ylabel("SNR Improvement (dB)")
    plt.title("Phase EKF: SNR Improvement vs. SNR")
    plt.grid(True)

    # Figure 3: Recovered signal vs. original signal
    if plot_s is not None:
        samples_to_plot = 300
        n = np.arange(samples_to_plot)

        plt.figure(figsize=(12, 8))

        # Real components
        plt.subplot(2, 1, 1)
        plt.plot(
            n, np.real(plot_s[:samples_to_plot]),
            label="Original Signal"
        )
        plt.plot(
            n, np.real(plot_s_hat[:samples_to_plot]),
            label="Recovered Signal", alpha=0.8
        )
        plt.xlabel("Sample")
        plt.ylabel("Amplitude")
        plt.title("Real Component")
        plt.legend()
        plt.grid(True)

        # Imaginary components
        plt.subplot(2, 1, 2)
        plt.plot(
            n, np.imag(plot_s[:samples_to_plot]),
            label="Original Signal"
        )
        plt.plot(
            n, np.imag(plot_s_hat[:samples_to_plot]),
            label="Recovered Signal", alpha=0.8
        )
        plt.xlabel("Sample")
        plt.ylabel("Amplitude")
        plt.title("Imaginary Component")
        plt.legend()
        plt.grid(True)

        plt.suptitle("Phase EKF: Signal Recovery at 20 dB")
        plt.tight_layout()

    # Figure 4: Phase EKF posterior covariance convergence
    if plot_covariance is not None:
        zoom_samples = 6000

        plt.figure()

        plt.semilogy(
            np.arange(zoom_samples),
            plot_covariance[:zoom_samples]
        )

        plt.xlabel("Sample")
        plt.ylabel("Posterior Covariance P[n]")
        plt.title("Phase EKF: Posterior Covariance Convergence")
        plt.grid(True)

    plt.show()


# ---------------------------------------------------------------------
# Pilot-Aided Extended Kalman Filter: Phase Drift BPSK Channel
# ---------------------------------------------------------------------

def ekf_phase_bpsk(
    r,
    pilot_symbols,
    pilot_mask,
    noise_var,
    phase_std=PHASE_STD
):

    # State-space model parameters
    F = np.array([[1.0]])

    Q = np.array([[phase_std**2]])

    R = (noise_var / 2.0) * np.eye(2)

    I = np.eye(1)

    r = np.asarray(r)
    pilot_symbols = np.asarray(pilot_symbols)

    trials, N = r.shape

    # Store estimated phase for every trial
    theta_hat = np.zeros((trials, N))

    # Initialize state estimates
    theta_est_prev = np.zeros((trials, 1, 1))

    # Initialize posterior covariance
    P_prev = np.broadcast_to(
        (np.pi**2 / 3.0) * I,
        (trials, 1, 1)
    ).copy()

    pilot_index = 0

    for n in range(N):

        # -----------------------------------------------------
        # Prediction step (performed for every symbol)
        # -----------------------------------------------------

        theta_pred = F @ theta_est_prev

        P_pred = F @ P_prev @ F.T + Q

        # -----------------------------------------------------
        # Measurement update (performed only at pilots)
        # -----------------------------------------------------

        if pilot_mask[n]:

            # Known transmitted pilot symbol
            s_pilot = pilot_symbols[:, pilot_index]

            # Nonlinear predicted measurement
            s_rotated = s_pilot * np.exp(
                1j * theta_pred[:, 0, 0]
            )

            z_pred = np.stack(
                (s_rotated.real, s_rotated.imag),
                axis=1
            )[:, :, None]

            # Actual measurement
            z = np.stack(
                (r[:, n].real, r[:, n].imag),
                axis=1
            )[:, :, None]

            # Measurement Jacobian
            H = np.stack(
                (-s_rotated.imag, s_rotated.real),
                axis=1
            )[:, :, None]

            H_T = H.swapaxes(-1, -2)

            # Measurement innovation
            y = z - z_pred

            # Innovation covariance
            S = H @ P_pred @ H_T + R

            # Kalman gain
            K = np.linalg.solve(
                S,
                (P_pred @ H_T).swapaxes(-1, -2)
            ).swapaxes(-1, -2)

            # State update
            theta_est = theta_pred + K @ y

            # Posterior covariance update (Joseph form)
            A = I - K @ H

            P = (
                A @ P_pred @ A.swapaxes(-1, -2)
                + K @ R @ K.swapaxes(-1, -2)
            )

            pilot_index += 1

        else:

            # No known transmitted symbol:
            # retain the predictions
            theta_est = theta_pred

            P = P_pred

        # Store phase estimate
        theta_hat[:, n] = theta_est[:, 0, 0]

        # Prepare for next iteration
        theta_est_prev = theta_est

        P_prev = P

    return theta_hat


# ---------------------------------------------------------------------
# Kalman Filter: Audio Denoising (Paliwal-Basu AR Speech Model)
# ---------------------------------------------------------------------

def kalman_audio(r, order=10, frame_length=160,
                 noise_frames=5, return_cov=False):

    """
    Paliwal-Basu-style segment-based Kalman speech enhancement.

    Parameters are estimated using only the noisy recording.
    The clean signal is not used.

    r             : Noisy audio (1D array)
    order         : AR model order
    frame_length  : Samples per speech segment (160 = 20 ms at 8 kHz)
    noise_frames  : Initial noise-only segments used to estimate R
    return_cov    : Return posterior covariance history if True
    """

    r = np.asarray(r, dtype=float).flatten()
    N = len(r)

    if N <= order:
        raise ValueError("Audio is too short for the selected AR order.")

    # ---------------------------------------------------------
    # 1. Estimate observation noise variance R
    # ---------------------------------------------------------

    noise_end = noise_frames * frame_length

    if noise_end >= N:
        raise ValueError("Not enough audio after noise estimation.")

    noise_segment = r[:noise_end]
    noise_segment = noise_segment - np.mean(noise_segment)

    R = np.var(noise_segment)

    # ---------------------------------------------------------
    # 2. Estimate AR coefficients and process variance Q
    #    separately for each speech segment
    # ---------------------------------------------------------
    
    def estimate_ar_parameters(segment):

        segment = segment - np.mean(segment)
        L = len(segment)

        # Estimate noisy signal autocorrelation
        autocorr = np.zeros(order + 1)

        for lag in range(order + 1):
            autocorr[lag] = np.dot(
                segment[:L-lag],
                segment[lag:]
            ) / L

        # Remove white measurement noise contribution
        autocorr[0] -= R

        # Handle frames with negligible speech energy
        if autocorr[0] <= 0.05 * R:

            ar_coeffs = np.zeros(order)
            Q_scalar = 1e-10

        else:

            # Construct full autocorrelation matrix
            indices = np.arange(order + 1)

            autocorr_matrix = autocorr[
                np.abs(indices[:, None] - indices[None, :])
            ]

            # Ensure positive definiteness through diagonal loading
            min_eigenvalue = np.min(
                np.linalg.eigvalsh(autocorr_matrix)
            )

            eigenvalue_floor = 0.1 * R

            loading = max(
                0.0,
                eigenvalue_floor - min_eigenvalue
            )

            autocorr[0] += loading

            # Construct Yule-Walker matrix
            R_matrix = np.array([
                [autocorr[abs(i-j)] for j in range(order)]
                for i in range(order)
            ])

            r_vector = autocorr[1:order+1]

            # Estimate AR coefficients
            ar_coeffs = np.linalg.solve(R_matrix, r_vector)

            # Estimate speech excitation variance
            Q_scalar = autocorr[0] - np.dot(
                ar_coeffs,
                r_vector
            )

            Q_scalar = max(Q_scalar, 1e-10)

        # Construct state transition matrix
        F = np.zeros((order, order))

        if order > 1:
            F[:-1, 1:] = np.eye(order - 1)

        F[-1, :] = ar_coeffs[::-1]

        return F, Q_scalar, ar_coeffs


    # ---------------------------------------------------------
    # 3. Estimate parameters for every speech segment
    # ---------------------------------------------------------

    speech_start = noise_end

    frame_models = []

    for start in range(speech_start, N, frame_length):

        end = min(start + frame_length, N)
        segment = r[start:end]

        if len(segment) < max(4 * order, 40):
            if frame_models:
                frame_models.append(frame_models[-1])
                continue

            raise ValueError("Insufficient samples for AR estimation.")

        F, Q_scalar, ar_coeffs = estimate_ar_parameters(segment)

        frame_models.append((F, Q_scalar, ar_coeffs))

    # ---------------------------------------------------------
    # 4. Initialize Kalman filter
    # ---------------------------------------------------------

    # State vector:
    # [s(k-order+1), ..., s(k)]

    x_est = r[speech_start-order:speech_start].copy()

    P = R * np.eye(order)

    # Observation matrix selects the latest speech sample
    H = np.zeros((1, order))
    H[0, -1] = 1.0

    # Process-noise input matrix
    G = np.zeros((order, 1))
    G[-1, 0] = 1.0

    # Output and covariance history
    x_hat = r.copy()
    P_history = np.zeros(N)

    # ---------------------------------------------------------
    # 5. Standard Kalman filtering
    # ---------------------------------------------------------

    frame_index = 0

    for k in range(speech_start, N):

        # Update model parameters at each segment boundary
        if (k - speech_start) % frame_length == 0:

            F, Q_scalar, ar_coeffs = frame_models[frame_index]

            Q_matrix = np.array([[Q_scalar]])

            frame_index += 1

        # Prediction
        x_pred = F @ x_est

        P_pred = (
            F @ P @ F.T +
            G @ Q_matrix @ G.T
        )

        # Measurement update
        innovation = r[k] - (H @ x_pred)[0]

        S = (H @ P_pred @ H.T)[0, 0] + R

        K = (P_pred @ H.T) / S

        x_est = x_pred + K[:, 0] * innovation

        # Joseph covariance update
        I = np.eye(order)

        P = (
            (I - K @ H) @ P_pred @ (I - K @ H).T
            + K * R @ K.T
        )

        # Latest state component is the enhanced speech sample
        x_hat[k] = x_est[-1]

        P_history[k] = P[-1, -1]

    if return_cov:
        return x_hat, P_history

    return x_hat


def kalman_audio_colored(
    r,
    order=10,
    frame_length=160,
    noise_frames=5,
    noise_order=8,
    return_cov=False
):
    """
    Colored-noise speech enhancement using measurement differencing
    and a frame-updated AR speech Kalman filter.

    Speech model:
        s[n] = a1*s[n-1] + ... + ap*s[n-p] + u[n]

    Colored noise model:
        v[n] = c1*v[n-1] + ... + cq*v[n-q] + w[n]

    Measurement:
        r[n] = s[n] + v[n]

    The noise whitening coefficients are estimated from the initial
    noise-only portion of the noisy recording.

    Speech AR coefficients and process variance are estimated
    independently for each frame using noisy-signal autocorrelation
    after subtracting the estimated noise autocorrelation.

    The Kalman state and covariance are carried continuously
    between frames.

    Parameters:
        r           : Noisy audio signal
        order       : Speech AR model order
        frame_length: Samples per analysis frame
        noise_frames: Initial noise-only frames
        noise_order : AR order used to whiten colored noise
        return_cov  : Return posterior covariance history

    Returns:
        x_hat or (x_hat, P_history)
    """

    import numpy as np

    # ---------------------------------------------------------
    # 1. Prepare input
    # ---------------------------------------------------------

    r = np.asarray(r)

    if r.ndim == 2:
        r = np.mean(r, axis=1)

    if np.issubdtype(r.dtype, np.integer):
        r = r.astype(float) / np.iinfo(r.dtype).max
    else:
        r = r.astype(float)

    N = len(r)

    noise_samples = noise_frames * frame_length

    if N <= noise_samples:
        raise ValueError("Audio is too short for noise calibration.")

    if noise_order >= order:
        raise ValueError("noise_order must be smaller than speech order.")

    if noise_samples <= 2 * noise_order:
        raise ValueError("Noise calibration segment is too short.")

    # ---------------------------------------------------------
    # 2. Helper functions
    # ---------------------------------------------------------

    def autocorrelation(x, p):
        x = x - np.mean(x)
        length = len(x)

        return np.array([
            np.dot(x[:length-k], x[k:]) / length
            for k in range(p + 1)
        ])

    def estimate_ar(ac, p):
        R_matrix = np.empty((p, p))

        for i in range(p):
            for j in range(p):
                R_matrix[i, j] = ac[abs(i-j)]

        ridge = max(ac[0], 1e-12) * 1e-6

        return np.linalg.solve(
            R_matrix + ridge * np.eye(p),
            ac[1:p+1]
        )

    def is_stable(a):
        roots = np.roots(np.concatenate(([1.0], -a)))
        return np.max(np.abs(roots)) < 0.999

    # ---------------------------------------------------------
    # 3. Estimate colored-noise statistics
    # ---------------------------------------------------------

    # Initial noise-only segment.
    noise_segment = r[:noise_samples].copy()
    noise_segment -= np.mean(noise_segment)

    # # Estimate noise autocorrelation.
    # noise_ac = autocorrelation(noise_segment, noise_order)
    noise_ac = autocorrelation(noise_segment, max(noise_order, order))

    # Estimate AR whitening coefficients.
    noise_ar = estimate_ar(noise_ac, noise_order)

    # Stability fallback.
    if not is_stable(noise_ar):
        noise_ar = np.zeros(noise_order)
        noise_ar[0] = np.clip(
            noise_ac[1] / max(noise_ac[0], 1e-12),
            -0.98,
            0.98
        )

    # Whitening filter:
    # 1 - c1*z^-1 - c2*z^-2 - ...
    whitening_filter = np.concatenate(([1.0], -noise_ar))

    # Apply whitening filter to noise-only segment.
    white_noise = np.convolve(
        noise_segment,
        whitening_filter,
        mode="full"
    )[:noise_samples]

    # Ignore initial filter transient.
    R = np.var(white_noise[noise_order:])

    R = max(R, 1e-10)

    # ---------------------------------------------------------
    # 4. Estimate speech AR model frame by frame
    # ---------------------------------------------------------

    frame_models = {}

    for frame_start in range(noise_samples, N, frame_length):

        frame_idx = frame_start // frame_length

        frame_end = min(frame_start + frame_length, N)

        frame = r[frame_start:frame_end]

        if len(frame) < order + 2:
            frame_models[frame_idx] = None
            continue

        # Autocorrelation of noisy speech.
        noisy_ac = autocorrelation(frame, order)

        # Remove estimated colored-noise autocorrelation.
        speech_ac = noisy_ac - noise_ac[:order+1]

        speech_power = speech_ac[0]

        # Skip frames with negligible speech energy.
        if speech_power <= max(1e-10, 0.05 * noise_ac[0]):
            frame_models[frame_idx] = None
            continue

        # Estimate speech AR coefficients.
        try:
            ar_coeffs = estimate_ar(speech_ac, order)
        except np.linalg.LinAlgError:
            frame_models[frame_idx] = None
            continue

        # Reject unstable AR estimates.
        if not is_stable(ar_coeffs):
            frame_models[frame_idx] = None
            continue

        # Estimate speech excitation variance.
        Q_scalar = (
            speech_ac[0]
            - np.dot(ar_coeffs, speech_ac[1:order+1])
        )

        Q_scalar = max(Q_scalar, 1e-10)

        frame_models[frame_idx] = (ar_coeffs, Q_scalar)

    # Find first valid speech model for initialization.
    valid_models = [
        model for model in frame_models.values()
        if model is not None
    ]

    if not valid_models:
        raise ValueError("Could not estimate a valid speech AR model.")

    ar_current, Q_current = valid_models[0]

    # ---------------------------------------------------------
    # 5. Construct measurement matrix
    # ---------------------------------------------------------

    # State:
    # x[n] = [s[n], s[n-1], ..., s[n-order+1]]

    # Differenced measurement:
    # z[n] = r[n] - c1*r[n-1] - ... - cq*r[n-q]
    #
    # Therefore:
    # z[n] = H_diff*x[n] + white_noise[n]

    H = np.zeros(order)
    H[0] = 1.0
    H[1:noise_order+1] = -noise_ar

    # ---------------------------------------------------------
    # 6. Initialize Kalman filter
    # ---------------------------------------------------------

    x_est = np.zeros(order)

    initial_variance = max(noise_ac[0], 1e-4)

    P = np.eye(order) * initial_variance

    identity = np.eye(order)

    x_hat = np.zeros(N)

    P_history = np.zeros(N)

    # ---------------------------------------------------------
    # 7. Run continuous Kalman filter
    # ---------------------------------------------------------

    current_frame = -1

    F = np.zeros((order, order))
    Q = np.zeros((order, order))

    def update_model(ar_coeffs, Q_scalar):

        F_matrix = np.zeros((order, order))

        F_matrix[0, :] = ar_coeffs

        for i in range(1, order):
            F_matrix[i, i-1] = 1.0

        Q_matrix = np.zeros((order, order))
        Q_matrix[0, 0] = Q_scalar

        return F_matrix, Q_matrix

    F, Q = update_model(ar_current, Q_current)

    for n in range(noise_order, N):

        frame_idx = n // frame_length

        # Update speech model at frame boundaries.
        if frame_idx != current_frame:

            current_frame = frame_idx

            model = frame_models.get(frame_idx)

            if model is not None:
                ar_current, Q_current = model

                F, Q = update_model(ar_current, Q_current)

        # Apply measurement differencing.
        z = r[n] - np.dot(
            noise_ar,
            r[n-np.arange(1, noise_order+1)]
        )

        # Prediction.
        x_pred = F @ x_est

        P_pred = F @ P @ F.T + Q

        # Measurement update.
        innovation = z - H @ x_pred

        S = H @ P_pred @ H + R

        K = (P_pred @ H) / S

        x_est = x_pred + K * innovation

        # Joseph covariance update.
        KH = np.outer(K, H)

        P = (
            (identity - KH) @ P_pred @ (identity - KH).T
            + R * np.outer(K, K)
        )

        # Store estimated clean speech.
        x_hat[n] = x_est[0]

        P_history[n] = P[0, 0]

    if return_cov:
        return x_hat, P_history

    return x_hat


# ---------------------------------------------------------------------
# Kalman Strip Filter: Gaussian Image Noise
# Based on Woods and Radewan (1977)
# ---------------------------------------------------------------------

def kalman_image_awgn(r, strip_width=25, retained_width=15):

    """
    Two-dimensional Kalman strip filter using a
    first-order separable spatial AR model.

    All model parameters are estimated from the noisy image.
    """

    r = np.asarray(r, dtype=float)

    rows, cols = r.shape

    # ---------------------------------------------------------
    # 1. Estimate measurement noise variance
    # ---------------------------------------------------------

    # Mixed spatial differences
    differences = (
        r[1:, 1:]
        - r[1:, :-1]
        - r[:-1, 1:]
        + r[:-1, :-1]
    )

    # Median absolute deviation
    mad = np.median(
        np.abs(differences - np.median(differences))
    )

    noise_std = mad / (2.0 * 0.67448975)

    noise_var = max(noise_std**2, 1e-10)

    # ---------------------------------------------------------
    # 2. Estimate spatial AR model parameters
    # ---------------------------------------------------------

    # Mean-center the image
    image_mean = np.mean(r)
    centered = r - image_mean

    # Estimate clean image variance
    signal_var = max(
        np.mean(centered**2) - noise_var,
        1e-8
    )

    # Vertical lag-one autocorrelation
    vertical_corr = np.mean(
        centered[1:, :] * centered[:-1, :]
    )

    # Horizontal lag-one autocorrelation
    horizontal_corr = np.mean(
        centered[:, 1:] * centered[:, :-1]
    )

    # Vertical and horizontal AR coefficients
    rho_v = np.clip(
        vertical_corr / signal_var, 0.0, 0.995
    )

    rho_h = np.clip(
        horizontal_corr / signal_var, 0.0, 0.995
    )

    # ---------------------------------------------------------
    # 3. Construct state-space model
    # ---------------------------------------------------------

    W = min(strip_width, cols)
    retained_width = min(retained_width, W)

    I = np.eye(W)

    # State transition matrix
    F = rho_v * I

    # Measurement matrix
    H = I.copy()

    # Measurement noise covariance
    R = noise_var * I

    # Horizontal spatial covariance matrix
    indices = np.arange(W)

    distances = np.abs(
        indices[:, None] - indices[None, :]
    )

    C = signal_var * rho_h**distances

    # Process noise covariance
    Q = (1.0 - rho_v**2) * C

    # ---------------------------------------------------------
    # 4. Define overlapping strips
    # ---------------------------------------------------------

    margin = (W - retained_width) // 2

    retained_starts = list(
        range(0, cols, retained_width)
    )

    strip_starts = [
        min(max(start - margin, 0), cols - W)
        for start in retained_starts
    ]

    strip_indices = (
        np.array(strip_starts)[:, None]
        + np.arange(W)
    )

    num_strips = len(strip_starts)

    # ---------------------------------------------------------
    # 5. Initialize Kalman filter
    # ---------------------------------------------------------

    # Each strip has an independent state vector
    x_est = np.zeros((num_strips, W))

    # Shared initial posterior covariance
    P = C.copy()

    # Recovered image
    recovered = np.zeros_like(centered)

    # ---------------------------------------------------------
    # 6. Standard Kalman filter recursion
    # ---------------------------------------------------------

    for k in range(rows):

        # State prediction
        x_pred = x_est @ F.T

        # Predicted error covariance
        P_pred = F @ P @ F.T + Q

        # Innovation covariance
        S = H @ P_pred @ H.T + R

        # Kalman gain
        K = np.linalg.solve(
            S,
            (P_pred @ H.T).T
        ).T

        # Current noisy row measurements for every strip
        z = centered[k, strip_indices]

        # Measurement innovation
        innovation = z - x_pred @ H.T

        # Corrected state estimate
        x_est = x_pred + innovation @ K.T

        # Posterior covariance (Joseph form)
        P = (
            (I - K @ H) @ P_pred @ (I - K @ H).T
            + K @ R @ K.T
        )

        # -----------------------------------------------------
        # 7. Retain central pixels from each strip
        # -----------------------------------------------------

        for i, start in enumerate(retained_starts):

            end = min(start + retained_width, cols)

            local_start = start - strip_starts[i]
            local_end = local_start + (end - start)

            recovered[k, start:end] = (
                x_est[i, local_start:local_end]
            )

    # ---------------------------------------------------------
    # 8. Restore original image intensity mean
    # ---------------------------------------------------------

    recovered += image_mean

    # Display estimated model parameters
    print("\n--- Kalman Strip Filter Parameters ---")
    print(f"Estimated noise variance:  {noise_var:.6f}")
    print(f"Estimated signal variance: {signal_var:.6f}")
    print(f"Vertical AR coefficient:   {rho_v:.6f}")
    print(f"Horizontal AR coefficient: {rho_h:.6f}")
    print(f"Processing strip width:    {W}")
    print(f"Retained strip width:      {retained_width}")

    return np.clip(recovered, 0.0, 1.0)


# ---------------------------------------------------------------------
# Kalman Strip Filter: Salt-and-Pepper Image Noise
# Based on Woods and Radewan (1977)
# With impulsive measurement rejection
# ---------------------------------------------------------------------

def kalman_image_salt_pepper(
    r,
    strip_width=25,
    retained_width=15
):

    """
    Two-dimensional Kalman strip filter with
    impulsive measurement rejection.

    Model parameters are estimated exclusively
    from the corrupted image.
    """

    r = np.asarray(r, dtype=float)

    rows, cols = r.shape

    # ---------------------------------------------------------
    # 1. Identify corrupted pixels
    # ---------------------------------------------------------

    corrupted = (r <= 0.0) | (r >= 1.0)

    valid = ~corrupted

    if not np.any(valid):
        raise ValueError("No reliable pixels available.")

    # ---------------------------------------------------------
    # 2. Estimate spatial image statistics
    # ---------------------------------------------------------

    # Estimate image mean using reliable pixels only
    image_mean = np.mean(r[valid])

    centered = r - image_mean

    # Estimate clean image variance
    signal_var = max(
        np.mean(centered[valid]**2),
        1e-8
    )

    # Identify reliable vertical pixel pairs
    valid_vertical = valid[1:, :] & valid[:-1, :]

    # Identify reliable horizontal pixel pairs
    valid_horizontal = valid[:, 1:] & valid[:, :-1]

    # Vertical lag-one autocorrelation
    vertical_products = (
        centered[1:, :] * centered[:-1, :]
    )

    vertical_corr = (
        np.mean(vertical_products[valid_vertical])
        if np.any(valid_vertical) else 0.0
    )

    # Horizontal lag-one autocorrelation
    horizontal_products = (
        centered[:, 1:] * centered[:, :-1]
    )

    horizontal_corr = (
        np.mean(horizontal_products[valid_horizontal])
        if np.any(valid_horizontal) else 0.0
    )

    # Estimate spatial AR coefficients
    rho_v = np.clip(
        vertical_corr / signal_var,
        0.0,
        0.995
    )

    rho_h = np.clip(
        horizontal_corr / signal_var,
        0.0,
        0.995
    )

    # ---------------------------------------------------------
    # 3. Construct state-space model
    # ---------------------------------------------------------

    W = min(strip_width, cols)
    retained_width = min(retained_width, W)

    I = np.eye(W)

    # State transition matrix
    F = rho_v * I

    # Horizontal spatial covariance
    indices = np.arange(W)

    distances = np.abs(
        indices[:, None] - indices[None, :]
    )

    C = signal_var * rho_h**distances

    # Process noise covariance
    Q = (1.0 - rho_v**2) * C

    # Small measurement variance for reliable pixels
    noise_var = 1e-6

    # ---------------------------------------------------------
    # 4. Define overlapping strips
    # ---------------------------------------------------------

    margin = (W - retained_width) // 2

    retained_starts = list(
        range(0, cols, retained_width)
    )

    strip_starts = [
        min(max(start - margin, 0), cols - W)
        for start in retained_starts
    ]

    recovered = np.zeros_like(centered)

    # ---------------------------------------------------------
    # 5. Process each strip independently
    # ---------------------------------------------------------

    for i, start in enumerate(retained_starts):

        strip_start = strip_starts[i]
        strip_end = strip_start + W

        # Extract noisy image strip
        strip = centered[:, strip_start:strip_end]

        # Extract reliable measurement locations
        strip_valid = valid[:, strip_start:strip_end]

        # Initialize state estimate
        x_est = np.zeros(W)

        # Initialize posterior covariance
        P = C.copy()

        # -----------------------------------------------------
        # 6. Process each row of the strip
        # -----------------------------------------------------

        for k in range(rows):

            # Identify reliable measurements in current row
            valid_indices = np.where(
                strip_valid[k, :]
            )[0]

            # -------------------------------------------------
            # Kalman prediction
            # -------------------------------------------------

            # State prediction
            x_pred = F @ x_est

            # Predicted covariance
            P_pred = F @ P @ F.T + Q

            # If every measurement is corrupted,
            # retain only the prediction.
            if len(valid_indices) == 0:

                x_est = x_pred
                P = P_pred

            else:

                # ---------------------------------------------
                # Construct current measurement model
                # ---------------------------------------------

                # H selects reliable pixels only
                H = I[valid_indices, :]

                # Measurement vector
                z = strip[k, valid_indices]

                # Low measurement variance for reliable pixels
                R = noise_var * np.eye(
                    len(valid_indices)
                )

                # ---------------------------------------------
                # Standard Kalman measurement update
                # ---------------------------------------------

                # Innovation covariance
                S = H @ P_pred @ H.T + R

                # Kalman gain
                K = np.linalg.solve(
                    S,
                    (P_pred @ H.T).T
                ).T

                # Measurement innovation
                innovation = z - H @ x_pred

                # State update
                x_est = x_pred + K @ innovation

                # Posterior covariance (Joseph form)
                P = (
                    (I - K @ H)
                    @ P_pred
                    @ (I - K @ H).T
                    + K @ R @ K.T
                )

            # -------------------------------------------------
            # 7. Retain central strip pixels
            # -------------------------------------------------

            end = min(
                start + retained_width,
                cols
            )

            local_start = start - strip_start
            local_end = local_start + (end - start)

            recovered[k, start:end] = (
                x_est[local_start:local_end]
            )

    # ---------------------------------------------------------
    # 8. Restore original image mean
    # ---------------------------------------------------------

    recovered += image_mean

    # Display estimated parameters
    print("\n--- Salt-and-Pepper Kalman Strip Filter ---")

    print(f"Detected corrupted pixels: {np.sum(corrupted)}")

    print(
        f"Detected corruption: "
        f"{100 * np.mean(corrupted):.2f}%"
    )

    print(f"Estimated signal variance: {signal_var:.6f}")
    print(f"Vertical AR coefficient:   {rho_v:.6f}")
    print(f"Horizontal AR coefficient: {rho_h:.6f}")
    print(f"Reliable pixel variance:   {noise_var:.6f}")

    return np.clip(recovered, 0.0, 1.0)


if __name__ == "__main__":
    main_kalman_awgn()
    main_kalman_rayleigh()
    main_ekf_phase()