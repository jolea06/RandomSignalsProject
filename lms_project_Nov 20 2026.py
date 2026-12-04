"""
ECE 5523 Project -- LMS Adaptive Filter on AWGN, Phase-Drift and Rayleigh Channels,
                    plus real-signal (audio and image) validation
Author : Dayvon "Mac" McCarrell (LMS section)
Python : 3.9 or newer.  Packages: numpy, scipy, matplotlib
         Install once with:   pip install numpy scipy matplotlib
Run    : python lms_project.py                 (Stage 1 and Stage 2, built-in test signals)
         python lms_project.py --stage2-only   (skip the 40-second simulation)
         Optional real files (see STEP 10):
           --clean-audio speech.wav      clean clip: the program adds known noise to it
           --noisy-audio recording.wav   clip that already has noise in it
           --noise-ref   reference.wav   second microphone that hears only the noise
           --clean-image photo.png       clean picture: the program adds known noise
           --noisy-image photo.png       picture that already has noise in it
         Takes about 3 minutes in total. Saves seven figures, the cleaned audio (.wav)
         and images (.png) in a folder called "figures", and prints every number used
         in the report.

WHAT THIS PROGRAM DOES, IN PLAIN LANGUAGE
  The work is done in two stages, simulation first and real signals second.

  STAGE 1 -- SIMULATION (everything is known, so theory can be checked exactly)
  1. Makes a random test signal (a smooth, "colored" random waveform).
  2. Sends it through three kinds of channel damage: added noise (AWGN),
     a slowly wandering phase (phase drift), and fading (Rayleigh).
  3. Uses an LMS adaptive filter to recover the clean signal from the damaged one.
     The filter "learns" its own settings by nudging them a little after every
     sample to reduce the error it just made.
  4. Measures how close it gets (mean-square error, MSE) and how many bits it gets
     wrong (bit error rate, BER), and compares both against textbook theory.

  STAGE 2 -- REAL SIGNALS (audio and images)
  5. Finds out what kind of noise is present by looking at a stretch that holds
     only noise (a pause in the audio, flat areas of the picture): is it white or
     colored, Gaussian or spiky, broadband or a hum at fixed frequencies?
  6. Picks the LMS set-up that suits that noise. None of them needs the clean
     signal: a second "noise-only" microphone (noise cancelling), the signal's own
     neighbors (prediction), or sine waves at the hum frequencies (hum removal).
  7. Scores every result the same way, so the Wiener and Kalman filters can be
     scored with the same functions: SNR improvement for audio, PSNR and SSIM for
     images, plus a check that works when no clean copy exists at all.

HOW THE FILE IS ORGANIZED (read top to bottom; each step uses only earlier steps)
  STAGE 1 -- SIMULATION
  STEP 0  Settings you may change
  STEP 1  The random test signal
  STEP 2  The three channels
  STEP 3  The filter's input window (the last M received samples)
  STEP 4  The LMS / NLMS filter itself
  STEP 5  Theory formulas used to check the simulation
  STEP 6  Experiment A: learning curves and misadjustment       -> figure 1
  STEP 7  Experiment B: error versus signal-to-noise ratio       -> figure 2
  STEP 8  Experiment C: error versus step size (tracking)        -> figure 3
  STEP 9  Experiment D: bit error rate, plus a stability check    -> figure 4
  STAGE 2 -- REAL SIGNALS
  STEP 10 Real-signal settings, file loading and built-in test signals
  STEP 11 Adding known noise (for the "clean signal + added noise" case)
  STEP 12 Identifying the noise type
  STEP 13 LMS set-ups that do not need the clean signal
  STEP 14 Scoring: one set of metrics for every filter
  STEP 15 Experiment E: noise identification                     -> figure 5
  STEP 16 Experiment F: audio and images with added noise        -> figures 6, 7
  STEP 17 Experiment G: signals that already contain noise (blind)
  STEP 18 Main program: runs everything and prints the summary

KEY EQUATIONS (same symbols as the report)
  filter output     y(n) = w^H u(n)        (weighted sum of the last M inputs)
  error             e(n) = d(n) - y(n)      (wanted signal minus what we produced)
  LMS update        w(n+1) = w(n) + mu * u(n) * conj(e(n))

A NOTE ON SPEED
  Every array has shape (trials, samples). One loop walks through time, and each
  line inside it updates all Monte Carlo trials at once, which keeps Python fast.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")              # save plots to files instead of opening windows
import matplotlib.pyplot as plt
from scipy.special import j0, erfc  # j0 = Bessel function (fading), erfc = for BER
from scipy.stats import chi2        # chi-square distribution (whiteness test)


# =====================================================================================
# STEP 0 -- SETTINGS
# Change these numbers to explore. Everything else in the program follows from them.
# =====================================================================================
SEED        = 5523      # fixed random seed, so every run gives identical results
M_TAPS      = 8         # how many past samples the filter looks at (filter length)
RHO         = 0.95      # how "smooth" the test signal is: 0 = pure noise, near 1 = slow
PHASE_STD   = 0.01      # how fast the phase wanders, in radians per sample
FD_T        = 0.002     # how fast the fading changes (Doppler x sample time)
N_SAMPLES   = 6000      # length of each simulated record
N_TRIALS    = 60        # number of independent repeats averaged together
SNR_DB_LIST = [0, 5, 10, 15, 20, 25, 30]                # signal-to-noise ratios tested
MU_GRID     = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]  # LMS step sizes (x tr(R))
NLMS_GRID   = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8]      # NLMS step sizes
FIG_DIR     = "figures"

rng = np.random.default_rng(SEED)   # the single random-number generator for the program


def cgauss(shape, var=1.0):
    """Complex Gaussian noise with total power `var`.
    Real and imaginary parts are independent, each carrying half the power."""
    return np.sqrt(var / 2) * (rng.standard_normal(shape)
                               + 1j * rng.standard_normal(shape))


# =====================================================================================
# STEP 1 -- THE RANDOM TEST SIGNAL
# =====================================================================================
def ar1_signal(trials, n, rho=RHO):
    """Smooth random signal (first-order autoregressive, "AR(1)").
    Each new sample = rho x previous sample + a little fresh randomness:
        s(n) = rho*s(n-1) + sqrt(1 - rho^2) * v(n)
    Neighboring samples are similar (correlation rho), so a filter can use the
    past to clean up the present. Average power is 1 from the very first sample."""
    s = np.empty((trials, n), dtype=complex)
    v = cgauss((trials, n))                  # the fresh randomness for every sample
    s[:, 0] = v[:, 0]                        # start already at full power
    g = np.sqrt(1 - rho ** 2)                # keeps the power at exactly 1
    for k in range(1, n):
        s[:, k] = rho * s[:, k - 1] + g * v[:, k]
    return s


def bpsk_symbols(trials, n):
    """Random data bits sent as +1 or -1 (BPSK), used for the bit-error-rate test."""
    return 2.0 * rng.integers(0, 2, size=(trials, n)) - 1.0


# =====================================================================================
# STEP 2 -- THE THREE CHANNELS
# Each function takes the clean signal and returns what the receiver sees.
# Share these with the Wiener and Kalman code so every filter faces the same damage.
# =====================================================================================
def channel_awgn(s, noise_var):
    """Additive white Gaussian noise: received = signal + random noise.
        r(n) = s(n) + v(n)"""
    return s + cgauss(s.shape, noise_var)


def channel_phase_drift(s, noise_var, phase_std=PHASE_STD):
    """Phase drift: the signal is rotated by an angle that wanders randomly,
    like a receiver clock that slowly slips, and then noise is added.
        r(n) = s(n) * exp(j*theta(n)) + v(n),   theta(n) = theta(n-1) + small step
    The angle is a random walk (Wiener process). Its spread grows over time,
    so this channel is NOT stationary."""
    theta0 = rng.uniform(-np.pi, np.pi, size=(s.shape[0], 1))       # random start angle
    steps = phase_std * rng.standard_normal(s.shape)                  # small random steps
    theta = theta0 + np.cumsum(steps, axis=1)                         # running total
    return s * np.exp(1j * theta) + cgauss(s.shape, noise_var)


def rayleigh_gain(trials, n, fd_t=FD_T):
    """Fading gain h(n): a complex number whose size and angle change slowly,
    like a mobile radio moving through reflections. Built the same way as the
    test signal, with smoothness a = J0(2*pi*fD*T) taken from Clarke's model
    (method of Baddour & Beaulieu, 2005)."""
    a = j0(2 * np.pi * fd_t)
    h = np.empty((trials, n), dtype=complex)
    q = cgauss((trials, n))
    h[:, 0] = q[:, 0]
    g = np.sqrt(1 - a ** 2)
    for k in range(1, n):
        h[:, k] = a * h[:, k - 1] + g * q[:, k]
    return h


def channel_rayleigh(s, noise_var, fd_t=FD_T):
    """Rayleigh fading: the signal is multiplied by the fading gain, then noise is
    added.  r(n) = h(n) * s(n) + v(n).  When |h| is small (a "deep fade") the
    signal almost disappears under the noise."""
    h = rayleigh_gain(*s.shape, fd_t=fd_t)
    return h * s + cgauss(s.shape, noise_var)


CHANNELS = {"AWGN": channel_awgn,
            "Phase drift": channel_phase_drift,
            "Rayleigh": channel_rayleigh}


# =====================================================================================
# STEP 3 -- THE FILTER'S INPUT WINDOW
# At time n the filter looks at the newest M received samples:
#     u(n) = [x(n), x(n-1), ..., x(n-M+1)]
# This step builds that window for every time n at once.
# =====================================================================================
def build_regressors(x, m):
    """Input: x with shape (trials, N).  Output: U with shape (trials, N, M),
    where U[:, n, k] is the sample from k steps ago (zero before the record starts)."""
    pad = np.zeros((x.shape[0], m - 1), dtype=x.dtype)   # zeros before time 0
    xp = np.concatenate([pad, x], axis=1)
    win = np.lib.stride_tricks.sliding_window_view(xp, m, axis=1)   # oldest .. newest
    return win[:, :, ::-1]                                          # newest first


# =====================================================================================
# STEP 4 -- THE LMS / NLMS ADAPTIVE FILTER
# This is the whole algorithm. Every sample it does five things:
#   (a) start with all weights at zero (only once, before the loop)
#   (b) make an output: a weighted sum of the samples in the window
#   (c) decide what the output SHOULD have been (the training signal)
#   (d) measure the error
#   (e) nudge every weight a little in the direction that shrinks the error
# The step size mu sets how big each nudge is: big = learns fast but jittery,
# small = smooth but slow. NLMS divides the nudge by the input power so the
# nudge stays the right size even when the signal gets very loud or very quiet.
# =====================================================================================
def lms(U, d, mu, normalized=False, eps=1e-6, pilot_mask=None, decide=None):
    """Complex LMS (Widrow, McCool & Ball, 1975) or NLMS (Nagumo & Noda, 1967).

    U          : input windows from build_regressors, shape (trials, N, M)
    d          : what the output should be (the clean signal or known symbols)
    mu         : step size. For NLMS use a value between 0 and 2.
    normalized : False = LMS, True = NLMS
    eps        : tiny number that stops NLMS dividing by zero
    pilot_mask : optional True/False list over time. True = the correct answer is
                 known at that sample (a "pilot"). When it is False the filter either
                 trusts its own decision (if `decide` is given) or skips learning.
    Returns the filter output y and the final weights w."""
    trials, n_samp, m = U.shape
    w = np.zeros((trials, m), dtype=complex)         # (a) all weights start at zero
    y = np.empty((trials, n_samp), dtype=complex)
    for n in range(n_samp):
        u = U[:, n, :]                               # the current input window
        y[:, n] = np.sum(np.conj(w) * u, axis=1)     # (b) output y = w^H u
        if pilot_mask is None or pilot_mask[n]:
            dn = d[:, n]                             # (c) known correct answer
        elif decide is None:
            continue                                 #     unknown: do not learn here
        else:
            dn = decide(y[:, n])                     #     unknown: trust own decision
        e = dn - y[:, n]                             # (d) error = wanted - produced
        if normalized:                               # NLMS: scale by input power
            step = mu / (eps + np.sum(np.abs(u) ** 2, axis=1))
        else:                                        # LMS: fixed step
            step = mu
        w += (step * np.conj(e))[:, None] * u        # (e) w <- w + mu * u * conj(e)
    return y, w


# =====================================================================================
# STEP 5 -- THEORY FORMULAS
# The simulation is only trustworthy if it agrees with theory where theory applies.
# =====================================================================================
def awgn_R(m, noise_var, rho=RHO):
    """Input correlation matrix R for signal + AWGN: how strongly each input sample
    is related to each other one. R[i,j] = rho^|i-j|, plus the noise power on
    the diagonal."""
    k = np.arange(m)
    return rho ** np.abs(k[:, None] - k[None, :]) + noise_var * np.eye(m)


def wiener_awgn(m, noise_var, rho=RHO):
    """Best possible fixed M-tap filter for the AWGN channel (the Wiener filter).
    Solves R w_o = p, where p[k] = rho^k measures how each input relates to the
    wanted sample. J_min is the smallest MSE any fixed filter of this length can get.
    Returns (w_o, J_min, trace of R)."""
    R = awgn_R(m, noise_var, rho)
    p = rho ** np.arange(m)
    w_o = np.linalg.solve(R, p)
    j_min = 1.0 - p @ w_o
    return w_o, j_min, np.trace(R)


def misadjustment_theory(R, mu):
    """Misadjustment = how much extra error LMS has above J_min, because its
    weights never sit perfectly still. Independence-theory formula:
        S = sum over eigenvalues lam of  mu*lam / (2 - mu*lam),   M = S / (1 - S)
    For small mu this is about mu * trace(R) / 2."""
    lam = np.linalg.eigvalsh(R)
    S = np.sum(mu * lam / (2 - mu * lam))
    return S / (1 - S)


def lms_steady_state_theory(j_min, trR, mu, R=None):
    """Predicted final LMS error: J(inf) = J_min * (1 + misadjustment).
    Uses the exact formula when R is given, otherwise the small-step shortcut."""
    mis = misadjustment_theory(R, mu) if R is not None else mu * trR / 2
    return j_min * (1 + mis)


def lms_tracking_theory(j_min, trR, trQ, mu):
    """Predicted LMS error when the best weights keep moving (a random walk with
    step power trQ). Two penalties pull in opposite directions:
        jitter penalty  grows with mu   ->  0.5 * mu * J_min * trace(R)
        lag penalty     shrinks with mu ->  0.5 * trQ / mu
    The best step size balances the two."""
    return j_min + 0.5 * (mu * j_min * trR + trQ / mu)


def qfunc(x):
    """Gaussian tail probability Q(x): chance a standard normal value exceeds x."""
    return 0.5 * erfc(x / np.sqrt(2))


def ber_bpsk_awgn(ebn0):
    """Theoretical BPSK bit error rate on AWGN with perfect phase knowledge."""
    return qfunc(np.sqrt(2 * ebn0))


def ber_bpsk_rayleigh(ebn0):
    """Theoretical BPSK bit error rate on Rayleigh fading with perfect channel knowledge."""
    return 0.5 * (1 - np.sqrt(ebn0 / (1 + ebn0)))


def ljung_box(e, lags=20):
    """Ljung-Box test (1978): is a sequence white (no memory)? Adds up its squared
    autocorrelations over `lags` steps. A small p-value means NOT white.
    Returns (Q statistic, p-value)."""
    e = e - e.mean()
    n = len(e)
    r0 = np.vdot(e, e).real
    r = np.array([np.vdot(e[:-k], e[k:]).real / r0 for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1)))
    return q, 1 - chi2.cdf(q, lags)


def steady_mse(y, s, frac=0.5):
    """Average squared error |s - y|^2 over the last half of the record (after the
    filter has settled), averaged across all trials."""
    start = int(len(s[0]) * (1 - frac))
    return np.mean(np.abs(s[:, start:] - y[:, start:]) ** 2)


def db(x):
    """Convert a power ratio to decibels."""
    return 10 * np.log10(x)


# =====================================================================================
# STEP 6 -- EXPERIMENT A: LEARNING CURVES AND MISADJUSTMENT (figure 1)
# Watch the error fall as the filter learns, for three step sizes, and check the
# final level against theory.
# =====================================================================================
def experiment_learning_curves(snr_db=10, n=8000, trials=200,
                               norm_steps=(0.02, 0.1, 0.25)):
    noise_var = 10 ** (-snr_db / 10)                 # SNR in dB -> noise power
    w_o, j_min, trR = wiener_awgn(M_TAPS, noise_var)
    R = awgn_R(M_TAPS, noise_var)
    s = ar1_signal(trials, n)
    U = build_regressors(channel_awgn(s, noise_var), M_TAPS)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    rows = []
    for i, ns in enumerate(norm_steps):
        mu = ns / trR                                # step size scaled by input power
        y, _ = lms(U, s, mu)
        curve = np.mean(np.abs(s - y) ** 2, axis=0)  # average error at each time step
        smooth = np.convolve(curve, np.ones(25) / 25, mode="valid")   # light smoothing
        shade = 0.35 + 0.3 * i
        ax.plot(np.arange(len(smooth)) + 12, db(smooth),
                color=(0.1, 0.3, 0.7, shade), lw=1.3, label=f"LMS, mu*tr(R) = {ns}")
        j_th = lms_steady_state_theory(j_min, trR, mu, R)
        ax.axhline(db(j_th), color=(0.1, 0.3, 0.7, shade), ls="--", lw=0.9)
        rows.append((ns, mu, db(steady_mse(y, s)), db(j_th)))
    ax.axhline(db(j_min), color="k", lw=1.0, label=f"Wiener J_min = {db(j_min):.2f} dB")
    ax.set_xlabel("Sample n")
    ax.set_ylabel("Ensemble MSE (dB)")
    ax.set_title(f"LMS learning curves, AWGN, SNR = {snr_db} dB, M = {M_TAPS}\n"
                 f"(dashed = independence theory J_min(1 + M))")
    ax.set_xlim(0, n)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_learning_curves_awgn.png"), dpi=150)
    plt.close(fig)
    return rows, j_min


def experiment_misadjustment(snr_db=10, n=12000, trials=200, rhos=(0.0, 0.5, 0.95),
                             norm_steps=(0.05, 0.1, 0.25)):
    """Compare simulated and theoretical misadjustment for signals from pure noise
    (rho = 0) to very smooth (rho = 0.95). The theory assumes each input window is
    unrelated to the last one; the smooth signal shows what happens when that is
    false."""
    noise_var = 10 ** (-snr_db / 10)
    table = []
    for rho in rhos:
        _, j_min, trR = wiener_awgn(M_TAPS, noise_var, rho)
        R = awgn_R(M_TAPS, noise_var, rho)
        s = ar1_signal(trials, n, rho)
        U = build_regressors(channel_awgn(s, noise_var), M_TAPS)
        for ns in norm_steps:
            y, _ = lms(U, s, ns / trR)
            m_sim = steady_mse(y, s) / j_min - 1     # extra error, as a fraction
            table.append((rho, ns, 100 * m_sim,
                          100 * misadjustment_theory(R, ns / trR), 100 * ns / 2))
    return table


# =====================================================================================
# STEP 7 -- EXPERIMENT B: ERROR VERSUS SNR ON EVERY CHANNEL (figure 2)
# For a fair comparison each filter gets its best step size at every point.
# =====================================================================================
def best_over_mu(U, s, trR, normalized):
    """Try every step size on the grid and keep the one with the lowest error."""
    best = (np.inf, None)
    for ns in (NLMS_GRID if normalized else MU_GRID):
        mu = ns if normalized else ns / trR
        y, _ = lms(U, s, mu, normalized=normalized)
        mse = steady_mse(y, s)
        if mse < best[0]:
            best = (mse, ns)
    return best


def experiment_mse_vs_snr():
    results = {name: {"raw": [], "lms": [], "nlms": [], "lms_mu": [], "nlms_mu": [],
                      "wiener": []} for name in CHANNELS}
    for snr_db in SNR_DB_LIST:
        noise_var = 10 ** (-snr_db / 10)
        _, j_min, trR = wiener_awgn(M_TAPS, noise_var)
        for name, chan in CHANNELS.items():
            s = ar1_signal(N_TRIALS, N_SAMPLES)
            x = chan(s, noise_var)
            U = build_regressors(x, M_TAPS)
            r = results[name]
            r["raw"].append(steady_mse(x, s))        # baseline: no filter at all
            mse, ns = best_over_mu(U, s, trR, normalized=False)
            r["lms"].append(mse); r["lms_mu"].append(ns)
            mse, ns = best_over_mu(U, s, trR, normalized=True)
            r["nlms"].append(mse); r["nlms_mu"].append(ns)
            r["wiener"].append(j_min)                # best fixed filter on AWGN
        print(f"  SNR {snr_db:2d} dB done")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, name in zip(axes, CHANNELS):
        r = results[name]
        ax.plot(SNR_DB_LIST, db(r["raw"]), "o-", color="0.6", label="No filter (r(n) as is)")
        ax.plot(SNR_DB_LIST, db(r["lms"]), "s-", color="tab:blue", label="LMS (tuned mu)")
        ax.plot(SNR_DB_LIST, db(r["nlms"]), "^--", color="tab:blue", alpha=0.6,
                label="NLMS (tuned mu)")
        ax.plot(SNR_DB_LIST, db(r["wiener"]), "k:", label="FIR Wiener J_min (AWGN bound)")
        ax.set_title(name)
        ax.set_xlabel("SNR (dB)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Steady-state MSE (dB)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"LMS signal estimation, M = {M_TAPS} taps, AR(1) signal rho = {RHO}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_mse_vs_snr.png"), dpi=150)
    plt.close(fig)
    return results


# =====================================================================================
# STEP 8 -- EXPERIMENT C: ERROR VERSUS STEP SIZE (figure 3)
# On a moving channel, too small a step lags behind and too large a step jitters.
# This sweep finds the sweet spot and compares it with the tracking formula.
# =====================================================================================
def experiment_mse_vs_mu(snr_db=20):
    noise_var = 10 ** (-snr_db / 10)
    w_o, j_min, trR = wiener_awgn(M_TAPS, noise_var)
    steps = np.logspace(-3, np.log10(0.3), 13)       # 13 step sizes, 0.001 to 0.3
    # any error above 0 dB means the filter blew up; leave those points blank
    ok = lambda v: np.where(np.asarray(v) < 1.0, np.asarray(v), np.nan)
    curves = {}
    for name, chan in CHANNELS.items():
        s = ar1_signal(N_TRIALS, N_SAMPLES)
        U = build_regressors(chan(s, noise_var), M_TAPS)
        curves[name] = [steady_mse(lms(U, s, ns / trR)[0], s) for ns in steps]
    mus = steps / trR
    # Theory for phase drift: the best weights must rotate with the phase, so each
    # sample they move by about (phase step) x (weight size). That gives the
    # "lag" power trQ = PHASE_STD^2 * ||w_awgn||^2 used in the tracking formula.
    trQ = PHASE_STD ** 2 * np.sum(np.abs(w_o) ** 2)
    th_track = lms_tracking_theory(j_min, trR, trQ, mus)
    R = awgn_R(M_TAPS, noise_var)
    th_stat = np.array([lms_steady_state_theory(j_min, trR, m, R) for m in mus])
    mu_opt = np.sqrt(trQ / (j_min * trR))           # step where jitter = lag
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.semilogx(steps, db(ok(curves["AWGN"])), "o-", color="0.55", label="AWGN (sim)")
    ax.semilogx(steps, db(th_stat), ":", color="0.55", label="AWGN independence theory")
    ax.semilogx(steps, db(ok(curves["Phase drift"])), "s-", color="tab:blue",
                label="Phase drift (sim)")
    ax.semilogx(steps, db(th_track), "--", color="tab:blue",
                label="Phase-drift tracking theory")
    ax.semilogx(steps, db(ok(curves["Rayleigh"])), "^-", color="tab:blue", alpha=0.45,
                label="Rayleigh (sim)")
    ax.set_ylim(-22, -6)
    ax.axvline(mu_opt * trR, color="tab:blue", lw=0.8, alpha=0.6)
    ax.text(mu_opt * trR * 0.97, -6.8, "theory mu_opt", color="tab:blue", fontsize=8,
            ha="right")
    ax.text(0.0011, -21.3, "Missing points = some trials diverged (MSE > 0 dB)",
            fontsize=7.5, color="0.4")
    ax.set_xlabel("Normalised step size  mu * tr(R)")
    ax.set_ylabel("Steady-state MSE (dB)")
    ax.set_title(f"Gradient noise vs lag: MSE against step size, SNR = {snr_db} dB\n"
                 f"(MSE over samples {N_SAMPLES // 2}-{N_SAMPLES}; "
                 f"small steps have not fully converged)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_mse_vs_mu.png"), dpi=150)
    plt.close(fig)
    best = {name: steps[int(np.argmin(c))] for name, c in curves.items()}
    return best, mu_opt * trR, steps, curves


# =====================================================================================
# STEP 9 -- EXPERIMENT D: BIT ERROR RATE (figure 4) AND A STABILITY CHECK
# =====================================================================================
def experiment_ber(ebn0_db_list=range(0, 31, 3), n=20000, trials=40, pilot_every=5,
                   mu_tilde=0.5):
    """Send +/-1 data bits through each channel. A ONE-weight NLMS filter (a flat
    channel only needs one gain and one phase correction) learns from known
    "pilot" bits, one in every `pilot_every`, and holds its setting between them.
    Bit errors are counted on the data bits only, after the first 10% of the burst."""
    pilot_mask = (np.arange(n) % pilot_every) == 0   # True on every 5th bit
    ber = {name: [] for name in CHANNELS}
    ber_raw_phase = []
    ebn0_db_list = list(ebn0_db_list)
    data = ~pilot_mask                               # the bits we actually score
    data[: n // 10] = False                          # skip the start-up period
    for ebn0_db in ebn0_db_list:
        n0 = 10 ** (-ebn0_db / 10)                   # noise power for this Eb/N0
        for name, chan in CHANNELS.items():
            b = bpsk_symbols(trials, n)
            x = chan(b.astype(complex), n0)
            y, _ = lms(build_regressors(x, 1), b.astype(complex), mu_tilde,
                       normalized=True, eps=n0, pilot_mask=pilot_mask, decide=None)
            # a bit is wrong when the sign of the output disagrees with the sent bit
            ber[name].append(np.mean(np.sign(y[:, data].real) != b[:, data]))
            if name == "Phase drift":                # also score "no correction"
                ber_raw_phase.append(np.mean(np.sign(x[:, data].real) != b[:, data]))
    e = 10 ** (np.array(ebn0_db_list) / 10)
    clip = lambda v: np.where(np.asarray(v) > 0, v, np.nan)   # hide zero-error points
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.semilogy(ebn0_db_list, ber_bpsk_awgn(e), "k-", lw=1,
                label="Theory: coherent BPSK, AWGN")
    ax.semilogy(ebn0_db_list, ber_bpsk_rayleigh(e), "k--", lw=1,
                label="Theory: coherent BPSK, Rayleigh")
    ax.semilogy(ebn0_db_list, clip(ber["AWGN"]), "o", ms=9, mfc="none", color="0.3",
                label="NLMS, AWGN")
    ax.semilogy(ebn0_db_list, clip(ber["Phase drift"]), "s-", color="tab:blue",
                label="NLMS, phase drift")
    ax.semilogy(ebn0_db_list, clip(ber_raw_phase), "x:", color="0.6",
                label="No correction, phase drift")
    ax.semilogy(ebn0_db_list, clip(ber["Rayleigh"]), "^-", color="tab:blue", alpha=0.5,
                label="NLMS, Rayleigh")
    ax.set_ylim(1e-6, 1)
    ax.text(0.3, 1.6e-6, f"Points with 0 errors in {trials * data.sum():,} bits "
            f"are not drawn", fontsize=7.5, color="0.4")
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Bit error rate")
    ax.set_title(f"BER with pilot-aided one-tap NLMS (1 pilot every {pilot_every} symbols)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_ber.png"), dpi=150)
    plt.close(fig)
    return ebn0_db_list, ber, ber_raw_phase


def experiment_stability(snr_db=10, n=4000, trials=300,
                         steps=(0.1, 0.2, 0.3, 0.4, 0.6, 1.0)):
    """How often does the filter blow up as the step size grows? Counts the share of
    trials whose error ends above 0 dB. Textbooks allow steps up to 2 (x tr(R));
    Feuer & Weinstein (1985) showed the real limit for Gaussian data is lower."""
    noise_var = 10 ** (-snr_db / 10)
    _, _, trR = wiener_awgn(M_TAPS, noise_var)
    s = ar1_signal(trials, n)
    U = build_regressors(channel_awgn(s, noise_var), M_TAPS)
    out = []
    with np.errstate(all="ignore"):                  # blown-up trials overflow; that's ok
        for ns in steps:
            y, _ = lms(U, s, ns / trR)
            per_trial = np.mean(np.abs(s[:, n // 2:] - y[:, n // 2:]) ** 2, axis=1)
            yn, _ = lms(U, s, ns, normalized=True)   # NLMS with the same nominal step
            per_trial_n = np.mean(np.abs(s[:, n // 2:] - yn[:, n // 2:]) ** 2, axis=1)
            bad = lambda m: np.mean(~np.isfinite(m) | (m > 1.0))
            out.append((ns, bad(per_trial), bad(per_trial_n)))
    return out


# #####################################################################################
#
#                         STAGE 2 -- REAL SIGNALS (AUDIO AND IMAGES)
#
# Stage 1 used signals the program made itself, so the clean signal was always known
# and LMS could be trained on it. Real recordings are different in three ways, and
# each step below deals with one of them:
#   * the type of noise is not known in advance        -> STEP 12 measures it
#   * the clean signal is not available for training   -> STEP 13 trains without it
#   * the error cannot be computed without the clean   -> STEP 14 scores both cases
#     signal
# #####################################################################################

# =====================================================================================
# STEP 10 -- REAL-SIGNAL SETTINGS, FILE LOADING AND BUILT-IN TEST SIGNALS
# If you do not pass your own files, the program builds a speech-like test clip and
# a test picture so that Stage 2 always runs. Replace them with real files for the
# final report (see the command-line options at the top of this file).
# =====================================================================================
FS_AUDIO        = 8000     # audio sample rate used for the built-in clip (samples/s)
AUDIO_SNR_DB    = 5        # how loud the added noise is, relative to the speech
IMAGE_NOISE_STD = 0.10     # standard deviation of added image noise (pixels 0..1)
SP_FRACTION     = 0.05     # share of pixels hit by salt-and-pepper noise
AUDIO_TAPS      = 16       # neighbors on EACH side used by the audio predictor
ANC_TAPS        = 32       # taps on the noise-reference microphone (noise cancelling)
NOTCH_BW_HZ     = 10       # width of each hum notch, in Hz (sets the notch step size)
IMAGE_RADIUS    = 2        # image filter looks at a (2r+1) x (2r+1) neighborhood
STAGE2_MU_GRID  = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]  # NLMS steps tried

rng2 = np.random.default_rng(SEED + 1)   # separate generator: Stage 1 numbers never change


def load_audio(path):
    """Read a .wav file and return (samples as floats scaled to a peak of 0.5, rate).
    Stereo files are averaged to one channel."""
    from scipy.io import wavfile
    fs, x = wavfile.read(path)
    x = x.astype(float)
    if x.ndim == 2:
        x = x.mean(axis=1)
    x -= x.mean()
    return 0.5 * x / np.max(np.abs(x)), fs


def load_image(path):
    """Read a picture (.png; .jpg needs the Pillow package) and return a grayscale
    array with values from 0 (black) to 1 (white)."""
    img = plt.imread(path).astype(float)
    if img.ndim == 3:                                   # color -> gray
        img = img[..., :3] @ np.array([0.299, 0.587, 0.114])
    if img.max() > 1.0:                                 # 8-bit files store 0..255
        img = img / 255.0
    return np.clip(img, 0.0, 1.0)


def demo_audio(fs=FS_AUDIO, dur=4.0):
    """A speech-like test clip: voiced 'syllables' (a buzzing source with a changing
    pitch, shaped by vowel-like resonances) separated by short pauses. The pauses
    matter: they are where the noise can be observed on its own.
    This is a stand-in for a real recording, not real speech."""
    t = np.arange(int(fs * dur)) / fs
    f0 = 130 + 25 * np.sin(2 * np.pi * 0.7 * t)              # pitch wanders 105-155 Hz
    phase = 2 * np.pi * np.cumsum(f0) / fs
    vowels = [(700, 1200, 2500), (300, 2300, 3000), (500, 900, 2400), (400, 1900, 2600)]
    env = np.zeros_like(t)
    formants = np.zeros((len(t), 3))
    start, k = 0.10, 0
    while start < dur - 0.3:                                  # syllables and pauses
        length = rng2.uniform(0.22, 0.34)
        idx = (t >= start) & (t < start + length)
        env[idx] = np.sin(np.pi * (t[idx] - start) / length) ** 0.6
        formants[idx] = vowels[k % len(vowels)]
        start += length + rng2.uniform(0.12, 0.20)
        k += 1
    s = np.zeros_like(t)
    for h in range(1, 40):                                    # harmonics of the pitch
        f = h * f0
        amp = sum(np.exp(-((f - formants[:, i]) / 150.0) ** 2) * (0.8 ** i)
                  for i in range(3)) + 0.02
        s += np.where(f < fs / 2, amp, 0.0) * np.sin(h * phase) / h ** 0.3
    s *= env
    return 0.5 * s / np.max(np.abs(s)), fs


def demo_image(n=256):
    """A test picture with the features that matter for denoising: smooth shading,
    sharp edges, a fine texture and thin lines. A stand-in for a real photograph."""
    from scipy.ndimage import gaussian_filter
    y, x = np.mgrid[0:n, 0:n] / n
    img = 0.25 + 0.35 * (x + y) / 2                               # smooth shading
    img[(x - 0.32) ** 2 + (y - 0.30) ** 2 < 0.16 ** 2] = 0.85      # bright disc
    img[(y > 0.60) & (y < 0.86) & (x > 0.10) & (x < 0.42)] = 0.10  # dark block
    tex = (x > 0.55) & (x < 0.90) & (y > 0.55) & (y < 0.90)        # fine texture
    img[tex] = 0.5 + 0.25 * np.sin(2 * np.pi * x[tex] * n / 12) * np.sin(
        2 * np.pi * y[tex] * n / 16)
    img += 0.15 * np.exp(-((x - 0.75) ** 2 + (y - 0.22) ** 2) / 0.01)  # soft blob
    for r in (0.06, 0.08, 0.10):                                   # thin lines
        img[np.abs(y - (0.12 + r * 3)) < 0.004] = 0.95
    return np.clip(gaussian_filter(img, 0.7), 0.0, 1.0)


# =====================================================================================
# STEP 11 -- ADDING KNOWN NOISE
# Starting from a clean signal and adding noise ourselves is the controlled case:
# we know the noise type and we keep the clean copy, so the true error can be
# measured. The filter is still NOT given the clean copy (STEP 13).
# =====================================================================================
def scale_to_snr(s, n, snr_db):
    """Scale noise n so that signal power / noise power equals snr_db."""
    return n * np.sqrt(np.mean(s ** 2) / np.mean(n ** 2) / 10 ** (snr_db / 10))


def add_noise_audio(s, kind, snr_db=AUDIO_SNR_DB, fs=FS_AUDIO):
    """Add one kind of noise to a clean clip. Returns (noisy clip, noise reference).
      "white"   broadband hiss, every frequency equally strong
      "colored" low rumble (white noise passed through a low-pass AR(1) filter)
      "hum"     60 Hz mains hum and its harmonics, plus a little hiss
    For white and colored noise a second microphone is simulated: it hears the
    same noise source, but through a different acoustic path, and none of the
    speech. Real noise-cancelling headsets and Widrow's adaptive noise canceller [1]
    work this way. Hum has no reference: it is removed with one microphone."""
    from scipy.signal import lfilter
    N = len(s)
    if kind == "hum":
        t = np.arange(N) / fs
        drift = 0.3 * np.sin(2 * np.pi * 0.2 * t)               # mains frequency wobbles
        hum = sum(a * np.sin(2 * np.pi * k * (60 + drift) * t + p)
                  for k, a, p in ((1, 1.0, 0.3), (2, 0.5, 1.1), (3, 0.3, 2.0)))
        hiss = 0.05 * rng2.standard_normal(N)
        return s + scale_to_snr(s, hum + hiss, snr_db), None
    v = rng2.standard_normal(N)                                  # the noise source
    if kind == "colored":
        v = lfilter([np.sqrt(1 - 0.9 ** 2)], [1, -0.9], v)
    if kind == "white":                    # short delay only, so the noise stays white
        path = np.array([0.0, 0.0, 1.0])
    else:                                  # a room-like path that also shapes the noise
        path = np.array([0.0, 0.0, 0.9, 0.45, -0.25, 0.12, 0.05])
    n = scale_to_snr(s, lfilter(path, 1, v), snr_db)
    ref = v + 0.03 * np.std(v) * rng2.standard_normal(N)        # source -> reference mic
    return s + n, ref


def add_noise_image(img, kind):
    """Add Gaussian noise or salt-and-pepper (random black and white pixels)."""
    if kind == "gaussian":
        return img + IMAGE_NOISE_STD * rng2.standard_normal(img.shape)
    out = img.copy()
    hit = rng2.random(img.shape) < SP_FRACTION
    out[hit] = rng2.integers(0, 2, size=hit.sum()).astype(float)
    return out


# =====================================================================================
# STEP 12 -- IDENTIFYING THE NOISE TYPE
# The rule: look at a stretch that contains noise and no signal, then ask four
# questions of it.
#   1. Is the spectrum flat?                spectral flatness (1 = perfectly flat)
#   2. Are there spikes at fixed frequencies?  peaks in the Welch spectrum [13]
#   3. Is it white (no memory)?             Ljung-Box test, from Stage 1 [12], plus
#                                           the largest autocorrelation over 20 lags
#   4. Is it Gaussian, or spiky?            excess kurtosis and the D'Agostino-Pearson
#                                           normality test [14]
# The answers pick the LMS set-up in STEP 13.
# =====================================================================================
def quiet_mask_audio(x, fs, frame_ms=20, pct=10, margin=1.35):
    """Mark the pauses: 20 ms frames whose energy is within 1.3 dB (a factor of
    1.35) of the quietest 10 percent. Those frames hold only noise; a looser
    threshold lets the edges of words in and makes white noise look colored."""
    fl = int(fs * frame_ms / 1000)
    nf = len(x) // fl
    e = np.mean(x[: nf * fl].reshape(nf, fl) ** 2, axis=1)
    quiet = e <= margin * np.percentile(e, pct)
    mask = np.zeros(len(x), dtype=bool)
    mask[: nf * fl] = np.repeat(quiet, fl)
    return mask


def flat_patch_residual(img, block=16, keep=0.15):
    """Find the flattest 16 x 16 blocks of a picture (lowest variation), remove each
    block's own average, and return what is left: that is mostly noise.
    Blocks are read along rows so the result is one long sequence."""
    H, W = (img.shape[0] // block) * block, (img.shape[1] // block) * block
    b = img[:H, :W].reshape(H // block, block, W // block, block).swapaxes(1, 2)
    b = b.reshape(-1, block, block)
    var = b.var(axis=(1, 2))
    flat = b[np.argsort(var)[: max(4, int(keep * len(b)))]]
    resid = flat - flat.mean(axis=(1, 2), keepdims=True)
    return resid.reshape(-1)


def spectral_peaks(f, pxx, thresh_db=10.0, width=15):
    """Frequencies where the spectrum stands more than 10 dB above its local
    median: fixed-frequency interference such as hum. Each peak's frequency is
    refined between bins by fitting a parabola through the top three points."""
    from scipy.ndimage import median_filter
    base = median_filter(pxx, size=width, mode="nearest")
    ratio = 10 * np.log10(pxx / base)
    peaks = []
    for i in range(1, len(pxx) - 1):
        if ratio[i] > thresh_db and pxx[i] >= pxx[i - 1] and pxx[i] >= pxx[i + 1]:
            a, b, g = np.log(pxx[i - 1]), np.log(pxx[i]), np.log(pxx[i + 1])
            shift = 0.5 * (a - g) / (a - 2 * b + g)
            peaks.append(float(f[i] + shift * (f[1] - f[0])))
    return peaks


def characterize_noise(v, fs=1.0, max_len=16000):
    """Answer the four questions above for a noise-only sequence v and give it a
    label. Returns a dictionary of the measurements and the label."""
    from scipy.signal import welch
    from scipy.stats import kurtosis, normaltest
    v = np.asarray(v, dtype=float)[:max_len]
    v = v - v.mean()
    f, pxx = welch(v, fs=fs, nperseg=min(2048, len(v) // 4))
    pxx = pxx[1:]; f = f[1:]                                     # drop the DC bin
    flatness = np.exp(np.mean(np.log(pxx))) / np.mean(pxx)
    peaks = spectral_peaks(f, pxx)
    kurt = kurtosis(v)                                           # 0 for a Gaussian
    # The normality test assumes independent samples. Colored noise is not, so it
    # is tested on every k-th sample, k = lag where the correlation falls below 0.1.
    r1 = np.dot(v[:-1], v[1:]) / np.dot(v, v)
    k = int(np.ceil(np.log(0.1) / np.log(r1))) if 0.1 < r1 < 1 else 1
    _, p_norm = normaltest(v[::k])
    q, p_white = ljung_box(v[:4000], lags=20)
    # With thousands of samples Ljung-Box flags even tiny correlations. A noise
    # whose autocorrelations all stay below 0.1 has almost nothing a predictor
    # could use, so it is treated as white in practice.
    max_r = max(abs(np.dot(v[:-k], v[k:]) / np.dot(v, v)) for k in range(1, 21))
    white = p_white > 0.01 or max_r < 0.1
    if kurt > 3.0:
        label = "impulsive (spiky, non-Gaussian)"
    elif peaks:
        label = "tonal (hum or interference)"
    elif white:
        label = "white Gaussian" if p_norm > 0.01 else "white, non-Gaussian"
    else:
        label = "colored Gaussian" if p_norm > 0.01 else "colored, non-Gaussian"
    return dict(flatness=flatness, peaks=peaks, kurtosis=kurt, p_normal=p_norm,
                lb_q=q, p_white=p_white, max_r=max_r, label=label, f=f, pxx=pxx, v=v)


# =====================================================================================
# STEP 13 -- LMS SET-UPS THAT DO NOT NEED THE CLEAN SIGNAL
# In Stage 1 the training signal d(n) was the clean signal. In a real recording it
# is not available, so d(n) must come from something we DO have:
#
#   Noise type found   LMS set-up                 input u(n)              d(n)       output
#   -----------------  -------------------------  ----------------------  ---------  ------
#   any, with a        adaptive noise canceller   reference-mic samples   noisy mic  e(n)
#   noise-only mic     (Widrow et al. [1])
#   white              neighbor predictor         neighbors of x(n),      x(n)       y(n)
#                      ("noise as its own          not x(n) itself
#                       reference")
#   tonal (hum)        adaptive notch: reference  sine and cosine at       x(n)       e(n)
#                      made from the hum           each hum frequency
#                      frequencies found in STEP 12 (Widrow et al. [1])
#
# Why the neighbor predictor works: white noise in x(n) is unrelated to the noise in
# its neighbors, so the best prediction of x(n) from the neighbors is also the best
# estimate of the clean s(n). The prediction error power then equals the error to
# the clean signal plus the (constant) noise power, so it can be minimized - and the
# step size tuned - using only the noisy data. For colored noise this breaks: the
# neighbors also predict the noise. That is why the noise type must be identified
# first. A last step blends the prediction with the noisy sample, weighted by the
# noise power measured in STEP 12 (see blend_with_input).
# =====================================================================================
def neighbor_regressors_1d(x, k, include_center=False):
    """Window of k samples on each side of x(n), leaving x(n) itself out unless
    include_center is True. Offline processing, so future samples may be used.
    Returns shape (1, N, 2k) or (1, N, 2k + 1)."""
    xp = np.concatenate([np.zeros(k), x, np.zeros(k)])
    win = np.lib.stride_tricks.sliding_window_view(xp, 2 * k + 1)
    if not include_center:
        win = np.delete(win, k, axis=1)
    return win[None, :, :].astype(complex)


def neighbor_regressors_2d(img, r, include_center=False):
    """Same idea for a picture: the (2r+1) x (2r+1) neighborhood of each pixel.
    Pixels are visited in a 'snake' order (left to right, then right to left on
    the next row) so the filter never jumps from one edge of the picture to the
    other. Returns (U with shape (1, H*W, taps), order used to undo the snake)."""
    H, W = img.shape
    pad = np.pad(img, r, mode="reflect")
    cols = []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0 and not include_center:
                continue
            cols.append(pad[r + dy: r + dy + H, r + dx: r + dx + W])
    stack = np.stack(cols, axis=-1)                      # (H, W, taps)
    order = np.arange(H * W).reshape(H, W)
    order[1::2] = order[1::2, ::-1]                      # reverse every other row
    order = order.reshape(-1)
    return stack.reshape(H * W, -1)[order][None, :, :].astype(complex), order


def best_by(run, score, grid=STAGE2_MU_GRID):
    """Try every step size, keep the one with the lowest score.
    `score` must use only data we really have (see each caller)."""
    best = None
    for mu in grid:
        out = run(mu)
        sc = score(out)
        if np.isfinite(sc) and (best is None or sc < best[0]):
            best = (sc, mu, out)
    return best[2], best[1]


def blend_with_input(x, y, noise_var):
    """The prediction y and the noisy sample x are two estimates of s(n) whose
    errors are unrelated. Their error powers are A = E[(x - y)^2] - noise_var (for y)
    and noise_var (for x), both observable. Weighting each by the other's error
    power gives the minimum-error combination:
        s_hat = y + A / (A + noise_var) * (x - y)"""
    A = max(np.mean((x - y) ** 2) - noise_var, 0.0)
    return y + A / (A + noise_var) * (x - y)


def lms_predictor_audio(x, noise_var=None, k=AUDIO_TAPS):
    """One microphone, white noise: predict each sample from its neighbors, then
    blend with the noisy sample if the noise power (from the pauses) is given.
    Step size chosen by the smallest prediction error, which is observable."""
    U = neighbor_regressors_1d(x, k)
    d = x[None, :].astype(complex)
    run = lambda mu: lms(U, d, mu, normalized=True)[0][0].real
    y, mu = best_by(run, lambda y: np.mean((x - y)[len(x) // 4:] ** 2))
    return (blend_with_input(x, y, noise_var) if noise_var else y), mu


def lms_noise_canceller(x, ref, m=ANC_TAPS):
    """Two microphones: learn how the noise travels from the reference mic to the
    main mic, and subtract it. Output is the error e(n) = x(n) - y(n).
    Step size chosen by the lowest total output power. The speech is unrelated to
    the reference, so output power = speech power + leftover noise, and the
    smallest output means the least leftover noise (Widrow et al. [1]).
    The step is capped at 0.05: the filter's time constant, about m / mu samples,
    must stay longer than the 50-100 ms over which speech changes, or the filter
    starts following - and removing - the speech itself."""
    U = build_regressors(ref[None, :].astype(complex), m)
    d = x[None, :].astype(complex)
    run = lambda mu: x - lms(U, d, mu, normalized=True)[0][0].real
    return best_by(run, lambda e: np.mean(e[len(x) // 4:] ** 2),
                   grid=[g for g in STAGE2_MU_GRID if g <= 0.05])


def lms_hum_canceller(x, freqs, fs, bw_hz=NOTCH_BW_HZ):
    """One microphone, hum: Widrow's adaptive notch [1]. The program makes its own
    reference - a sine and a cosine at every hum frequency found in STEP 12 - and
    LMS learns the amplitude and phase of each, then subtracts them. Two weights
    per frequency; the weights keep turning slowly, which absorbs small errors in
    the frequency and the slow wobble of real mains hum.
    The step size is not tuned; it is set by the notch width. The width grows in
    proportion to the step [1]; with NLMS and K frequencies it is about
        width (Hz) = mu * fs / (2 * pi * K),   so   mu = 2 * pi * K * width / fs.
    10 Hz is several times the error in the measured hum frequency, yet narrow
    next to the ~100 Hz spacing of speech harmonics."""
    mu = 2 * np.pi * len(freqs) * bw_hz / fs
    t = np.arange(len(x)) / fs
    cols = []
    for f in freqs:
        cols += [np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)]
    U = np.stack(cols, axis=-1)[None, :, :].astype(complex)
    e = x - lms(U, x[None, :].astype(complex), mu, normalized=True)[0][0].real
    return e, round(mu, 4)


def lms_predictor_image(img, r=IMAGE_RADIUS):
    """Neighbor predictor for pictures. The step size is chosen by the smallest
    prediction error, which is observable. (The audio blend is not used here: on
    pictures it raised PSNR by under 0.1 dB but lowered SSIM, because it puts
    back fine-grained noise that the eye notices.)"""
    U, order = neighbor_regressors_2d(img, r)
    d = img.reshape(-1)[order][None, :].astype(complex)
    def run(mu):
        y = np.empty(img.size)
        y[order] = lms(U, d, mu, normalized=True)[0][0].real
        return y.reshape(img.shape)
    return best_by(run, lambda y: np.mean((img - y) ** 2))


def lms_oracle_audio(x, s, k=AUDIO_TAPS):
    """Upper bound only: train on the clean clip, as in Stage 1. A real system cannot
    do this; it shows how much the 'no clean signal' set-ups give up."""
    U = neighbor_regressors_1d(x, k, include_center=True)
    run = lambda mu: lms(U, s[None, :].astype(complex), mu, normalized=True)[0][0].real
    return best_by(run, lambda y: np.mean((s - y) ** 2))


def lms_oracle_image(img, clean, r=IMAGE_RADIUS):
    """Upper bound for pictures: trained on the clean picture."""
    U, order = neighbor_regressors_2d(img, r, include_center=True)
    d = clean.reshape(-1)[order][None, :].astype(complex)
    def run(mu):
        y = np.empty(img.size)
        y[order] = lms(U, d, mu, normalized=True)[0][0].real
        return y.reshape(img.shape)
    return best_by(run, lambda y: np.mean((clean - y) ** 2))


# =====================================================================================
# STEP 14 -- SCORING: ONE SET OF METRICS FOR EVERY FILTER
# Pass any filter's output to these functions (LMS, Wiener or Kalman) so that all
# three are judged the same way.
#   With a clean copy (added-noise case):
#     audio  SNR improvement and segmental SNR (average over 20 ms frames)
#     image  PSNR and SSIM (structural similarity, Wang et al. [15])
#   Without a clean copy (noise already in the recording):
#     audio  noise reduction in the pauses (how much quieter the noise-only parts got)
#     image  noise level left in the flat areas
# =====================================================================================
def snr_db(clean, est):
    return 10 * np.log10(np.sum(clean ** 2) / np.sum((clean - est) ** 2))


def seg_snr_db(clean, est, fs, frame_ms=20):
    """Average SNR over 20 ms frames that contain speech, each clipped to
    -10..35 dB, the usual speech-enhancement convention."""
    fl = int(fs * frame_ms / 1000)
    nf = len(clean) // fl
    c = clean[: nf * fl].reshape(nf, fl)
    e = (clean - est)[: nf * fl].reshape(nf, fl)
    pc = np.sum(c ** 2, axis=1)
    active = pc > 1e-3 * pc.max()
    seg = 10 * np.log10(pc[active] / (np.sum(e[active] ** 2, axis=1) + 1e-12))
    return float(np.mean(np.clip(seg, -10, 35)))


def psnr_db(clean, est):
    return 10 * np.log10(1.0 / np.mean((clean - np.clip(est, 0, 1)) ** 2))


def ssim(clean, est, sigma=1.5):
    """Structural similarity index (Wang, Bovik, Sheikh & Simoncelli, 2004):
    1 = identical. Compares local brightness, contrast and structure."""
    from scipy.ndimage import gaussian_filter
    est = np.clip(est, 0, 1)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mx, my = gaussian_filter(clean, sigma), gaussian_filter(est, sigma)
    sxx = gaussian_filter(clean * clean, sigma) - mx ** 2
    syy = gaussian_filter(est * est, sigma) - my ** 2
    sxy = gaussian_filter(clean * est, sigma) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return float(np.mean(m))


def score_audio(clean, noisy, est, fs):
    """Metrics that need the clean clip."""
    return dict(snr_in=snr_db(clean, noisy), snr_out=snr_db(clean, est),
                gain=snr_db(clean, est) - snr_db(clean, noisy),
                seg_in=seg_snr_db(clean, noisy, fs), seg_out=seg_snr_db(clean, est, fs))


def score_image(clean, noisy, est):
    return dict(psnr_in=psnr_db(clean, noisy), psnr_out=psnr_db(clean, est),
                ssim_in=ssim(clean, noisy), ssim_out=ssim(clean, est))


def noise_reduction_db(noisy, est, quiet):
    """No clean copy needed: how much the noise-only parts (the pauses) dropped."""
    return 10 * np.log10(np.mean(noisy[quiet] ** 2) / np.mean(est[quiet] ** 2))


def image_noise_std(img):
    """No clean copy needed: noise level estimated from the flattest areas."""
    return float(np.std(flat_patch_residual(img)))


# =====================================================================================
# STEP 15 -- EXPERIMENT E: NOISE IDENTIFICATION (figure 5)
# Add each noise type to the clean signals, then check that STEP 12 names it
# correctly from the noise-only parts alone, without being told the answer.
# =====================================================================================
def experiment_noise_id(s, fs, img):
    cases = []
    for kind, truth in (("white", "white Gaussian"), ("colored", "colored Gaussian"),
                        ("hum", "tonal (hum or interference)")):
        x, ref = add_noise_audio(s, kind, fs=fs)
        q = quiet_mask_audio(x, fs)
        c = characterize_noise(x[q], fs)
        cases.append((f"Audio, {kind}", truth, c, x, ref, q))
    for kind, truth in (("gaussian", "white Gaussian"),
                        ("saltpepper", "impulsive (spiky, non-Gaussian)")):
        xi = add_noise_image(img, kind)
        c = characterize_noise(flat_patch_residual(xi), 1.0)
        cases.append((f"Image, {kind.replace('saltpepper', 'salt-and-pepper')}",
                      truth, c, xi, None, None))
    fig, axes = plt.subplots(2, 5, figsize=(10.5, 5.4))
    for j, (name, truth, c, *_ ) in enumerate(cases):
        ax = axes[0, j]
        f = c["f"] if name.startswith("Audio") else c["f"] / 1.0
        ax.semilogy(f, c["pxx"], color="tab:blue", lw=1.0)
        for pk in c["peaks"]:
            ax.axvline(pk, color="0.4", lw=0.8, ls=":")
        ax.set_title(f"{name.replace('gaussian', 'Gaussian')}\n"
                     f"found: {c['label'].split(' (')[0]}", fontsize=9)
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Frequency (Hz)" if name.startswith("Audio") else "Cycles / pixel",
                      fontsize=9)
        ax.tick_params(labelsize=8)
        if name.startswith("Audio, hum"):
            ax.set_xlim(0, 400)
        ax.grid(alpha=0.3, which="both")
        ax.text(0.97, 0.97, f"flatness {c['flatness']:.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="0.25",
                bbox=dict(facecolor="white", edgecolor="0.8", pad=1.5))
        ax2 = axes[1, j]
        v = c["v"] / np.std(c["v"])
        ax2.hist(v, bins=np.linspace(-5, 5, 61), density=True, color="tab:blue", alpha=0.55)
        g = np.linspace(-5, 5, 200)
        ax2.plot(g, np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi), "k--", lw=0.9)
        ax2.set_yscale("log"); ax2.set_ylim(1e-4, 20)
        ax2.set_xlabel("Noise value / std", fontsize=9)
        ax2.tick_params(labelsize=8)
        ax2.set_xlim(-5.5, 5.5)
        kz = 0.0 if abs(c["kurtosis"]) < 0.05 else c["kurtosis"]
        ax2.text(0.97, 0.97, f"kurtosis {kz:.1f}", transform=ax2.transAxes,
                 ha="right", va="top", fontsize=8, color="0.25",
                 bbox=dict(facecolor="white", edgecolor="0.8", pad=1.5))
        ax2.grid(alpha=0.3)
    axes[0, 0].set_ylabel("Power spectrum (Welch)", fontsize=9)
    axes[1, 0].set_ylabel("Histogram (dashed = Gaussian)", fontsize=9)
    fig.suptitle("Noise identification from noise-only segments (pauses / flat areas)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_noise_identification.png"), dpi=150)
    plt.close(fig)
    return cases


# =====================================================================================
# STEP 16 -- EXPERIMENT F: AUDIO AND IMAGES WITH ADDED NOISE (figures 6 and 7)
# The clean copy is kept for scoring only; the realistic LMS set-ups never see it.
# =====================================================================================
def experiment_added_noise(s, fs, img, noise_cases):
    from scipy.io import wavfile
    from scipy.ndimage import median_filter
    from scipy.signal import welch
    audio_rows, keep = [], {}
    for name, truth, c, x, ref, q in noise_cases:
        if not name.startswith("Audio"):
            continue
        kind = name.split(", ")[1]
        rows = [("No filter", score_audio(s, x, x, fs), "-")]
        nv = np.mean(x[q] ** 2)                         # noise power from the pauses
        y, mu = lms_predictor_audio(x, nv)
        rows.append(("LMS predictor (1 mic)", score_audio(s, x, y, fs), mu))
        if kind == "white":
            keep["white"] = (x, y)
        if ref is not None:
            e, mu = lms_noise_canceller(x, ref)
            rows.append(("LMS noise canceller (2 mics)", score_audio(s, x, e, fs), mu))
        if kind == "hum":
            e, mu = lms_hum_canceller(x, c["peaks"], fs)
            rows.append(("LMS adaptive notch (1 mic)", score_audio(s, x, e, fs), mu))
            keep["hum"] = (x, e)
        yo, mu = lms_oracle_audio(x, s)
        rows.append(("Oracle LMS, 1 mic (clean training)", score_audio(s, x, yo, fs), mu))
        audio_rows.append((kind, c["label"], rows))
    for tag, (xin, xout) in keep.items():           # save clips you can listen to
        for suffix, sig in (("noisy", xin), ("lms", xout)):
            wavfile.write(os.path.join(FIG_DIR, f"audio_{tag}_{suffix}.wav"), fs,
                          (np.clip(sig, -1, 1) * 32767).astype(np.int16))
    wavfile.write(os.path.join(FIG_DIR, "audio_clean.wav"), fs,
                  (np.clip(s, -1, 1) * 32767).astype(np.int16))

    image_rows, show = [], {}
    for name, truth, c, xi, _, _ in noise_cases:
        if not name.startswith("Image"):
            continue
        kind = name.split(", ")[1]
        rows = [("No filter", score_image(img, xi, xi), "-")]
        rows.append(("3 x 3 median (non-adaptive reference)",
                     score_image(img, xi, median_filter(xi, 3, mode="reflect")), "-"))
        y, mu = lms_predictor_image(xi)
        rows.append(("LMS 2-D predictor", score_image(img, xi, y), mu))
        if kind == "salt-and-pepper":
            med = median_filter(xi, 3, mode="reflect")
            y2, mu2 = lms_predictor_image(med)
            rows.append(("Median, then LMS 2-D predictor", score_image(img, xi, y2), mu2))
        yo, mu = lms_oracle_image(xi, img)
        rows.append(("Oracle LMS (clean training)", score_image(img, xi, yo), mu))
        image_rows.append((kind, c["label"], rows))
        show[kind] = (xi, y, yo, median_filter(xi, 3, mode="reflect"))
        plt.imsave(os.path.join(FIG_DIR, f"image_{kind}_noisy.png"), np.clip(xi, 0, 1),
                   cmap="gray", vmin=0, vmax=1)
        plt.imsave(os.path.join(FIG_DIR, f"image_{kind}_lms.png"), np.clip(y, 0, 1),
                   cmap="gray", vmin=0, vmax=1)

    # Figure 6: audio (two panels on top, the bar chart across the bottom)
    fig = plt.figure(figsize=(9.5, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    x, y = keep["white"]
    i0 = int(0.12 * fs); seg = slice(i0, i0 + int(0.05 * fs))
    tt = np.arange(seg.stop - seg.start) / fs * 1000
    axes[0].plot(tt, x[seg], color="0.7", lw=0.9, label="Noisy (5 dB, white)")
    axes[0].plot(tt, s[seg], color="k", lw=1.2, label="Clean")
    axes[0].plot(tt, y[seg], color="tab:blue", lw=1.2, label="LMS predictor")
    axes[0].set_xlabel("Time (ms)"); axes[0].set_ylabel("Amplitude")
    axes[0].set_title("(a) 50 ms of the clip, white noise", fontsize=10)
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    xh, eh = keep["hum"]
    for sig, col, lab in ((xh, "0.6", "Noisy (hum)"), (eh, "tab:blue", "After LMS adaptive notch"),
                          (s, "k", "Clean")):
        f, p = welch(sig, fs=fs, nperseg=4096)
        axes[1].semilogy(f, p, color=col, lw=1.0, label=lab)
    axes[1].set_xlim(0, 500); axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Power spectrum")
    axes[1].set_title("(b) Hum at 60/120/180 Hz, before and after", fontsize=10)
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, which="both")
    labels, gains, cols = [], [], []
    for kind, _, rows in audio_rows:
        for meth, sc, _ in rows[1:]:
            labels.append(f"{kind}: {meth.split(' (')[0].split(',')[0].replace('LMS ', '')}")
            gains.append(sc["gain"])
            cols.append("0.65" if meth.startswith("Oracle") else "tab:blue")
    yy = np.arange(len(labels))[::-1]
    axes[2].barh(yy, gains, color=cols, height=0.6)
    axes[2].set_yticks(yy); axes[2].set_yticklabels(labels, fontsize=9)
    axes[2].axvline(0, color="k", lw=0.8)
    for yv, g in zip(yy, gains):
        axes[2].text(g + (0.3 if g >= 0 else -0.3), yv, f"{g:.1f}", va="center",
                     ha="left" if g >= 0 else "right", fontsize=9)
    axes[2].set_xlabel("SNR improvement (dB)")
    axes[2].set_title("(c) SNR improvement (gray = oracle upper bound)", fontsize=10)
    axes[2].grid(alpha=0.3, axis="x")
    lo, hi = min(gains), max(gains)
    axes[2].set_xlim(min(0, lo) - 3, hi + 3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig6_audio_added_noise.png"), dpi=150)
    plt.close(fig)

    # Figure 7: images
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8))
    for r, kind in enumerate(("gaussian", "salt-and-pepper")):
        xi, y, yo, med = show[kind]
        rows = [rw for k, _, rw in image_rows if k == kind][0]
        sc = {m: v for m, v, _ in rows}
        last = ((yo, f"Oracle LMS: {sc['Oracle LMS (clean training)']['psnr_out']:.1f} dB")
                if kind == "gaussian" else
                (med, "3 x 3 median: "
                 f"{sc['3 x 3 median (non-adaptive reference)']['psnr_out']:.1f} dB"))
        panels = [(img, "Clean"),
                  (xi, f"Noisy: PSNR {sc['No filter']['psnr_out']:.1f} dB"),
                  (y, f"LMS predictor: {sc['LMS 2-D predictor']['psnr_out']:.1f} dB"),
                  last]
        for cidx, (im, ttl) in enumerate(panels):
            axes[r, cidx].imshow(np.clip(im, 0, 1), cmap="gray", vmin=0, vmax=1)
            axes[r, cidx].set_title(ttl, fontsize=9)
            axes[r, cidx].axis("off")
        axes[r, 0].text(-0.08, 0.5, "Gaussian noise" if r == 0 else "Salt-and-pepper",
                        transform=axes[r, 0].transAxes, rotation=90, va="center",
                        ha="right", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig7_image_added_noise.png"), dpi=150)
    plt.close(fig)
    return audio_rows, image_rows


# =====================================================================================
# STEP 17 -- EXPERIMENT G: SIGNALS THAT ALREADY CONTAIN NOISE ("blind" processing)
# Here the program is handed only the noisy signal. It identifies the noise from the
# pauses or flat areas, chooses the set-up from the table in STEP 13, and scores
# the result with the no-clean-copy metrics. With the built-in test signals the
# clean copy is kept hidden and used afterwards only to check that the no-clean-copy
# score told the truth.
# =====================================================================================
def blind_audio(x, fs, ref=None):
    """Clean up a noisy recording without a clean copy. Returns (output, log)."""
    from scipy.signal import medfilt
    log, out = [], x.copy()
    q = quiet_mask_audio(x, fs)
    settled = q & (np.arange(len(x)) >= len(x) // 4)     # pauses after filters settle
    for n_pass in range(3):                              # at most three passes
        c = characterize_noise(out[q if n_pass == 0 else settled], fs)
        log.append(c["label"])
        if c["label"].startswith("impulsive"):
            out = medfilt(out, 5); log.append("-> 5-point median to remove clicks")
        elif c["label"].startswith("tonal"):
            out, mu = lms_hum_canceller(out, c["peaks"], fs)
            log.append("-> LMS adaptive notch at " + ", ".join(f"{p:.1f}" for p in c["peaks"])
                       + f" Hz (mu = {mu})")
        elif ref is not None:
            out, mu = lms_noise_canceller(out, ref)
            log.append(f"-> LMS noise canceller with reference mic (mu = {mu})")
            break
        elif c["label"].startswith("white"):
            out, mu = lms_predictor_audio(out, np.mean(out[q] ** 2))
            log.append(f"-> LMS predictor + blend (mu = {mu})")
            break
        else:
            log.append("-> colored noise and no reference mic: a one-mic LMS "
                       "predictor would also predict the noise, so none applied")
            break
    return out, log, q


def blind_image(xi):
    """Clean up a noisy picture without a clean copy. Returns (output, log)."""
    from scipy.ndimage import median_filter
    log, out = [], xi.copy()
    c = characterize_noise(flat_patch_residual(out), 1.0)
    log.append(c["label"])
    if c["label"].startswith("impulsive"):
        out = median_filter(out, 3, mode="reflect"); log.append("-> 3 x 3 median")
        if image_noise_std(out) < 0.01:
            log.append("-> little noise left; LMS not needed")
            return out, log
        c = characterize_noise(flat_patch_residual(out), 1.0); log.append(c["label"])
    if c["label"].startswith("colored"):
        log.append("-> colored noise: neighbor predictor not applied")
    else:
        out, mu = lms_predictor_image(out)
        log.append(f"-> LMS 2-D predictor (mu = {mu})")
    return out, log


def experiment_blind(s, fs, img, noisy_audio=None, noisy_image=None, ref=None):
    """Run the blind pipeline. With no files given, builds a 'recording' that has
    both hum and hiss in it (two problems at once) and a noisy picture."""
    res = {}
    hidden = noisy_audio is None
    if hidden:
        t = np.arange(len(s)) / fs
        hum = 0.6 * np.sin(2 * np.pi * 60 * t + 0.4) + 0.3 * np.sin(2 * np.pi * 120 * t)
        hiss = rng2.standard_normal(len(s))
        x = s + scale_to_snr(s, hum, 8) + scale_to_snr(s, hiss, 10)
    else:
        x, fs = noisy_audio
    out, log, q = blind_audio(x, fs, ref)
    res["audio"] = dict(log=log, nr=noise_reduction_db(x, out, q),
                        truth=score_audio(s, x, out, fs) if hidden else None)
    from scipy.io import wavfile
    wavfile.write(os.path.join(FIG_DIR, "audio_blind_lms.wav"), fs,
                  (np.clip(out, -1, 1) * 32767).astype(np.int16))
    hidden_i = noisy_image is None
    xi = add_noise_image(img, "gaussian") if hidden_i else noisy_image
    yi, logi = blind_image(xi)
    res["image"] = dict(log=logi, std_in=image_noise_std(xi), std_out=image_noise_std(yi),
                        truth=score_image(img, xi, yi) if hidden_i else None)
    plt.imsave(os.path.join(FIG_DIR, "image_blind_lms.png"), np.clip(yi, 0, 1),
               cmap="gray", vmin=0, vmax=1)
    return res


# =====================================================================================
# STEP 18 -- MAIN PROGRAM: run every experiment and print the results
# =====================================================================================
def run_stage1():

    print("Experiment A: learning curves (AWGN, 10 dB)")
    rows, j_min = experiment_learning_curves()
    print(f"  Wiener J_min = {db(j_min):.2f} dB")
    for ns, mu, sim, th in rows:
        print(f"  mu*tr(R) = {ns:<5}  mu = {mu:.5f}   sim J(inf) = {sim:6.2f} dB"
              f"   theory = {th:6.2f} dB")

    print("Misadjustment check (AWGN, 10 dB): simulated vs independence theory, in %")
    print(f"  {'rho':>5}{'mu*trR':>8}{'sim M':>9}{'exact th':>10}{'small-mu th':>13}")
    for rho, ns, ms, me, ma in experiment_misadjustment():
        print(f"  {rho:>5}{ns:>8}{ms:>9.2f}{me:>10.2f}{ma:>13.2f}")

    print("Experiment B: MSE vs SNR (tuned step sizes)")
    res = experiment_mse_vs_snr()

    print("Experiment C: MSE vs step size (20 dB)")
    best, mu_opt_th, steps, curves = experiment_mse_vs_mu()
    print(f"  Phase drift: theory mu_opt*tr(R) = {mu_opt_th:.3f}, "
          f"simulated best = {best['Phase drift']:.3f}")
    print(f"  Rayleigh   : simulated best mu*tr(R) = {best['Rayleigh']:.3f}")
    print(f"  AWGN       : simulated best mu*tr(R) = {best['AWGN']:.3f} "
          f"(set by convergence speed in a finite record)")

    print("Experiment D: BER (pilot-aided one-tap NLMS)")
    ebn0, ber, ber_raw = experiment_ber()

    print("Stability check: fraction of diverged trials (AWGN, 10 dB, M = 8)")
    for ns, f_lms, f_nlms in experiment_stability():
        print(f"  step {ns:<4}  LMS diverged {100*f_lms:5.1f}%"
              f"   NLMS diverged {100*f_nlms:5.1f}%")

    # Is the LMS error white? (ties to the project question about white vs colored noise)
    noise_var = 10 ** (-20 / 10)
    _, _, trR = wiener_awgn(M_TAPS, noise_var)
    s = ar1_signal(1, 20000)
    y, _ = lms(build_regressors(channel_awgn(s, noise_var), M_TAPS), s, 0.05 / trR)
    q_lb, p_lb = ljung_box((s - y)[0, 10000:])

    print("\nSUMMARY at SNR = 20 dB (steady-state MSE, dB)")
    i20 = SNR_DB_LIST.index(20)
    print(f"{'Channel':<13}{'No filter':>10}{'LMS':>9}{'NLMS':>9}{'LMS mu*trR':>12}"
          f"{'Wiener Jmin':>13}")
    for name in CHANNELS:
        r = res[name]
        print(f"{name:<13}{db(r['raw'][i20]):>10.2f}{db(r['lms'][i20]):>9.2f}"
              f"{db(r['nlms'][i20]):>9.2f}{r['lms_mu'][i20]:>12}"
              f"{db(r['wiener'][i20]):>13.2f}")
    print("\nBER at Eb/N0 = 9, 18, 27 dB:")
    for name in CHANNELS:
        print(f"  {name:<12} "
              + "   ".join(f"{ber[name][ebn0.index(v)]:.2e}" for v in (9, 18, 27)))
    print(f"  Phase drift, no correction: {ber_raw[ebn0.index(9)]:.2e}")
    print("  Theory AWGN     "
          + "   ".join(f"{ber_bpsk_awgn(10**(v/10)):.2e}" for v in (9, 18, 27)))
    print("  Theory Rayleigh "
          + "   ".join(f"{ber_bpsk_rayleigh(10**(v/10)):.2e}" for v in (9, 18, 27)))
    print(f"\nLjung-Box on LMS error (AWGN, 20 dB, 20 lags): Q = {q_lb:.1f}, p = {p_lb:.3g}")
    np.savez(os.path.join(FIG_DIR, "results.npz"), snr_db=SNR_DB_LIST,
             **{f"{k}_{m}".replace(" ", "_"): np.array(v)
                for k, r in res.items() for m, v in r.items()})


def run_stage2(args):
    print("\n========== STAGE 2: REAL SIGNALS ==========")
    if args.clean_audio:
        s, fs = load_audio(args.clean_audio)
        print(f"Clean audio: {args.clean_audio} ({len(s) / fs:.1f} s at {fs} Hz)")
    else:
        s, fs = demo_audio()
        print(f"Clean audio: built-in speech-like test clip ({len(s) / fs:.1f} s at {fs} Hz)")
    img = load_image(args.clean_image) if args.clean_image else demo_image()
    print(f"Clean image: {args.clean_image or 'built-in test picture'} {img.shape}")

    print("\nExperiment E: noise identification from noise-only segments")
    print(f"  {'Case':<26}{'True type':<34}{'Found':<34}{'Flat':>6}{'Kurt':>7}"
          f"{'LB p':>9}{'max r':>7}{'Norm p':>9}  Peaks (Hz)")
    cases = experiment_noise_id(s, fs, img)
    for name, truth, c, *_ in cases:
        pk = ", ".join(f"{p:.0f}" for p in c["peaks"][:4]) if name.startswith("Audio") \
            else ("-" if not c["peaks"] else f"{len(c['peaks'])} peaks")
        print(f"  {name:<26}{truth:<34}{c['label']:<34}{c['flatness']:>6.2f}"
              f"{c['kurtosis']:>7.1f}{c['p_white']:>9.2g}{c['max_r']:>7.2f}"
              f"{c['p_normal']:>9.2g}  {pk or '-'}")

    print("\nExperiment F: added noise (clean copy used for scoring only)")
    audio_rows, image_rows = experiment_added_noise(s, fs, img, cases)
    print(f"  AUDIO, input SNR {AUDIO_SNR_DB} dB")
    print(f"  {'Noise':<9}{'Method':<32}{'SNR out':>9}{'Gain':>7}{'SegSNR':>8}{'mu':>8}")
    for kind, label, rows in audio_rows:
        for meth, sc, mu in rows:
            print(f"  {kind:<9}{meth:<32}{sc['snr_out']:>9.2f}{sc['gain']:>7.2f}"
                  f"{sc['seg_out']:>8.2f}{str(mu):>8}")
    print(f"  IMAGES, Gaussian std {IMAGE_NOISE_STD}, salt-and-pepper {SP_FRACTION:.0%}")
    print(f"  {'Noise':<17}{'Method':<40}{'PSNR':>7}{'SSIM':>7}{'mu':>8}")
    for kind, label, rows in image_rows:
        for meth, sc, mu in rows:
            print(f"  {kind:<17}{meth:<40}{sc['psnr_out']:>7.2f}{sc['ssim_out']:>7.3f}"
                  f"{str(mu):>8}")

    print("\nExperiment G: signals that already contain noise (no clean copy)")
    noisy_audio = load_audio(args.noisy_audio) if args.noisy_audio else None
    ref = load_audio(args.noise_ref)[0] if args.noise_ref else None
    noisy_image = load_image(args.noisy_image) if args.noisy_image else None
    res = experiment_blind(s, fs, img, noisy_audio, noisy_image, ref)
    a = res["audio"]
    print("  Audio: " + "  ".join(a["log"]))
    print(f"    No-clean-copy score: noise in pauses reduced by {a['nr']:.2f} dB")
    if a["truth"]:
        t = a["truth"]
        print(f"    Hidden-truth check : SNR {t['snr_in']:.2f} -> {t['snr_out']:.2f} dB "
              f"(gain {t['gain']:.2f} dB), segmental SNR {t['seg_in']:.2f} -> "
              f"{t['seg_out']:.2f} dB")
    im = res["image"]
    print("  Image: " + "  ".join(im["log"]))
    print(f"    No-clean-copy score: noise std in flat areas {im['std_in']:.4f} -> "
          f"{im['std_out']:.4f}")
    if im["truth"]:
        t = im["truth"]
        print(f"    Hidden-truth check : PSNR {t['psnr_in']:.2f} -> {t['psnr_out']:.2f} dB, "
              f"SSIM {t['ssim_in']:.3f} -> {t['ssim_out']:.3f}")


def main():
    import argparse
    ap = argparse.ArgumentParser(description="LMS project: simulation and real signals")
    ap.add_argument("--stage2-only", action="store_true", help="skip the simulation")
    ap.add_argument("--clean-audio"); ap.add_argument("--noisy-audio")
    ap.add_argument("--noise-ref"); ap.add_argument("--clean-image")
    ap.add_argument("--noisy-image")
    args = ap.parse_args()
    np.seterr(all="ignore")       # blown-up trials at big steps are expected and handled
    os.makedirs(FIG_DIR, exist_ok=True)
    if not args.stage2_only:
        print("========== STAGE 1: SIMULATION ==========")
        run_stage1()
    run_stage2(args)


if __name__ == "__main__":
    main()
