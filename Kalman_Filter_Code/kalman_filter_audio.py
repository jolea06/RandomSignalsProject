
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import lfilter
from pathlib import Path

import kalman_filter

# ============================================================
# SETTINGS
# ============================================================

SEED = 5524
FS_AUDIO = 8000
AUDIO_DURATION = 4.0
SNR_DB = 5.0
RHO = 0.95

rng2 = np.random.default_rng(SEED)


# ============================================================
# GENERATE CLEAN AUDIO
# ============================================================

def generate_audio(fs=FS_AUDIO, dur=AUDIO_DURATION):

    t = np.arange(int(fs * dur)) / fs

    f0 = 130 + 25 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / fs

    vowels = [
        (700, 1200, 2500),
        (300, 2300, 3000),
        (500, 900, 2400),
        (400, 1900, 2600)
    ]

    env = np.zeros_like(t)
    formants = np.zeros((len(t), 3))

    start, k = 0.10, 0

    while start < dur - 0.3:

        length = rng2.uniform(0.22, 0.34)

        idx = (t >= start) & (t < start + length)

        env[idx] = np.sin(
            np.pi * (t[idx] - start) / length
        ) ** 0.6

        formants[idx] = vowels[k % len(vowels)]

        start += length + rng2.uniform(0.12, 0.20)
        k += 1

    s = np.zeros_like(t)

    for h in range(1, 40):

        f = h * f0

        amp = sum(
            np.exp(-((f - formants[:, i]) / 150.0) ** 2)
            * (0.8 ** i)
            for i in range(3)
        ) + 0.02

        s += np.where(f < fs / 2, amp, 0.0) * np.sin(h * phase) / h ** 0.3

    s *= env

    s = 0.5 * s / np.max(np.abs(s))

    return s, fs


# ============================================================
# SCALE NOISE TO A DESIRED SNR
# ============================================================

def scale_to_snr(signal, noise, snr_db):

    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)

    target_noise_power = signal_power / (10 ** (snr_db / 10))

    noise_scaled = noise * np.sqrt(
        target_noise_power / noise_power
    )

    return noise_scaled


# ============================================================
# GENERATE CORRUPTED AUDIO
# ============================================================

def add_noise_audio(s, kind, fs=FS_AUDIO, snr_db=SNR_DB):

    N = len(s)
    t = np.arange(N) / fs

    # --------------------------------------------------------
    # HUM: 60 Hz fundamental + harmonics + frequency drift
    # --------------------------------------------------------

    if kind == "hum":

        drift = 0.3 * np.sin(2 * np.pi * 0.2 * t)

        hum = sum(
            a * np.sin(2 * np.pi * k * (60 + drift) * t + p)
            for k, a, p in (
                (1, 1.0, 0.3),
                (2, 0.5, 1.1),
                (3, 0.3, 2.0)
            )
        )

        hiss = 0.05 * rng2.standard_normal(N)

        noise = scale_to_snr(s, hum + hiss, snr_db)

        return s + noise

    # --------------------------------------------------------
    # WHITE / COLORED GAUSSIAN NOISE
    # --------------------------------------------------------

    v = rng2.standard_normal(N)

    if kind == "colored":

        v = lfilter(
            [np.sqrt(1 - 0.9 ** 2)],
            [1, -0.9],
            v
        )

    # Noise path used in the partner's simulation
    if kind == "white":

        path = np.array([0.0, 0.0, 1.0])

    elif kind == "colored":

        path = np.array([0.0, 0.0, 0.9, 0.45, -0.25, 0.12, 0.05])

    else:

        raise ValueError(f"Unknown noise type: {kind}")

    noise = lfilter(path, 1, v)

    noise = scale_to_snr(s, noise, snr_db)

    return s + noise


# ============================================================
# SAVE AUDIO FILE
# ============================================================

def save_audio(filename, signal, fs):

    audio_int16 = np.int16(
        np.clip(signal, -1.0, 1.0) * 32767
    )

    output_path = Path(__file__).parent / filename

    wavfile.write(output_path, fs, audio_int16)

    print(f"Saved: {output_path}")


# ============================================================
# AWGN KALMAN FILTERING
# ============================================================

def calculate_snr(clean, estimate):

    error = clean - estimate

    signal_power = np.mean(clean ** 2)
    error_power = np.mean(error ** 2)

    return 10 * np.log10(signal_power / error_power)

# ============================================================
# MAIN
# ============================================================
def main():

    # --------------------------------------------------------
    # GENERATE CLEAN AUDIO
    # --------------------------------------------------------

    clean_audio, fs = generate_audio()

    save_audio("clean_audio.wav", clean_audio, fs)

    # --------------------------------------------------------
    # GENERATE CORRUPTED AUDIO
    # --------------------------------------------------------

    noisy_white = add_noise_audio(clean_audio, "white", fs)
    noisy_colored = add_noise_audio(clean_audio, "colored", fs)
    noisy_hum = add_noise_audio(clean_audio, "hum", fs)

    save_audio("audio_white_noisy.wav", noisy_white, fs)
    save_audio("audio_colored_noisy.wav", noisy_colored, fs)
    save_audio("audio_hum_noisy.wav", noisy_hum, fs)
    
    # ---------------------------------------------------------
    # AWGN Kalman filtering
    # ---------------------------------------------------------

    filtered_white = kalman_filter.kalman_audio(
        noisy_white,
        order=10,
        frame_length=160,
        noise_frames=5
    )

    # ---------------------------------------------------------
    # Colored Noise Kalman filtering
    # ---------------------------------------------------------

    filtered_colored = kalman_filter.kalman_audio_colored(
        noisy_colored,
        order=10,
        frame_length=160,
        noise_frames=5,
        noise_order=8
    )

    # ---------------------------------------------------------
    # Tonal Hum Kalman filtering
    # ---------------------------------------------------------

    filtered_hum = kalman_filter.kalman_audio_colored(
        noisy_hum,
        order=10,
        frame_length=160,
        noise_frames=5,
        noise_order=8
    )

    save_audio("audio_white_kalman.wav", filtered_white, fs)
    save_audio("audio_colored_kalman.wav", filtered_colored, fs)
    save_audio("audio_hum_kalman.wav", filtered_hum, fs)

   
    # ---------------------------------------------------------
    # Filter Performance Metrics
    # ---------------------------------------------------------

    input_snr = calculate_snr(clean_audio, noisy_white)
    output_snr = calculate_snr(clean_audio, filtered_white)

    print("\n--- AWGN Kalman Filter Results ---")
    print(f"Input SNR:  {input_snr:.2f} dB")
    print(f"Output SNR: {output_snr:.2f} dB")
    print(f"SNR Improvement: {output_snr - input_snr:.2f} dB")


    input_snr_colored = calculate_snr(clean_audio, noisy_colored)
    output_snr_colored = calculate_snr(clean_audio, filtered_colored)

    print("\nColored Noise Results")
    print(f"Input SNR:  {input_snr_colored:.2f} dB")
    print(f"Output SNR: {output_snr_colored:.2f} dB")
    print(f"SNR Improvement: {output_snr_colored - input_snr_colored:.2f} dB")


    input_snr_hum = calculate_snr(clean_audio, noisy_hum)
    output_snr_hum = calculate_snr(clean_audio, filtered_hum)

    print("\nTonal Hum Results")
    print(f"Input SNR:  {input_snr_hum:.2f} dB")
    print(f"Output SNR: {output_snr_hum:.2f} dB")
    print(f"SNR Improvement: {output_snr_hum - input_snr_hum:.2f} dB")

    
    # --------------------------------------------------------
    # PLOT ORIGINAL, NOISY, AND RECOVERED AUDIO
    # --------------------------------------------------------

    time = np.arange(len(clean_audio)) / fs

    # Common middle 0.5-second interval
    snippet_duration = 0.5
    middle_time = AUDIO_DURATION / 2

    start_time = middle_time - snippet_duration / 2
    end_time = middle_time + snippet_duration / 2

    start_index = int(start_time * fs)
    end_index = int(end_time * fs)

    snippet = slice(start_index, end_index)

    snippet_time = time[snippet]

    # Common amplitude limits across all three plots
    signals = [
        clean_audio,
        noisy_white,
        filtered_white,
        noisy_colored,
        filtered_colored,
        noisy_hum,
        filtered_hum
    ]

    amplitude_limit = 1.05 * max(
        np.max(np.abs(signal[snippet]))
        for signal in signals
    )

    # --------------------------------------------------------
    # Common plotting function
    # --------------------------------------------------------

    def plot_audio_comparison(noisy, filtered, title):

        plt.figure(figsize=(12, 5))

        plt.plot(
            snippet_time,
            clean_audio[snippet],
            label="True Clean Audio",
            linewidth=2
        )

        plt.plot(
            snippet_time,
            noisy[snippet],
            label="Noisy Audio",
            alpha=0.5
        )

        plt.plot(
            snippet_time,
            filtered[snippet],
            label="Kalman Filtered Audio",
            linewidth=1.5
        )

        plt.title(title)
        plt.xlabel("Time (seconds)")
        plt.ylabel("Amplitude")

        plt.xlim(start_time, end_time)
        plt.ylim(-amplitude_limit, amplitude_limit)

        plt.legend()
        plt.grid(True)
        plt.tight_layout()

    # --------------------------------------------------------
    # AWGN comparison
    # --------------------------------------------------------

    plot_audio_comparison(
        noisy_white,
        filtered_white,
        "AWGN Denoising: Middle 0.5-Second Audio Segment"
    )

    # --------------------------------------------------------
    # Colored noise comparison
    # --------------------------------------------------------

    plot_audio_comparison(
        noisy_colored,
        filtered_colored,
        "Colored Noise Denoising: Middle 0.5-Second Audio Segment"
    )

    # --------------------------------------------------------
    # Tonal hum comparison
    # --------------------------------------------------------

    plot_audio_comparison(
        noisy_hum,
        filtered_hum,
        "Tonal Hum Denoising: Middle 0.5-Second Audio Segment"
    )

    plt.show()

if __name__ == "__main__":
    main()
