import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from pathlib import Path

import kalman_filter

# ============================================================
# SETTINGS
# ============================================================

SEED = 5524
IMAGE_SIZE = 256

IMAGE_NOISE_STD = 0.10
SP_FRACTION = 0.05

rng2 = np.random.default_rng(SEED)


# ============================================================
# GENERATE CLEAN IMAGE
# ============================================================

def generate_clean_image(n=IMAGE_SIZE):

    y, x = np.mgrid[0:n, 0:n] / n

    # Smooth background shading
    img = 0.25 + 0.35 * (x + y) / 2

    # Bright disc
    img[(x - 0.32)**2 + (y - 0.30)**2 < 0.16**2] = 0.85

    # Dark block
    img[(y > 0.60) & (y < 0.86) &
        (x > 0.10) & (x < 0.42)] = 0.10

    # Fine texture
    tex = ((x > 0.55) & (x < 0.90) &
           (y > 0.55) & (y < 0.90))

    img[tex] = 0.5 + 0.25 * np.sin(
        2 * np.pi * x[tex] * n / 12
    ) * np.sin(
        2 * np.pi * y[tex] * n / 16
    )

    # Soft blob
    img += 0.15 * np.exp(
        -((x - 0.75)**2 + (y - 0.22)**2) / 0.01
    )

    # Thin horizontal lines
    for r in (0.06, 0.08, 0.10):
        img[np.abs(y - (0.12 + r * 3)) < 0.004] = 0.95

    return np.clip(
        gaussian_filter(img, 0.7),
        0.0,
        1.0
    )


# ============================================================
# IMAGE CORRUPTION
# ============================================================

def add_gaussian_noise_image(img, noise_std=IMAGE_NOISE_STD):

    noisy = img + noise_std * rng2.standard_normal(img.shape)

    return np.clip(noisy, 0.0, 1.0)


def add_salt_pepper_noise_image(img, fraction=SP_FRACTION):

    noisy = img.copy()

    total_pixels = img.size
    num_corrupted = int(np.round(fraction * total_pixels))

    # Random indices to corrupt
    indices = rng2.choice(
        total_pixels,
        size=num_corrupted,
        replace=False
    )

    # Approximately half salt and half pepper
    salt_mask = rng2.random(num_corrupted) < 0.5

    flat = noisy.ravel()

    flat[indices[salt_mask]] = 1.0
    flat[indices[~salt_mask]] = 0.0

    return noisy


# ============================================================
# SAVE IMAGE
# ============================================================

def save_image(filename, img):

    output_path = Path(__file__).parent / filename

    plt.imsave(
        output_path,
        img,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    print(f"Saved: {output_path}")


# ============================================================
# IMAGE PERFORMANCE METRICS
# ============================================================

def calculate_mse(clean, estimate):

    estimate = np.clip(estimate, 0.0, 1.0)

    error = clean - estimate

    return np.mean(error**2)


def calculate_psnr(clean, estimate):

    mse = calculate_mse(clean, estimate)

    if mse == 0:
        return np.inf

    return 10 * np.log10(1.0 / mse)


def calculate_ssim(clean, estimate, sigma=1.5):

    estimate = np.clip(estimate, 0.0, 1.0)

    # Stabilization constants
    c1 = 0.01**2
    c2 = 0.03**2

    # Local means
    mx = gaussian_filter(clean, sigma)
    my = gaussian_filter(estimate, sigma)

    # Local variances
    sxx = gaussian_filter(clean**2, sigma) - mx**2
    syy = gaussian_filter(estimate**2, sigma) - my**2

    # Local covariance
    sxy = gaussian_filter(clean * estimate, sigma) - mx * my

    # Structural similarity map
    numerator = (2 * mx * my + c1) * (2 * sxy + c2)

    denominator = (
        (mx**2 + my**2 + c1) *
        (sxx + syy + c2)
    )

    ssim_map = numerator / denominator

    return float(np.mean(ssim_map))


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Generate clean image
    # --------------------------------------------------------

    clean_img = generate_clean_image()

    # --------------------------------------------------------
    # 2. Generate corrupted images
    # --------------------------------------------------------

    noisy_gaussian = add_gaussian_noise_image(
        clean_img,
        noise_std=IMAGE_NOISE_STD
    )

    noisy_sp = add_salt_pepper_noise_image(
        clean_img,
        fraction=SP_FRACTION
    )

    # --------------------------------------------------------
    # 3. Save clean and corrupted images
    # --------------------------------------------------------

    save_image("clean_image.png", clean_img)
    save_image("image_gaussian_noisy.png", noisy_gaussian)
    save_image("image_salt_pepper_noisy.png", noisy_sp)

    # ========================================================
    # GAUSSIAN NOISE KALMAN STRIP FILTER
    # ========================================================

    # --------------------------------------------------------
    # 4. Filter Gaussian corrupted image
    # --------------------------------------------------------

    filtered_gaussian = kalman_filter.kalman_image_awgn(
        noisy_gaussian,
        strip_width=25,
        retained_width=15
    )

    save_image(
        "image_gaussian_filtered.png",
        filtered_gaussian
    )

    # --------------------------------------------------------
    # 5. Calculate input performance metrics
    # --------------------------------------------------------

    mse_gaussian = calculate_mse(
        clean_img, noisy_gaussian
    )

    psnr_gaussian = calculate_psnr(
        clean_img, noisy_gaussian
    )

    ssim_gaussian = calculate_ssim(
        clean_img, noisy_gaussian
    )

    # --------------------------------------------------------
    # 6. Calculate output performance metrics
    # --------------------------------------------------------

    mse_gaussian_out = calculate_mse(
        clean_img, filtered_gaussian
    )

    psnr_gaussian_out = calculate_psnr(
        clean_img, filtered_gaussian
    )

    ssim_gaussian_out = calculate_ssim(
        clean_img, filtered_gaussian
    )

    # --------------------------------------------------------
    # 7. Calculate performance improvements
    # --------------------------------------------------------

    mse_reduction = 100 * (
        1 - mse_gaussian_out / mse_gaussian
    )

    psnr_improvement = psnr_gaussian_out - psnr_gaussian

    ssim_improvement = ssim_gaussian_out - ssim_gaussian

    # --------------------------------------------------------
    # 8. Display performance metrics
    # --------------------------------------------------------

    print("\n--- Gaussian Kalman Strip Filter Results ---")

    print(f"Input MSE:        {mse_gaussian:.6f}")
    print(f"Output MSE:       {mse_gaussian_out:.6f}")
    print(f"MSE Reduction:    {mse_reduction:.2f}%")

    print(f"\nInput PSNR:       {psnr_gaussian:.2f} dB")
    print(f"Output PSNR:      {psnr_gaussian_out:.2f} dB")
    print(f"PSNR Improvement: {psnr_improvement:.2f} dB")

    print(f"\nInput SSIM:       {ssim_gaussian:.4f}")
    print(f"Output SSIM:      {ssim_gaussian_out:.4f}")
    print(f"SSIM Improvement: {ssim_improvement:.4f}")

    # --------------------------------------------------------
    # 9. Gaussian Kalman filter comparison plot
    # --------------------------------------------------------

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original clean image
    axes[0].imshow(
        clean_img,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[0].set_title("Original Clean Image")

    # Gaussian corrupted image
    axes[1].imshow(
        noisy_gaussian,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[1].set_title(
        f"Gaussian Corrupted Image\n"
        f"PSNR: {psnr_gaussian:.2f} dB\n"
        f"SSIM: {ssim_gaussian:.4f}"
    )

    # Kalman recovered image
    axes[2].imshow(
        filtered_gaussian,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[2].set_title(
        f"Kalman Recovered Image\n"
        f"PSNR: {psnr_gaussian_out:.2f} dB\n"
        f"SSIM: {ssim_gaussian_out:.4f}"
    )

    # Remove axes from all three images
    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        "Kalman Strip Filter: AWGN Image Recovery",
        fontsize=16
    )

    plt.tight_layout()
    plt.show()


    # ========================================================
    # SALT-AND-PEPPER NOISE KALMAN STRIP FILTER
    # ========================================================

    # --------------------------------------------------------
    # 1. Filter salt-and-pepper corrupted image
    # --------------------------------------------------------

    filtered_sp = kalman_filter.kalman_image_salt_pepper(
        noisy_sp,
        strip_width=25,
        retained_width=15
    )

    save_image(
        "image_salt_pepper_filtered.png",
        filtered_sp
    )

    # --------------------------------------------------------
    # 2. Calculate input performance metrics
    # --------------------------------------------------------

    mse_sp = calculate_mse(
        clean_img, noisy_sp
    )

    psnr_sp = calculate_psnr(
        clean_img, noisy_sp
    )

    ssim_sp = calculate_ssim(
        clean_img, noisy_sp
    )

    # --------------------------------------------------------
    # 3. Calculate output performance metrics
    # --------------------------------------------------------

    mse_sp_out = calculate_mse(
        clean_img, filtered_sp
    )

    psnr_sp_out = calculate_psnr(
        clean_img, filtered_sp
    )

    ssim_sp_out = calculate_ssim(
        clean_img, filtered_sp
    )

    # --------------------------------------------------------
    # 4. Calculate performance improvements
    # --------------------------------------------------------

    mse_sp_reduction = 100 * (
        1 - mse_sp_out / mse_sp
    )

    psnr_sp_improvement = psnr_sp_out - psnr_sp

    ssim_sp_improvement = ssim_sp_out - ssim_sp

    # --------------------------------------------------------
    # 5. Display performance metrics
    # --------------------------------------------------------

    print("\n--- Salt-and-Pepper Kalman Strip Filter Results ---")

    print(f"Input MSE:        {mse_sp:.6f}")
    print(f"Output MSE:       {mse_sp_out:.6f}")
    print(f"MSE Reduction:    {mse_sp_reduction:.2f}%")

    print(f"\nInput PSNR:       {psnr_sp:.2f} dB")
    print(f"Output PSNR:      {psnr_sp_out:.2f} dB")
    print(f"PSNR Improvement: {psnr_sp_improvement:.2f} dB")

    print(f"\nInput SSIM:       {ssim_sp:.4f}")
    print(f"Output SSIM:      {ssim_sp_out:.4f}")
    print(f"SSIM Improvement: {ssim_sp_improvement:.4f}")

    # --------------------------------------------------------
    # 6. Salt-and-pepper comparison plot
    # --------------------------------------------------------

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original clean image
    axes[0].imshow(
        clean_img,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[0].set_title("Original Clean Image")

    # Salt-and-pepper corrupted image
    axes[1].imshow(
        noisy_sp,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[1].set_title(
        f"Salt-and-Pepper Corrupted Image\n"
        f"PSNR: {psnr_sp:.2f} dB\n"
        f"SSIM: {ssim_sp:.4f}"
    )

    # Kalman recovered image
    axes[2].imshow(
        filtered_sp,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[2].set_title(
        f"Kalman Recovered Image\n"
        f"PSNR: {psnr_sp_out:.2f} dB\n"
        f"SSIM: {ssim_sp_out:.4f}"
    )

    # Remove axes from all three images
    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        "Kalman Strip Filter: Salt-and-Pepper Image Recovery",
        fontsize=16
    )

    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    main()