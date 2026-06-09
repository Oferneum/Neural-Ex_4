import os
import math
import numpy as np
import matplotlib.pyplot as plt
import pydicom
import cv2
from scipy.stats import zscore, t as t_dist

from args_parser import parse_args

## ====================================================================
## ====================== Loading and Parameters ======================
## ====================================================================

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data")
dicom_fp = os.path.join(DATA_PATH, "DICOM")

args = parse_args()

# Grid layout of slices within each image
nSliceRows = 5
nSliceCols = 6
n_slices = nSliceRows * nSliceCols  # Total number of slices per image (30)

# Experiment stimulus order
exp_order = [1, 3, 1, 2, 3, 2, 1, 1, 1, 3, 2, 1, 3, 3, 1, 2, 1, 2, 3, 2, 2, 3, 3, 2]
conditions = {1: "Coherent", 2: "Incoherent", 3: "Biological"}

## ====================================================================
## ================ Q1A: Data Observation & Organization ==============
## ====================================================================

# Load DICOM file list and metadata
filenames = sorted([f for f in os.listdir(dicom_fp) if f.endswith(".dcm")])
dicom_info = pydicom.dcmread(os.path.join(dicom_fp, filenames[0]))  # metadata

# Extract TR in seconds (DICOM stores RepetitionTime in ms)
TR = float(dicom_info.RepetitionTime) / 1000.0
print(f"[1A] Extracted TR: {TR} seconds")

# Read all 180 2D images into one 3D matrix
images_3d = np.stack(
    [pydicom.dcmread(os.path.join(dicom_fp, f)).pixel_array for f in filenames]
)
print(f"[1A] Initial 3D Matrix Shape: {images_3d.shape}")

# Plot 5 random images in grayscale
random_indices = np.random.choice(images_3d.shape[0], 5, replace=False)
fig, axes = plt.subplots(1, 5, figsize=(15, 3))
for i, idx in enumerate(random_indices):
    axes[i].imshow(images_3d[idx], cmap="gray")
    axes[i].set_title(f"Sample {idx}")
    axes[i].axis("off")
plt.suptitle("5 Random DICOM Images")
plt.tight_layout()
plt.show()

# Report slice count
print(
    f"[1A] There are {n_slices} slices in each image (Grid: {nSliceRows}x{nSliceCols})"
)

# Split images into 30 separate square slices -> 4D matrix without loops
T, H, W = images_3d.shape
slice_h = H // nSliceRows
slice_w = W // nSliceCols

# Reshape to separate the rows and cols, then transpose to group slices, then combine
data_4d = images_3d.reshape(T, nSliceRows, slice_h, nSliceCols, slice_w)
data_4d = data_4d.transpose(0, 1, 3, 2, 4)
data_4d = data_4d.reshape(T, n_slices, slice_h, slice_w)
print(f"[1A] Final 4D Matrix Shape: {data_4d.shape} (Time, Slices, Height, Width)")

## ====================================================================
## ======================= Q1B: Video View ============================
## ====================================================================
print("\n[1B] Starting video view... Press 'q' to stop early.")
delay = int(1000 / args.movie_fps)
max_frames = int(15 * args.movie_fps)  # Cap at 15 seconds

for t in range(min(T, max_frames)):
    # Extract the slice and normalize to 0-255 for OpenCV
    frame = data_4d[t, args.axial_slice_no, :, :]
    frame_norm = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    cv2.imshow("fMRI Axial Slice Movie", frame_norm)
    if cv2.waitKey(delay) & 0xFF == ord("q"):
        break
cv2.destroyAllWindows()

## ====================================================================
## ======================= Q1C: Cuts View =============================
## ====================================================================
t_idx = args.plot_trial_no
z_idx = args.axial_slice_no
x_idx = args.sagittal_slice_no
y_idx = args.coronal_slice_no

# Extract volumes at chosen time point
vol = data_4d[t_idx]  # Shape: (30, slice_h, slice_w)

axial_cut = vol[z_idx, :, :]
sagittal_cut = np.flip(vol[:, :, x_idx], axis=0)
coronal_cut = np.flip(vol[:, y_idx, :], axis=0)

# Bonus: Make cuts square
sagittal_cut_sq = cv2.resize(
    sagittal_cut, (slice_w, slice_h), interpolation=cv2.INTER_CUBIC
)
coronal_cut_sq = cv2.resize(
    coronal_cut, (slice_w, slice_h), interpolation=cv2.INTER_CUBIC
)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(f"Cuts View at Timepoint: {t_idx} (Slice: {z_idx})")

axes[0].imshow(axial_cut, cmap="gray")
axes[0].set_title(f"Axial cut, z={z_idx}")

axes[1].imshow(sagittal_cut_sq, cmap="gray")
axes[1].set_title(f"Sagittal cut, x={x_idx}")

axes[2].imshow(coronal_cut_sq, cmap="gray")
axes[2].set_title(f"Coronal cut, y={y_idx}")

for ax in axes:
    ax.axis("on")
plt.tight_layout()
plt.show()

## ====================================================================
## =========== Q2: Correlation with the Stimuli (Binary) ==============
## ====================================================================

# Create a time vector mapping
n_samples = data_4d.shape[0]
binary_stim_vectors = {
    1: np.zeros(n_samples),
    2: np.zeros(n_samples),
    3: np.zeros(n_samples),
}

# Construct binary stimulus with 4s delay
for i, cond in enumerate(exp_order):
    start_time = args.start_len + (i * args.stim_len) + args.hem_delay
    end_time = start_time + args.stim_on_len

    start_idx = int(start_time / TR)
    end_idx = int(end_time / TR)

    # Ensure we don't go out of bounds
    end_idx = min(end_idx, n_samples)
    if start_idx < n_samples:
        binary_stim_vectors[cond][start_idx:end_idx] = 1


def analyze_stimulus_vector(stim_dict, vector_type):
    """
    Compute and plot correlation analysis for each experimental condition.
    """
    time_vector = np.arange(n_samples) * TR
    flat_data = data_4d.reshape(
        n_samples, -1
    )  # Flatten spatial dimensions for fast loop

    for cond_key, stim_vec in stim_dict.items():
        cond_name = conditions[cond_key]

        # Vectorized Pearson r across all voxels at once
        x = stim_vec - stim_vec.mean()
        y = flat_data - flat_data.mean(axis=0)
        x_norm = np.linalg.norm(x)
        y_norm = np.linalg.norm(y, axis=0)

        valid = y_norm > 1e-6
        r_map_flat = np.zeros(flat_data.shape[1])
        r_map_flat[valid] = np.clip(np.dot(x, y[:, valid]) / (x_norm * y_norm[valid]), -1, 1)

        n = flat_data.shape[0]
        t_stat = r_map_flat[valid] * np.sqrt(n - 2) / np.sqrt(1 - r_map_flat[valid] ** 2 + 1e-15)
        p_map_flat = np.ones(flat_data.shape[1])
        p_map_flat[valid] = 2 * t_dist.sf(np.abs(t_stat), df=n - 2)

        r_map = r_map_flat.reshape(n_slices, slice_h, slice_w)

        # Plot Correlations for all 30 slices
        fig, axes = plt.subplots(nSliceRows, nSliceCols, figsize=(15, 10))
        fig.suptitle(
            f"{vector_type.capitalize()} | {cond_name} Motion | Threshold: {args.corr_thresh}"
        )

        # Colormap mapping (Red for pos, Blue for neg)
        cmap = plt.get_cmap("coolwarm")

        for idx in range(n_slices):
            ax = axes[idx // nSliceCols, idx % nSliceCols]
            slice_gray = data_4d[t_idx, idx, :, :]
            slice_rgb = cv2.cvtColor(
                cv2.normalize(
                    slice_gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
                ),
                cv2.COLOR_GRAY2RGB,
            )

            r_slice = r_map[idx]

            # Mask generation based on threshold
            pos_mask = r_slice > args.corr_thresh
            neg_mask = r_slice < -args.corr_thresh

            # Paint voxels
            slice_rgb[pos_mask] = [255, 0, 0]  # Red
            slice_rgb[neg_mask] = [0, 0, 255]  # Blue

            ax.imshow(slice_rgb)
            ax.axis("off")

        plt.tight_layout()
        plt.show()

        # Voxel Time Series plot (Find max correlation voxel)
        max_idx_flat = np.nanargmax(r_map_flat)
        best_r = r_map_flat[max_idx_flat]
        best_p = p_map_flat[max_idx_flat]
        z, y, x = np.unravel_index(max_idx_flat, (n_slices, slice_h, slice_w))

        best_voxel_ts = data_4d[:, z, y, x]

        plt.figure(figsize=(10, 4))
        plt.plot(time_vector, zscore(best_voxel_ts), label="voxel z", color="goldenrod")
        plt.plot(time_vector, zscore(stim_vec), label="stim z", color="navy")
        plt.title(
            f"{vector_type} - {cond_name}\nVoxel: ({x}, {y}, {z}) | R: {best_r:.3f} | p: {best_p:.3e}"
        )
        plt.xlabel("time (s)")
        plt.ylabel("z-score")
        plt.legend()
        plt.show()


analyze_stimulus_vector(binary_stim_vectors, "binary vector")

## ====================================================================
## ============================= Q3: HRF ==============================
## ====================================================================


def hrf(t_val, tau, n):
    return (
        ((t_val / tau) ** (n - 1))
        * np.exp(-t_val / tau)
        / (tau * math.factorial(n - 1))
    )


# Create HRF Kernel (twice the trial length)
t_hrf_vec = np.arange(0, args.stim_len * 2, TR)
hrf_kernel = np.array([hrf(t, args.tau, args.n) for t in t_hrf_vec])

hrf_stim_vectors = {}

for cond_key in [1, 2, 3]:
    # Convolve binary stimulus (without the 4s delay shift for accurate HRF modeling)
    raw_binary = np.zeros(n_samples)
    for i, cond in enumerate(exp_order):
        if cond == cond_key:
            s_idx = int((args.start_len + (i * args.stim_len)) / TR)
            e_idx = int((args.start_len + (i * args.stim_len) + args.stim_on_len) / TR)
            if s_idx < n_samples:
                raw_binary[s_idx : min(e_idx, n_samples)] = 1

    convolved = np.convolve(raw_binary, hrf_kernel)[:n_samples]
    hrf_stim_vectors[cond_key] = convolved

analyze_stimulus_vector(hrf_stim_vectors, "HRF vector")
