# External imports
import json
import sys
import time
import warnings
from functools import lru_cache
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
# Internal imports: the PSF physics, coefficient ranges and random vectors are the ones of the existing dataset generator
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_psf_dataset_NEW import (V, PSFGenerator, TorchPSFGenerator, aberration_bounds, aberration_function, aberration_labels,
                                      bin_image, coefficient_sets, cuda_available, dataset_name, defocus_values, format_time,
                                      make_aberration_sets, sets_from_shared, vector_labels)

"""
FITTED dataset: every PSF fills the same part of a 128 x 128 image, whatever its real size.
generate_psf_dataset_NEW.py uses one fixed window (128 px of 2.7 nm), so small PSFs cover only a few pixels of the CNN input. Here:
  1. The PSF is made with the same generator, on pixels of a fixed size: 500 nm = 520 px (0.9615 nm per pixel).
  2. A square frame is put around the PSF, using only the image itself (see find_frame). It is a fixed factor larger than the PSF.
  3. The frame is resampled to 128 x 128 px. Nothing is interpolated: a PSF of 30 px across becomes visibly blocky and a PSF of 300 px is
     averaged down, so small PSFs carry less detail. That is the physical resolution limit of the 0.9615 nm pixel.
The images no longer show the absolute size of the PSF. The size is saved separately (frame_width), and the network can still find the
coefficients because C1 is the same known value in every sample: only the ratio to C1 has to be read from the shape.
The .npz has the same images / labels / bounds fields as generate_psf_dataset_NEW.py, so the CNN script loads it unchanged.
"""

##################################################################################################################################################################################################################
"""Constants"""

measured_pixel = 500e-9 / 520           # nm per pixel before fitting [m]: 500 nm = 520 px -> 0.9615 nm
alpha = 20e-3                           # half opening angle [rad]
bin_factor = 6                          # the PSF is computed on measured_pixel / 6 = 160 pm and summed per 6 x 6 block (the training data: 150 pm)
grid_sizes = (3072, 4096, 6144)         # FFT sizes: the smallest one that holds the largest PSF is used (3072 for all PSFs at C1 = +-5 um)

frame_cut = 0.01                        # the PSF outline on each side is where the outer 1% of the light starts...
frame_scale = 1.344                     # ...and the frame is this much wider, so that the PSF fills ~80% of the image

##################################################################################################################################################################################################################
"""Fitting a PSF image into a fixed number of pixels"""

def find_frame(psf, edges):
    """Square frame (x0, x1, y0, y1) [m] around a PSF image. edges = pixel edges [m].
    Only uses the image, not the coefficients, so it also works on a PSF extracted from a real SEM image."""
    light = np.clip(psf, 0, None)
    outline = []
    for axis in (0, 1):                                                         # x, then y
        cumulative = np.concatenate([[0], np.cumsum(light.sum(axis=axis, dtype=np.float64))])
        outline.append(np.interp([frame_cut, 1 - frame_cut], cumulative / cumulative[-1], edges))
    half = frame_scale * max(high - low for low, high in outline) / 2
    cx, cy = [(low + high) / 2 for low, high in outline]
    return np.array([cx - half, cx + half, cy - half, cy + half])

def resample(psf, edges, frame, out_size):
    """The part of the image inside the frame on out_size x out_size pixels. Every new pixel gets the light that falls on its own area,
    so the total intensity is kept and no detail is invented, both for enlarging and for shrinking."""
    def overlap(low, high):
        new = np.linspace(low, high, out_size + 1)
        shared = np.minimum(new[1:, None], edges[None, 1:]) - np.maximum(new[:-1, None], edges[None, :-1])
        return np.clip(shared, 0, None) / np.diff(edges)                        # fraction of old pixel j that lies in new pixel i
    return overlap(*frame[2:]) @ psf @ overlap(*frame[:2]).T

def fit_psf(psf, pixel=measured_pixel, out_size=128):
    """Any square PSF image with pixels of `pixel` [m] -> (fitted out_size x out_size image, frame [m] relative to the image centre)."""
    edges = (np.arange(len(psf) + 1) - len(psf) / 2) * pixel
    frame = find_frame(psf, edges)
    return resample(psf, edges, frame, out_size).astype(np.float32), frame

##################################################################################################################################################################################################################
"""PSF generation"""

def ray_reach(vectors):
    """Distance [m] from the axis to the outermost ray, for each aberration vector (B, 10): the geometric radius of the PSF."""
    theta = np.linspace(-alpha, alpha, 101)
    TX, TY = np.meshgrid(theta, theta)
    inside = np.hypot(TX, TY) <= alpha
    slopes = [np.gradient(aberration_function(TX, TY, alpha, unit), theta, theta, edge_order=2) for unit in np.eye(10)]
    gy, gx = [np.stack([s[k][inside] for s in slopes]) for k in (0, 1)]         # (10, rays): linear in the coefficients
    return np.array([np.hypot(v @ gx, v @ gy).max() for v in np.atleast_2d(vectors)])

def grid_size(vectors):
    """Smallest FFT size that holds all PSFs of these aberration vectors."""
    reach = 1.05 * ray_reach(vectors).max()
    for n in grid_sizes:
        if n * measured_pixel / bin_factor / 2 > reach:
            return n
    raise ValueError(f"PSF radius {reach * 1e9:.0f} nm is too big: add a larger size to grid_sizes")

@lru_cache(maxsize=2)
def get_generator(n, device):
    """One PSF generator per setting, kept because its setup takes much longer than one PSF."""
    size = n // bin_factor - 1 + (n // bin_factor) % 2                          # odd, so the optical axis is in the middle pixel
    settings = (V, alpha, measured_pixel / bin_factor, n, size * bin_factor // 2)
    if device == "cpu":
        generator = PSFGenerator(*settings)
        return lambda vectors: [bin_image(generator(v), size) for v in vectors]
    generator = TorchPSFGenerator(*settings, device)
    return lambda vectors: generator(vectors, size)[0]

def pick_device(device):
    return ("cuda" if cuda_available() else "cpu") if device == "auto" else device

def make_fitted_psfs(vectors, out_size=128, n=None, device="auto"):
    """Aberration vectors (B, 10) [m] -> fitted images (B, out_size, out_size) float32 and their frames (B, 4) [m]."""
    vectors = np.atleast_2d(vectors)
    psfs = get_generator(n or grid_size(vectors), pick_device(device))(vectors)
    images, frames = zip(*[fit_psf(psf, out_size=out_size) for psf in psfs])
    lost = 1 - min(image.sum() for image in images)
    if lost > 0.03:
        warnings.warn(f"{100 * lost:.1f}% of a PSF falls outside its frame")
    return np.stack(images), np.stack(frames)

def make_cnn_input(aber, image_size=128, defocus=defocus_values):
    """Aberration coefficients [A1r, ..., A3i] [m] -> unstandardised CNN input (1, 2, image_size, image_size) float32 tensor, made exactly
    like the images in the fitted dataset. Same use as make_cnn_input in Helpers_CNN.py, which makes the fixed-window images."""
    import torch
    aber = np.asarray(aber, dtype=float)
    outside = (aber < aberration_bounds[:, 0]) | (aber > aberration_bounds[:, 1])
    if outside.any():
        print(f"Warning: {[l for l, o in zip(aberration_labels, outside) if o]} outside the training bounds, the CNN never saw such PSFs")
    return torch.from_numpy(make_fitted_psfs(sets_from_shared(aber[None, :], defocus)[0], image_size)[0][None])

##################################################################################################################################################################################################################
"""Dataset generation"""

def generate_fitted_dataset(n_samples, n_coefficients=9, defocus=defocus_values, out_size=128, val_fraction=0.1, test_fraction=0.1, seed=0,
                            filename=None, folder="Data (V2 format)", n_preview=3, checkpoint_every=10, device="auto", gpu_batch_sets=4):
    """Generates n_samples sets of PSFs (same random coefficients, one image per C1 in defocus) and saves one .npz.
    With the same n_samples, n_coefficients and seed, sample i has the same coefficients as in generate_psf_dataset_NEW.py.
    Same fields as generate_psf_dataset_NEW.py, except that the pixel size now differs per image:
      images         (N, C, out_size, out_size) float32  -> fitted PSFs; each sums to the fraction of its light in the frame (~1)
      frame          (N, C, 4)                           -> frame x0, x1, y0, y1 of every image [m]
      frame_width    (N, C)                              -> its width [m]: the size information that is no longer visible in the image
      image_pixel    (N, C)                              -> nm per pixel of every fitted image [m] = frame_width / out_size
      measured_pixel                                     -> nm per pixel before fitting [m]
      labels, bounds, label_names, aberration_vectors, defocus_values, ..., train_idx, val_idx, test_idx: see generate_psf_dataset_NEW.py
    If the run stops, run it again with the same settings and it continues. On a CUDA out-of-memory error, lower gpu_batch_sets."""
    active = coefficient_sets[n_coefficients]
    defocus = np.asarray(defocus, dtype=float)
    if filename is None:
        tag = "" if np.array_equal(defocus, defocus_values) else "_C1" + "".join(f"{1e6 * c1:+g}um" for c1 in defocus)
        filename = dataset_name(n_coefficients, n_samples, f"_fitted{tag}")
    folder = Path(__file__).resolve().parent / folder
    folder.mkdir(exist_ok=True)
    stem = Path(filename).stem
    device = pick_device(device)

    shared, _ = make_aberration_sets(n_samples, active, defocus, aberration_bounds, seed)
    vectors = sets_from_shared(shared, defocus)                                 # (N, C, 10)
    n = grid_size(vectors.reshape(-1, vectors.shape[-1]))                       # one FFT size for the whole dataset
    print(f"Dataset {filename}: random coefficients {active}, C1 = {', '.join(f'{1e6 * c1:+g}' for c1 in defocus)} um, "
          f"{out_size} x {out_size} px, FFT size {n}, on {device}")

    # ----- Cache: images go straight to a .npy file on disk, the frames and the progress to a small .json -----
    cache_images = folder / f"{stem}_partial_images.npy"
    cache_progress = folder / f"{stem}_partial_progress.json"
    settings = dict(n_samples=n_samples, n_coefficients=n_coefficients, defocus=defocus.tolist(), out_size=out_size, seed=seed, n=n,
                    voltage=V, alpha=alpha, measured_pixel=measured_pixel, bin_factor=bin_factor, frame_cut=frame_cut,
                    frame_scale=frame_scale, bounds=aberration_bounds.tolist())
    frames = np.zeros((n_samples, len(defocus), 4))
    n_done = 0
    if cache_progress.exists() and cache_images.exists():
        progress = json.loads(cache_progress.read_text())
        if progress["settings"] != settings:
            raise ValueError(f"Found a cache made with different settings: delete {cache_images.name} and {cache_progress.name}, "
                             f"or use the same settings / another filename")
        images = np.lib.format.open_memmap(cache_images, mode="r+")
        n_done = progress["n_done"]
        frames[:n_done] = progress["frames"]
        print(f"Resuming from cache: {n_done}/{n_samples} PSF sets already done")
    else:
        images = np.lib.format.open_memmap(cache_images, mode="w+", dtype=np.float32, shape=(n_samples, len(defocus), out_size, out_size))

    def save_progress(done):
        images.flush()                                                          # images first, so the counter never points past saved data
        tmp = cache_progress.with_suffix(".tmp")
        tmp.write_text(json.dumps({"n_done": done, "settings": settings, "frames": frames[:done].tolist()}))
        for attempt in range(50):                                               # Windows refuses the swap while another program has the file open
            try:
                tmp.replace(cache_progress)
                break
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(0.1)

    batch_sets = gpu_batch_sets if device != "cpu" else 1
    start, first, last_saved = None, n_done, n_done
    for b in range(n_done, n_samples, batch_sets):
        batch = vectors[b:b + batch_sets]
        done = b + len(batch)
        fitted, frame = make_fitted_psfs(batch.reshape(-1, batch.shape[-1]), out_size, n, device)
        images[b:done] = fitted.reshape(len(batch), len(defocus), out_size, out_size)
        frames[b:done] = frame.reshape(len(batch), len(defocus), 4)

        if start is None:
            start, first = time.perf_counter(), done                            # time from the first finished batch, so the setup doesn't count
        if done - last_saved >= checkpoint_every or done == n_samples:
            save_progress(done)
            last_saved = done
            elapsed = time.perf_counter() - start
            print(f"\rGenerated {done}/{n_samples} PSF sets ({100 * done / n_samples:.1f}%) | elapsed {format_time(elapsed)} | "
                  f"remaining ~{format_time(elapsed / max(done - first, 1) * (n_samples - done))}", end="", flush=True)
    print()

    if n_preview > 0:
        preview_folder = folder / f"{stem}_previews"
        preview_folder.mkdir(exist_ok=True)
        for i in range(min(n_preview, n_samples)):                              # each panel scaled to its own max (preview only)
            plt.imsave(preview_folder / f"preview_{i:05d}.png", np.hstack([im / im.max() for im in images[i]]), cmap="inferno", origin="lower")

    idx = np.random.default_rng(seed + 1).permutation(n_samples)                # same split as generate_psf_dataset_NEW.py
    n_test, n_val = int(test_fraction * n_samples), int(val_fraction * n_samples)
    active_mask = np.isin(aberration_labels, active)
    bounds = aberration_bounds[active_mask]
    labels = (shared[:, active_mask] / (bounds[:, 1] - bounds[:, 0])).astype(np.float32)
    frame_width = frames[:, :, 1] - frames[:, :, 0]
    np.savez_compressed(folder / filename, images=np.asarray(images), labels=labels, aberration_vectors=vectors, defocus_values=defocus,
                        bounds=bounds, label_names=np.array(active), vector_labels=np.array(vector_labels), n_coefficients=n_coefficients,
                        active_mask=active_mask, voltage=V, alpha=alpha, measured_pixel=measured_pixel, frame=frames, frame_width=frame_width,
                        image_pixel=frame_width / out_size, test_idx=idx[:n_test], val_idx=idx[n_test:n_test + n_val],
                        train_idx=idx[n_test + n_val:])
    print(f"Saved {n_samples} samples to {folder / filename}")
    print(f"PSF frames before fitting: {frame_width.min() / measured_pixel:.0f} to {frame_width.max() / measured_pixel:.0f} px wide")

    del images                                                                  # close the memmap before deleting the cache
    cache_images.unlink(); cache_progress.unlink()

#########################################################################################################
"""Run this file"""

def main():
    # C1 of the two channels [m]. The smaller |C1|, the smaller the PSFs and the blockier the fitted images.
    # Every C1 pair gets its own file name, e.g. defocus=np.array([1e-6, -1e-6]) -> psf_9coef_A1-B2-A2-C3-A3_fitted_C1+1um-1um_n3000.npz
    generate_fitted_dataset(n_samples=3000, n_coefficients=9, defocus=defocus_values)

if __name__ == "__main__":
    main()
