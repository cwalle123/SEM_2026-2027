# External imports
import itertools
import json
import os
import sys
import time
import multiprocessing as mp
import warnings
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms.functional as T
import torch

# Internal imports: the PSF physics, coefficient ranges, random vectors and grid logic are the ones of generate_psf_dataset_NEW.py.
# Everything is imported by name, so this file can replace it 1:1 in the CNN scripts:  import generate_psf_dataset_UNZOOMED as psf_gen
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_psf_dataset_NEW import (V, PSFGenerator, TorchPSFGenerator, aberration_bounds, aberration_function, aberration_labels,
                                      bin_image, coefficient_sets, cuda_available, dataset_name, defocus_values, electron_wavelength,
                                      format_time, grid_axes, make_aberration_sets, sets_from_shared, vector_labels)
from generate_psf_dataset_NEW import GridPSFDataset as FixedWindowGridPSFDataset

"""
UNZOOMED dataset: the same PSFs as generate_psf_dataset_NEW.py, but every PSF is saved whole instead of in a fixed window.
Every run saves two datasets in Data (V2 format)/, the original one and the same one rescaled for the CNN:

  PART 1, original   every PSF at its own size, with a fixed nm per pixel: 500 nm = 520 px (0.9615 nm/px). A PSF of 300 x 300 px is saved
                     as 300 x 300 px, so the number of pixels IS the size of the PSF. The CNN can't load this one (images of different sizes).
                     -> psf_9coef_A1-B2-A2-C3-A3_unzoomed_original_n3000.npz            (read it with load_unzoomed_psfs)
  PART 2, rescaled   the same PSFs, each rescaled to 128 x 128 px. Same fields as the generate_psf_dataset_NEW.py datasets,
                     so in the CNN only file_name changes.
                     -> psf_9coef_A1-B2-A2-C3-A3_unzoomed_rescaled_for_CNN_n3000.npz    (this one goes into the CNN)

Compared with generate_psf_dataset_NEW.py: same functions, same arguments (only crop, pixel_size and n are replaced by measured_pixel),
same random coefficients and train/val/test split for the same seed, same caching / resume, CPU workers and GPU batches.
"""

##################################################################################################################################################################################################################
"""Constants"""

measured_pixel = 500e-9 / 520           # nm per pixel of the unzoomed PSF before it is framed [m]: 500 nm = 520 px -> 0.9615 nm
bin_factor = 6                          # the PSF is computed on measured_pixel / 6 = 160 pm and summed per 6 x 6 block (training data: 150 pm x 18)
grid_sizes = (3072, 4096, 6144)         # FFT sizes: the smallest one that holds the largest PSF is used (3072 for every PSF at C1 = +-5 um)

frame_cut = 0.01                        # the PSF outline on each side is where the outer 1% of its light starts...
frame_scale = 1.344                     # ...and the frame is this much wider, so the PSF fills ~80% of it

##################################################################################################################################################################################################################
"""PART 1 (original): framing, the full PSF in a square of whole pixels at its own size"""

def find_frame(psf, edges):
    """Square frame (x0, x1, y0, y1) [m] around a PSF image, edges = pixel edges [m].
    Only uses the image, not the coefficients, so it also works on a PSF extracted from a real SEM image."""
    light = np.clip(psf, 0, None)
    outline = []
    for axis in (0, 1):                                                         # x, then y
        cumulative = np.concatenate([[0], np.cumsum(light.sum(axis=axis, dtype=np.float64))])
        outline.append(np.interp([frame_cut, 1 - frame_cut], cumulative / cumulative[-1], edges))
    half = frame_scale * max(high - low for low, high in outline) / 2
    cx, cy = [(low + high) / 2 for low, high in outline]
    return np.array([cx - half, cx + half, cy - half, cy + half])

def crop_psf(psf, pixel=measured_pixel):
    """Any square PSF image with pixels of `pixel` [m], optical axis in pixel N // 2 -> (the full PSF cut out at its own size: a square of
    whole pixels, float32, and its edges (x0, x1, y0, y1) [m] relative to the optical axis). Nothing is resampled: the pixels are the original ones."""
    N = len(psf)
    edges = (np.arange(N + 1) - N / 2) * pixel
    x0, x1, y0, y1 = find_frame(psf, edges)
    width = max(1, int(np.ceil((x1 - x0) / pixel - 1e-9)))                    # frame rounded up to whole pixels
    starts = [int(np.round((low + high) / (2 * pixel) + N / 2 - width / 2)) for low, high in ((x0, x1), (y0, y1))]
    out = np.zeros((width, width), dtype=np.float32)
    (sx, sy) = starts
    xs, ys = slice(max(sx, 0), min(sx + width, N)), slice(max(sy, 0), min(sy + width, N))
    out[ys.start - sy:ys.stop - sy, xs.start - sx:xs.stop - sx] = psf[ys, xs]  # zeros where the frame sticks out of the computed grid
    return out, np.array([sx - N / 2, sx + width - N / 2, sy - N / 2, sy + width - N / 2]) * pixel

##################################################################################################################################################################################################################
"""PART 1 (original): PSF generation"""

def ray_reach(vectors, alpha=20e-3):
    """Distance [m] from the axis to the outermost ray for each aberration vector (B, 10): the geometric radius of the PSF."""
    theta = np.linspace(-alpha, alpha, 101)
    TX, TY = np.meshgrid(theta, theta)
    inside = np.hypot(TX, TY) <= alpha
    slopes = [np.gradient(aberration_function(TX, TY, alpha, unit), theta, theta, edge_order=2) for unit in np.eye(10)]
    gy, gx = [np.stack([s[k][inside] for s in slopes]) for k in (0, 1)]         # (10, rays): linear in the coefficients
    return np.array([np.hypot(v @ gx, v @ gy).max() for v in np.atleast_2d(vectors)])

def grid_size(vectors, alpha=20e-3, measured_pixel=measured_pixel):
    """Smallest FFT size that holds all PSFs of these aberration vectors."""
    reach = 1.05 * ray_reach(vectors, alpha).max()
    for n in grid_sizes:
        if n * measured_pixel / bin_factor / 2 > reach:
            return n
    raise ValueError(f"PSF radius {reach * 1e9:.0f} nm is too big: add a larger size to grid_sizes")

class UnzoomedPSFGenerator:
    """Makes unzoomed PSFs for one microscope setting. The PSF itself comes from PSFGenerator (CPU) or TorchPSFGenerator (GPU),
    the exact generators of the training data, on an n x n grid of measured_pixel / bin_factor; it is binned to measured_pixel and the
    full PSF is cut out at its own size (crop_psf).
    Call: (B, 10) vectors [m] -> list of B square PSFs (each its own size, float32), frames (B, 4) [m], fraction of each PSF computed (B,)."""

    def __init__(self, voltage, alpha, measured_pixel, n, device="cpu", fft_workers=-1):
        self.size = n // bin_factor - 1 + (n // bin_factor) % 2                # odd, so the optical axis is in the middle pixel
        settings = (voltage, alpha, measured_pixel / bin_factor, n, self.size * bin_factor // 2)
        self.measured_pixel = measured_pixel
        self.device = device
        if device == "cpu":
            self._generator = PSFGenerator(*settings, fft_workers=fft_workers)
            self.name = "CPU"
        else:
            self._generator = TorchPSFGenerator(*settings, device)
            self.name = self._generator.name

    def unzoomed(self, vectors):
        """(B, 10) vectors [m] -> PSFs on the whole computed grid (B, size, size) at measured_pixel, and the fraction of each PSF in it (B,)."""
        if self.device == "cpu":
            psfs = [self._generator(v) for v in vectors]
            return np.stack([bin_image(p, self.size) for p in psfs]), np.array([p.sum() for p in psfs])
        return self._generator(vectors, self.size)

    def __call__(self, vectors):
        psfs, energy = self.unzoomed(np.atleast_2d(vectors))
        crops, frames = zip(*[crop_psf(p, self.measured_pixel) for p in psfs])
        return list(crops), np.stack(frames), np.asarray(energy)

def check_energy(energy, crops, where=""):
    """Same warning as generate_psf_dataset_NEW.py when part of a PSF is lost, plus one when the frame cuts off part of it."""
    if np.min(energy) < 0.99:
        warnings.warn(f"{where}{100 * (1 - np.min(energy)):.1f}% of a PSF falls outside the computed grid, add a larger size to grid_sizes")
    lost = 1 - min(float(crop.sum()) for crop in crops) / max(np.min(energy), 1e-12)
    if lost > 0.03:
        warnings.warn(f"{where}{100 * lost:.1f}% of a PSF falls outside its frame")

_generators = {}

def _shared_generator(voltage, alpha, measured_pixel, n, device):
    """One UnzoomedPSFGenerator per setting, kept because its setup takes much longer than one PSF."""
    key = (voltage, alpha, measured_pixel, n, device)
    if key not in _generators:
        _generators[key] = UnzoomedPSFGenerator(voltage, alpha, measured_pixel, n, device)
    return _generators[key]

def load_unzoomed_psfs(path):
    """Original dataset -> (all fields as a dict, psfs): psfs[i][c] is the PSF of sample i, channel c at its own size (psf_size[i, c] px square)."""
    with np.load(path) as data:
        fields = {key: data[key] for key in data.files}
    pixels, offsets, sizes = fields["psf_pixels"], fields["psf_offset"], fields["psf_size"]
    psfs = [[pixels[o:o + s * s].reshape(s, s) for o, s in zip(row_o, row_s)] for row_o, row_s in zip(offsets, sizes)]
    return fields, psfs

##################################################################################################################################################################################################################
"""PART 1 (original): dataset generation"""

_worker_generator = None

def _init_worker(voltage, alpha, measured_pixel, n):
    """Runs once in every worker process: builds that worker's own generator (1 FFT thread each, the processes give the parallelism)."""
    global _worker_generator
    _worker_generator = UnzoomedPSFGenerator(voltage, alpha, measured_pixel, n, "cpu", fft_workers=1)

def _make_set(args):
    """Worker task: all PSFs of one aberration set -> (index, PSFs at their own size, frames, fraction of each PSF computed)."""
    i, aberration_set = args
    crops, frames, energy = _worker_generator(aberration_set)
    return i, crops, frames, energy

def generate_training_dataset(n_samples, n_coefficients=9, out_size=128, voltage=V, alpha=20e-3, measured_pixel=measured_pixel,
                              defocus=defocus_values, bounds=aberration_bounds, val_fraction=0.1, test_fraction=0.1, seed=0,
                              filename=None, folder="Data (V2 format)", n_preview=3, checkpoint_every=10, n_workers=None,
                              device="auto", gpu_batch_sets=4):
    """RANDOM dataset: n_samples sets of 2 aberration vectors (same coefficients, C1 = +5 um, -5 um), every PSF saved whole.
    Saves two files: the original dataset (every PSF at its own size) and the dataset rescaled for the CNN (every PSF out_size x out_size px).
    Same arguments as generate_psf_dataset_NEW.generate_training_dataset, except crop, pixel_size and n, which are replaced by measured_pixel.
    With the same n_samples, n_coefficients, defocus and seed, sample i has exactly the same coefficients and split as in that file.
    filename = None gives a clear automatic name, e.g. psf_9coef_A1-B2-A2-C3-A3_unzoomed_original_n3000.npz
    (the rescaled dataset is then ..._unzoomed_rescaled_for_CNN_n3000.npz, see rescale_dataset_for_cnn). The original file contains:
      psf_pixels, psf_offset, psf_size                         -> the PSFs: PSF (i, c) is psf_pixels[psf_offset[i, c]:][:psf_size[i, c]**2]
                                                                  reshaped to psf_size[i, c] x psf_size[i, c]. Easiest: load_unzoomed_psfs(path).
                                                                  Every PSF sums to ~1 (the fraction of its light inside its frame).
      psf_size            (N, 2) int                          -> width of every PSF image [px]: the size of the PSF
      psf_width           (N, 2)                              -> the same in meters = psf_size * binned_pixel_size
      psf_frame           (N, 2, 4)                           -> edges x0, x1, y0, y1 of every PSF image [m], 0 = optical axis
      aberration_vectors  (N, 2, 10), labels (N, K), defocus_values, bounds, label_names, vector_labels, n_coefficients, active_mask,
      train_idx, val_idx, test_idx, voltage, alpha             -> exactly as in generate_psf_dataset_NEW.py
      pixel_size                                              -> pixel the PSFs are computed at [m] (160 pm)
      binned_pixel_size                                       -> nm per pixel of every saved PSF [m] (0.9615 nm), the same for all of them
    There is no 'images' field: the CNN takes the rescaled dataset, not this one.
    The first n_preview stacks are also saved as PNG at their own size (in <folder>/<dataset name>_previews/).
    Progress is cached every checkpoint_every sets: if the run stops, run it again with the same settings and it continues.
    n_workers = number of parallel CPU processes (default: half the CPU threads), lower it if your computer runs out of memory.
    device = "auto" (GPU if PyTorch sees one, else CPU), "cuda" or "cpu". On a CUDA out-of-memory error, lower gpu_batch_sets."""
    if n_coefficients not in coefficient_sets:
        raise ValueError(f"n_coefficients must be one of {list(coefficient_sets)}")
    active = coefficient_sets[n_coefficients]
    defocus = np.asarray(defocus, dtype=float)
    if filename is None:
        tag = "" if np.array_equal(defocus, defocus_values) else "_C1" + "".join(f"{1e6 * c1:+g}um" for c1 in defocus)
        filename = dataset_name(n_coefficients, n_samples, f"{tag}_unzoomed_original")
    print(f"Original dataset {filename}: random coefficients {active}, all others 0")

    shared, aberration_vectors = make_aberration_sets(n_samples, active, defocus, bounds, seed)   # deterministic from seed

    idx = np.random.default_rng(seed + 1).permutation(n_samples)
    n_test = int(test_fraction * n_samples)
    n_val = int(val_fraction * n_samples)
    test_idx, val_idx, train_idx = idx[:n_test], idx[n_test:n_test + n_val], idx[n_test + n_val:]

    folder = Path(__file__).parent / folder
    folder.mkdir(exist_ok=True)
    n = grid_size(aberration_vectors.reshape(-1, aberration_vectors.shape[-1]), alpha, measured_pixel)   # one FFT size for the whole dataset
    n_channels = len(defocus)

    # ----- Cache: the PSF pixels are appended to a .bin file on disk, progress (sizes, frames) is saved every checkpoint_every sets -----
    stem = Path(filename).stem
    cache_pixels = folder / f"{stem}_partial_pixels.bin"
    cache_progress = folder / f"{stem}_partial_progress.json"
    preview_folder = folder / f"{stem}_previews"
    if n_preview > 0:
        preview_folder.mkdir(exist_ok=True)
    settings = dict(n_samples=n_samples, n_coefficients=n_coefficients, voltage=voltage, alpha=alpha,
                    measured_pixel=measured_pixel, bin_factor=bin_factor, n=n, frame_cut=frame_cut, frame_scale=frame_scale,
                    defocus=defocus.tolist(), bounds=np.asarray(bounds).tolist(), seed=seed)
    sizes = np.zeros((n_samples, n_channels), dtype=np.int64)
    frames = np.zeros((n_samples, n_channels, 4))

    n_done = n_pixels = 0
    if cache_progress.exists() and cache_pixels.exists():
        progress = json.loads(cache_progress.read_text())
        if progress["settings"] != settings:
            raise ValueError(f"Found a cache made with different settings: delete {cache_pixels.name} and {cache_progress.name}, "
                             f"or use the same settings / another filename")
        n_done, n_pixels = progress["n_done"], progress["n_pixels"]
        sizes[:n_done], frames[:n_done] = progress["sizes"], progress["frames"]
        print(f"Resuming from cache: {n_done}/{n_samples} PSF sets already done")
    pixel_file = open(cache_pixels, "r+b" if n_done else "wb")
    pixel_file.truncate(4 * n_pixels)                                      # drop anything written after the last saved progress
    pixel_file.seek(4 * n_pixels)

    def save_progress(done):
        pixel_file.flush(); os.fsync(pixel_file.fileno())                  # pixels first, so the counter never points past saved data
        tmp = cache_progress.with_suffix(".tmp")
        tmp.write_text(json.dumps({"n_done": done, "n_pixels": n_pixels, "settings": settings,
                                   "sizes": sizes[:done].tolist(), "frames": frames[:done].tolist()}))
        for attempt in range(50):                                          # Windows refuses the swap while another program (VS Code, antivirus,
            try:                                                           # search indexer) briefly has the file open, so retry for up to ~5 s
                tmp.replace(cache_progress)                                # atomic, so a crash while writing can't corrupt the progress file
                break
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(0.1)

    start = first = None

    def handle(i, crops, frame, energy):
        """Stores one finished set (always called in order i = n_done, n_done+1, ...) and updates the cache and progress line."""
        nonlocal start, first, n_pixels
        if start is None:
            start, first = time.perf_counter(), i                         # time from the first finished set, so the setup doesn't skew the estimate
        check_energy(energy, crops, f"Sample {i}: ")
        for c, crop in enumerate(crops):
            pixel_file.write(np.ascontiguousarray(crop, dtype=np.float32).tobytes())
            n_pixels += crop.size
            sizes[i, c] = len(crop)
        frames[i] = frame
        if i < n_preview:                                                  # each PSF at its own size, scaled to its own max (preview only)
            fig, axes = plt.subplots(1, n_channels, figsize=(5 * n_channels, 5), squeeze=False)
            for ax, crop, f, c1 in zip(axes[0], crops, frame, defocus):
                ax.imshow(crop, origin="lower", cmap="inferno", interpolation="nearest", extent=np.array(f) * 1e9)
                ax.set_title(f"C1 = {1e6 * c1:+g} um: {len(crop)} x {len(crop)} px of {measured_pixel * 1e9:.4g} nm")
                ax.set_xlabel("x [nm]"); ax.set_ylabel("y [nm]")
            fig.tight_layout(); fig.savefig(preview_folder / f"preview_{i:05d}.png", dpi=80); plt.close(fig)

        done = i + 1
        if done % checkpoint_every == 0 or done == n_samples:
            save_progress(done)
        if done % 10 == 0 or done == n_samples:
            elapsed = time.perf_counter() - start
            rate = elapsed / max(done - first - 1, 1)                     # seconds per set in this run
            print(f"\rGenerated {done}/{n_samples} PSF sets ({100 * done / n_samples:.1f}%) | "
                  f"elapsed {format_time(elapsed)} | remaining ~{format_time(rate * (n_samples - done))}", end="", flush=True)

    if device == "auto":
        device = "cuda" if cuda_available() else "cpu"

    try:
        if device != "cpu":
            # ----- GPU: one process, gpu_batch_sets sets (x2 defocus values) per batched FFT -----
            generator = UnzoomedPSFGenerator(voltage, alpha, measured_pixel, n, device)
            print(f"Using GPU: {generator.name} ({gpu_batch_sets} sets per batch), FFT size {n}")
            for b in range(n_done, n_samples, gpu_batch_sets):
                batch = aberration_vectors[b:b + gpu_batch_sets]          # (S, 2, 10)
                crops, frame, energy = generator(batch.reshape(-1, batch.shape[-1]))
                for s in range(len(batch)):
                    k = slice(s * n_channels, (s + 1) * n_channels)
                    handle(b + s, crops[k], frame[k], energy[k])
        else:
            # ----- CPU: parallel worker processes, one set per task -----
            if n_workers is None:
                n_workers = max(1, (os.cpu_count() or 2) // 2)
            print(f"Using CPU: {n_workers} worker process(es), FFT size {n}; setting up the PSF generator takes a few seconds per worker")
            tasks = ((i, aberration_vectors[i]) for i in range(n_done, n_samples))
            with mp.Pool(n_workers, initializer=_init_worker, initargs=(voltage, alpha, measured_pixel, n)) as pool:
                for i, crops, frame, energy in pool.imap(_make_set, tasks):   # imap keeps the order, so the cache always holds sets 0..done-1
                    handle(i, crops, frame, energy)
    finally:
        pixel_file.close()
    print()

    active_mask = np.isin(aberration_labels, active)
    active_bounds = np.asarray(bounds)[active_mask]
    low, high = active_bounds[:, 0], active_bounds[:, 1]
    labels = (shared[:, active_mask] / (high - low)).astype(np.float32)   # same labels as generate_psf_dataset_NEW.py
    offsets = np.concatenate([[0], np.cumsum(sizes.ravel() ** 2)[:-1]]).reshape(sizes.shape)

    np.savez_compressed(folder / filename, psf_pixels=np.fromfile(cache_pixels, dtype=np.float32), psf_offset=offsets, psf_size=sizes,
                        psf_width=sizes * measured_pixel, psf_frame=frames, labels=labels, aberration_vectors=aberration_vectors,
                        defocus_values=defocus, bounds=active_bounds, label_names=np.array(active), vector_labels=np.array(vector_labels),
                        n_coefficients=n_coefficients, active_mask=active_mask,
                        voltage=voltage, alpha=alpha, pixel_size=measured_pixel / bin_factor, binned_pixel_size=measured_pixel,
                        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
    print(f"Saved {n_samples} samples to {folder / filename}")
    print(f"PSF sizes: {sizes.min()} to {sizes.max()} px of {measured_pixel * 1e9:.4g} nm "
          f"({sizes.min() * measured_pixel * 1e9:.0f} to {sizes.max() * measured_pixel * 1e9:.0f} nm)")

    cache_pixels.unlink(); cache_progress.unlink()

    # ----- PART 2: the same PSFs rescaled to out_size x out_size px, in a second file (the original file stays) -----
    rescale_dataset_for_cnn(filename, out_size, folder.resolve(), n_preview)

##################################################################################################################################################################################################################
"""PART 2 (rescaled for the CNN): every PSF of the original dataset -> 128 x 128 px, ready for the CNN"""

def rescale_psf(psf, out_size=128):
    """Square PSF image of any size (w x w) -> out_size x out_size float32 with the same total intensity.
    Every new pixel gets the light of the part of the old image it covers (area weighting): no interpolation or smoothing."""
    # w = len(psf)
    # old = np.arange(w + 1) / w                                                  # old pixel edges, image width = 1
    # new = np.arange(out_size + 1) / out_size
    # shared = np.minimu<(new[1:, None], old[None, 1:]) - np.maximum(new[:-1, None], old[None, :-1])
    # weights = np.clip(shared, 0, None) * w                                      # fraction of old pixel j that lies in new pixel i


    #Using antialiasing and no re-normalisation:
    w=len(psf)
    psf=torch.from_numpy(psf).resize(1,w,w) 

    #Uses antialiasing... better for the model when downscaling, I used the torch.tensor here as they expect a shape (...,H,W)

    psf= T.resize(psf,size=(out_size,out_size),antialias=True)

    out= psf.numpy() 

    return out.astype(np.float32) #Manages so we get the right format (np.float 32)

def rescaled_name(filename):
    """psf_..._unzoomed_original_n3000.npz -> psf_..._unzoomed_rescaled_for_CNN_n3000.npz (added at the end for a filename without "_original")."""
    stem, tag = Path(filename).stem, "_rescaled_for_CNN"
    return (stem.replace("_original", tag) if "_original" in stem else stem + tag) + ".npz"

def rescale_dataset_for_cnn(filename, out_size=128, folder="Data (V2 format)", n_preview=3):
    """Original dataset (filename, in folder) -> the rescaled dataset next to it, ready for the CNN. The original file is not changed.
    generate_training_dataset calls this by itself. Only call it directly if you have the original dataset but not the rescaled one.
    The rescaled file has the same fields as the generate_psf_dataset_NEW.py datasets:
      images              (N, 2, out_size, out_size) float32  -> every PSF rescaled to out_size x out_size, each sums to ~1
      labels, aberration_vectors, defocus_values, bounds, label_names, vector_labels, n_coefficients, active_mask,
      train_idx, val_idx, test_idx, voltage, alpha, pixel_size, binned_pixel_size: copied from the original dataset
    plus the size of every PSF, which the rescaled images no longer show:
      psf_size (N, 2) [px], psf_width (N, 2) [m], psf_frame (N, 2, 4) [m]     -> copied from the original dataset
      image_pixel         (N, 2)                              -> size of one pixel of every rescaled image [m] = psf_width / out_size"""
    folder = Path(__file__).resolve().parent / folder
    source = folder / filename
    fields, psfs = load_unzoomed_psfs(source)
    print(f"Rescaling for the CNN: {len(psfs)} PSF sets of {fields['psf_size'].min()} to {fields['psf_size'].max()} px -> {out_size} x {out_size} px")

    images = np.stack([np.stack([rescale_psf(psf, out_size) for psf in channels]) for channels in psfs])
    for key in ("psf_pixels", "psf_offset"):                                    # the original PSFs, replaced by images
        del fields[key]
    target = folder / rescaled_name(filename)
    np.savez_compressed(target, images=images, image_pixel=fields["psf_width"] / out_size, **fields)
    print(f"Saved rescaled images {images.shape} to {target}")

    if n_preview > 0:                                                           # original PSF next to its rescaled version
        preview_folder = folder / f"{target.stem}_previews"
        preview_folder.mkdir(exist_ok=True)
        for i in range(min(n_preview, len(psfs))):
            fig, axes = plt.subplots(len(psfs[i]), 2, figsize=(10, 5 * len(psfs[i])), squeeze=False)
            for (left, right), psf, image in zip(axes, psfs[i], images[i]):
                left.imshow(psf, origin="lower", cmap="inferno", interpolation="nearest")
                left.set_title(f"Original: {len(psf)} x {len(psf)} px (its real size)")
                right.imshow(image, origin="lower", cmap="inferno", interpolation="nearest")
                right.set_title(f"Rescaled: {out_size} x {out_size} px (CNN input)")
            fig.tight_layout(); fig.savefig(preview_folder / f"preview_{i:05d}.png", dpi=80); plt.close(fig)
    return target

##################################################################################################################################################################################################################
"""On-the-fly CNN input (nothing saved): PART 1 and PART 2 in one go"""

def make_cnn_input(aber, image_size=128, defocus=defocus_values, device="auto"):
    """Aberration coefficients [A1r, ..., A3i] [m] -> unstandardised CNN input (1, len(defocus), image_size, image_size) float32 tensor:
    nothing saved, made exactly like the images of the rescaled dataset.
    Same use as make_cnn_input in ConvolutionalNeural_Net_Iter.6/Helpers_CNN.py (which makes the fixed-window images)."""
    import torch
    aber = np.asarray(aber, dtype=float)
    outside = (aber < aberration_bounds[:, 0]) | (aber > aberration_bounds[:, 1])
    if outside.any():
        print(f"Warning: {[l for l, o in zip(aberration_labels, outside) if o]} outside the training bounds, the CNN never saw such PSFs")
    vectors = sets_from_shared(aber[None, :], defocus)[0]
    if device == "auto":
        device = "cuda" if cuda_available() else "cpu"
    crops, _, energy = _shared_generator(V, 20e-3, measured_pixel, grid_size(vectors), device)(vectors)   # PART 1
    check_energy(energy, crops)
    return torch.from_numpy(np.stack([rescale_psf(c, image_size) for c in crops])[None])   # PART 2

class GridPSFDataset(FixedWindowGridPSFDataset):
    """GRID dataset that is never saved, exactly like GridPSFDataset in generate_psf_dataset_NEW.py (same methods: len, [idx], batches,
    n_batches, coefficients, labels, aberration_vectors, image_std). Nothing is saved, so every batch goes through PART 1 and PART 2 at once
    and comes out as rescaled 128 x 128 CNN input (the PSF sizes are not kept here: use the saved datasets for those).
    Same arguments, except crop, pixel_size and n, which are replaced by measured_pixel."""

    def __init__(self, step, n_coefficients=3, midpoints=False, defocus=defocus_values,
                 out_size=128, voltage=V, alpha=20e-3, measured_pixel=measured_pixel, bounds=aberration_bounds,
                 device="auto", out_device="cpu", gpu_batch_psfs=12):
        if n_coefficients not in coefficient_sets:
            raise ValueError(f"n_coefficients must be one of {list(coefficient_sets)}")
        if device == "auto":
            device = "cuda" if cuda_available() else "cpu"

        self.step = step
        self.n_coefficients = n_coefficients
        self.label_names = coefficient_sets[n_coefficients]
        self._idx = [aberration_labels.index(label) for label in self.label_names]
        self.bounds = np.asarray(bounds)[self._idx]
        self.grid_start, self.grid_step, self.grid_count = grid_axes(n_coefficients, step, np.asarray(bounds), midpoints)
        self.split = "val" if midpoints else "train"
        self.defocus = np.asarray(defocus, dtype=float)
        self.out_size = out_size
        self.out_device = out_device
        self.gpu_batch_psfs = gpu_batch_psfs
        self.binned_pixel_size = measured_pixel
        self.n_sets = int(np.prod(self.grid_count))

        # FFT size from the corners of the grid: the PSF radius is largest at a corner (it is convex in the coefficients)
        corners = np.array(list(itertools.product(*[(s, s + d * (c - 1)) for s, d, c in zip(self.grid_start, self.grid_step, self.grid_count)])))
        shared = np.zeros((len(corners), len(aberration_labels)))
        shared[:, self._idx] = corners
        n = grid_size(sets_from_shared(shared, self.defocus).reshape(-1, len(aberration_labels) + 1), alpha, measured_pixel)
        self._generator = _shared_generator(voltage, alpha, measured_pixel, n, device)

        seconds = self.n_sets * len(self.defocus) / 3 * (0.025 if device != "cpu" else 1.3)
        print(f"Grid {self.split} set over {self.label_names}: {' x '.join(str(c) for c in self.grid_count)} = {self.n_sets} sets "
              f"x {len(self.defocus)} channels, unzoomed, made batch by batch on {self._generator.name} (~{format_time(seconds)} per pass over the grid)")

    def _generate(self, indices):
        """Computes the PSF sets of these indices -> (B, C, out_size, out_size) float32 numpy array, rescaled for the CNN."""
        vectors = self.aberration_vectors(indices).reshape(-1, len(aberration_labels) + 1)
        images = np.empty((len(vectors), self.out_size, self.out_size), dtype=np.float32)
        for b in range(0, len(vectors), self.gpu_batch_psfs):
            crops, _, energy = self._generator(vectors[b:b + self.gpu_batch_psfs])           # PART 1
            check_energy(energy, crops)
            images[b:b + len(crops)] = [rescale_psf(crop, self.out_size) for crop in crops]         # PART 2
        return images.reshape(-1, len(self.defocus), self.out_size, self.out_size)

def grid_datasets(step, n_coefficients=3, **kwargs):
    """Training grid + validation grid (the midpoints between the training points), unzoomed.
    Takes the same arguments as GridPSFDataset, e.g. train_set, val_set = grid_datasets(0.1, 3)."""
    return (GridPSFDataset(step, n_coefficients, midpoints=False, **kwargs),
            GridPSFDataset(step, n_coefficients, midpoints=True, **kwargs))

#########################################################################################################
"""Run this file"""

def main():
    make_random = True       # random coefficients, saved as two files (original + rescaled for the CNN) with a train/val/test split inside
    check_grid = False       # grid data is NOT saved: this only builds the on-the-fly grid datasets and makes one batch as a check

    # Same samples as generate_psf_dataset_NEW.py with the same settings. Always saves both files in Data (V2 format)/:
    #     psf_9coef_A1-B2-A2-C3-A3_unzoomed_original_n3000.npz            every PSF at its own size
    #     psf_9coef_A1-B2-A2-C3-A3_unzoomed_rescaled_for_CNN_n3000.npz    every PSF 128 x 128 px: use this one as file_name in the CNN
    if make_random:
        generate_training_dataset(n_samples=30, n_coefficients=9)

    # Only have the original dataset? Then rescale it without computing the PSFs again:
    #     rescale_dataset_for_cnn("psf_9coef_A1-B2-A2-C3-A3_unzoomed_original_n3000.npz")

    # In the CNN (add the PSF_from_Image folder to sys.path first):
    #     from generate_psf_dataset_UNZOOMED import grid_datasets
    #     train_set, val_set = grid_datasets(step=0.1, n_coefficients=3)
    #     for x_batch, y_batch in train_set.batches(batch_size=500): ...                                 # (500, 2, 128, 128), (500, 3)
    if check_grid:
        train_set, val_set = grid_datasets(step=0.1, n_coefficients=3)
        for k, (x, y) in enumerate(train_set.batches(batch_size=500)):
            print(f"Check: batch {k + 1}/{train_set.n_batches(500)}: images {tuple(x.shape)}, labels {tuple(y.shape)} "
                  f"in [{y.min():.2f}, {y.max():.2f}]")

if __name__ == "__main__":
    main()
