"""SEM images of the droplet (sample.py) made with a random aberrated probe from PSF_from_Image, in overfocus and underfocus.
Run: python sem_image.py   -> new random probe, saves the sample, both images, both PSFs and the aberration vectors to Data/, then plots.

The image is ONE convolution of the sample with ONE PSF:   image = sample (*) PSF
so Extract_PSF.py gets the PSF back exactly with PSF = IFFT( FFT(image) / FFT(sample) )."""
# External imports
import json
import math
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import numpy as np
import scipy.fft
import matplotlib.pyplot as plt
# Internal imports: the probe and the random aberrations come from the exact same code as the CNN training data (PSF_from_Image)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "PSF_from_Image"))
import inspect
from generate_psf_dataset_NEW import (PSFGenerator, aberration_function, electron_wavelength, make_aberration_sets,
                                      coefficient_sets, defocus_values, aberration_bounds, aberration_labels, vector_labels,
                                      generate_training_dataset, bin_image)
from sample import Droplet, base_diameter, contact_angle

##################################################################################################################################################################################################################
"""How the image is made

  1. sample = the secondary-electron (SE) signal of the droplet seen from straight above, per pixel:
       * secant law: the SE yield grows as 1/cos(tilt) of the surface, so the steep rim of the drop is bright
       * detector: in-lens (same from all directions) or Everhart-Thornley (side detector, shades the far side)
       * yield_ratio: SE yield of the liquid relative to the substrate
  2. PSF = probe intensity for the full aberration vector [C1, A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i] from PSFGenerator
     (PSF_from_Image/generate_psf_dataset_NEW.py), summed per image pixel, centred in an image-sized array.
     The image pixel is the CNN PSF pixel (2.7 nm), so the central 128 x 128 of the PSF (crop_psf) is directly a CNN-sized PSF;
     the image itself can be any size (default 1024 x 1024, a typical SEM frame).
  3. image = sample (*) PSF: one convolution, done with FFTs, so the image wraps around at the edges.

The drop is centred ON pixel N // 2 (not between two pixels). Centred between pixels, the spectrum of the symmetric sample
would be exactly zero on the Nyquist row and column, where I / S cannot be divided."""

##################################################################################################################################################################################################################
"""Settings"""

defocus = float(defocus_values.max())   # |C1| of the two images [m], taken from the CNN channels in generate_psf_dataset_NEW (+C1, -C1)

# Grid of the CNN training PSFs, read from the defaults of generate_psf_dataset_NEW.generate_training_dataset so the two can never
# drift apart: fine pixel 150 pm on an n = 3072 grid, the central 2 * crop = 2304 fine pixels binned by 18 to 128 x 128 px of 2.7 nm.
dataset_grid = {k: v.default for k, v in inspect.signature(generate_training_dataset).parameters.items()
                if k in ("pixel_size", "n", "crop", "out_size")}
pixel_size = dataset_grid["pixel_size"] * (2 * dataset_grid["crop"] // dataset_grid["out_size"])   # image pixel = CNN PSF pixel (2.7 nm)
psf_size = dataset_grid["out_size"]     # the CNN PSF is psf_size x psf_size (128 x 128)
cnn_pixel_size = pixel_size             # same value, for code where a pixel_size argument hides the module setting
image_size = 1024                       # pixels per side, a typical SEM frame (1024 x 1024); field of view = 1024 x 2.7 nm = 2.76 um
# Sign convention: C1 > 0 is called OVERFOCUS and C1 < 0 UNDERFOCUS here (the usual convention, e.g. Krivanek).
# If PSF_from_Image uses the opposite convention, only the two labels swap; the images themselves do not change.

@dataclass
class Microscope:
    voltage: float = 30e3           # accelerating voltage [V]
    alpha: float = 20e-3            # half opening angle [rad]

@dataclass
class Detector:
    kind: str = "in-lens"           # "in-lens" or "etd"
    azimuth: float = 0.0            # direction of the ETD in the image plane [deg], 0 = +x
    elevation: float = 30.0         # elevation of the ETD above the sample plane [deg]
    strength: float = 0.6           # how strongly the ETD favours surfaces facing it (0 = no shading)
    max_tilt: float = 80.0          # secant law cap [deg]
    yield_ratio: float = 1.0        # SE yield liquid / substrate

@dataclass
class SEMResult:
    droplet: Droplet
    microscope: Microscope
    detector: Detector
    aberrations: np.ndarray         # (10,) [C1, A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i] [m]
    pixel_size: float               # [m]
    x: np.ndarray                   # pixel centre coordinates [m], same for y
    height: np.ndarray              # height of the surface seen from above [m]
    sample: np.ndarray              # ideal SE signal: what a perfect (delta) probe would record
    psf: np.ndarray                 # the PSF used, image-sized, centre at index N // 2
    image: np.ndarray               # sample (*) psf
    compute_time: float = 0.0

    @property
    def extent(self):
        """(left, right, bottom, top) [m] for imshow(origin='lower')."""
        h = self.pixel_size * len(self.x) / 2
        return (-h, h, -h, h)

##################################################################################################################################################################################################################
"""Probe (PSF) at the image pixel size"""

_generators = {}

def _generator(voltage, alpha, p, n, crop):
    """PSFGenerator set-up (basis maps) is costly for large grids, so the last one is kept and reused."""
    key = (voltage, alpha, p, n, crop)
    if key not in _generators:
        _generators.clear()
        _generators[key] = PSFGenerator(voltage, alpha, p, n, crop, fft_workers=-1)
    return _generators[key]

def max_ray_deviation(vector, alpha, n_points=61):
    """Largest geometric ray displacement |grad phi| [m] over the aperture: how far the probe spreads."""
    t = np.linspace(-alpha, alpha, n_points)
    TX, TY = np.meshgrid(t, t)
    W = aberration_function(TX, TY, alpha, vector)
    gy, gx = np.gradient(W, t, t)
    return float(np.max(np.hypot(gx, gy)[np.hypot(TX, TY) <= alpha]))

class Probe:
    """PSFs for one microscope setting and image pixel size.
    PSF_from_Image needs pixels < lambda / (2 alpha) (~175 pm at 30 kV, 20 mrad), so the PSF is computed on a fine grid with an
    ODD number m of fine pixels per image pixel and summed per image pixel; the odd m keeps the probe centred on a pixel.
    deviation = largest ray deviation [m] the window must hold. Using the same upper bound for several vectors keeps the
    grid identical, so the costly generator set-up is reused.
    max_c = largest half window in image pixels (the binned PSF is at most (2 max_c + 1) px wide), e.g. so it fits the image.
    The PSF_from_Image training PSFs are cut to their 2 * crop * pixel_size window the same way.

    At the CNN pixel size (2.7 nm) the probe is instead made on EXACTLY the training-data grid (dataset_grid: 150 pm, n = 3072,
    crop = 1152, binned by 18 to 128 x 128). The binned PSF is then the training PSF itself, including where its centre falls:
    on the first fine pixel of bin 64, i.e. 0.47 px (1.3 nm) below/left of the centre of pixel 64. deviation and max_c are not used."""

    def __init__(self, microscope, pixel_size, deviation, max_c=None):
        self.voltage, self.alpha = microscope.voltage, microscope.alpha
        self.dataset = math.isclose(pixel_size, cnn_pixel_size, rel_tol=1e-9)
        if self.dataset:
            self.p, self.n, self.crop, self.out_size = (dataset_grid[k] for k in ("pixel_size", "n", "crop", "out_size"))
            return
        wavelength = electron_wavelength(self.voltage)
        m = max(1, math.ceil(pixel_size / (0.8 * wavelength / (2 * self.alpha))))
        self.m = m if m % 2 else m + 1
        self.p = pixel_size / self.m
        half = 1.3 * deviation + 3 * wavelength / self.alpha + 2 * pixel_size      # window: spread + a few diffraction widths
        self.c = max(1, math.ceil(half / pixel_size))                              # binned PSF is (2c+1) x (2c+1)
        if max_c is not None:
            self.c = min(self.c, max_c)
        self.crop = self.m * self.c + (self.m - 1) // 2 + self.m                   # fine half window, with a margin
        n = scipy.fft.next_fast_len(int(2.4 * self.crop))
        self.n = n + (n % 2)

    def fine(self, vector):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _generator(self.voltage, self.alpha, self.p, self.n, self.crop)(vector)

    def binned(self, vector):
        """Probe intensity summed over image pixels, (2c+1) x (2c+1), centred, and the fraction of the probe inside it.
        At the CNN pixel size: the 128 x 128 training PSF (bin_image, same as the dataset), centre in pixel 64."""
        fine = self.fine(vector)
        if self.dataset:
            psf = bin_image(fine, self.out_size)
            return psf, float(psf.sum())
        k = 2 * self.c + 1
        start = self.crop - self.m * self.c - (self.m - 1) // 2
        sub = fine[start:start + k * self.m, start:start + k * self.m]
        psf = sub.reshape(k, self.m, k, self.m).sum(axis=(1, 3))
        return psf, float(psf.sum())

def embed(small, N):
    """Puts a square PSF in an N x N array so that its index s // 2 (its centre pixel) lands on index N // 2."""
    s = small.shape[0]
    if s > N:
        raise ValueError(f"The PSF ({s} px) is larger than the image ({N} px): increase the field of view or image size")
    out = np.zeros((N, N))
    k, c = N // 2, s // 2
    out[k - c:k - c + s, k - c:k - c + s] = small
    return out

def crop_psf(psf, size=None):
    """Central size x size part (default psf_size = 128, the CNN PSF size) of a PSF with its centre at index N // 2.
    The centre stays at index size // 2. Works for the image-sized PSF here and for one extracted with Extract_PSF.py."""
    size = psf_size if size is None else size
    N, k = psf.shape[0], psf.shape[0] // 2
    if size > N:
        raise ValueError(f"Cannot crop a {size} px PSF out of a {N} px one")
    return psf[k - size // 2:k - size // 2 + size, k - size // 2:k - size // 2 + size]

##################################################################################################################################################################################################################
"""The sample seen from above and the image"""

def se_signal(droplet, detector, x, y):
    """SE signal per point seen from straight above: secant-law yield x detector collection x material."""
    z, inside = droplet.top_height(x, y)
    nx, ny, nz = droplet.surface_normal(x, y, z, inside)
    cos_tilt = np.clip(nz, math.cos(math.radians(detector.max_tilt)), 1.0)
    signal = 1.0 / cos_tilt
    if detector.kind == "etd":
        az, el = math.radians(detector.azimuth), math.radians(detector.elevation)
        d = (math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))
        facing = nx * d[0] + ny * d[1] + nz * d[2]
        signal = signal * (1 + detector.strength * facing) / (1 + detector.strength * d[2])   # flat substrate = 1
    signal = np.where(inside, signal * detector.yield_ratio, signal)
    return signal, z

def _block_mean(a, ss):
    n = a.shape[0] // ss
    return a.reshape(n, ss, n, ss).mean(axis=(1, 3))

def make_sample(droplet, detector, N, pixel_size, supersample=4):
    """SE signal and height per pixel, averaged over a supersample x supersample grid inside each pixel (smooth edges).
    Pixel centres are at (i - N // 2) * pixel_size, so the drop centre is the centre of pixel N // 2."""
    x = (np.arange(N) - N // 2) * pixel_size
    offsets = (np.arange(supersample) + 0.5) / supersample - 0.5
    xf = (x[:, None] + offsets[None, :] * pixel_size).ravel()
    XF, YF = np.meshgrid(xf, xf)
    signal, z = se_signal(droplet, detector, XF, YF)
    return _block_mean(signal, supersample), _block_mean(z, supersample), x

def convolve(sample, psf):
    """image = sample (*) psf, with FFTs (periodic edges). psf is image-sized with its centre at index N // 2."""
    return np.fft.ifft2(np.fft.fft2(sample) * np.fft.fft2(np.fft.ifftshift(psf))).real

def image_of_sample(sample, aberrations, pixel_size=pixel_size, microscope=None, probe_deviation=None):
    """Any square sample array + full aberration vector [C1, A1r, ..., A3i] [m] -> (image, psf): the SEM image = sample (*) PSF
    and the image-sized PSF used (centre at index N // 2). pixel_size = size of one sample pixel [m] (default 2.7 nm, the CNN grid)."""
    microscope = microscope or Microscope()
    aberrations = np.asarray(aberrations, dtype=float)
    N = sample.shape[0]
    # The window never grows past the image: the worst-case deviation of all aberration bounds can be wider than the field of
    # view (e.g. n_coefficients = 9 with small pixels), while a real probe is much smaller. The energy check catches a real overflow.
    probe = Probe(microscope, pixel_size, probe_deviation or max_ray_deviation(aberrations, microscope.alpha), max_c=(N - 1) // 2)
    small, energy = probe.binned(aberrations)
    if energy < 0.98:
        warnings.warn(f"Only {energy:.1%} of the probe fits the PSF window ({len(small)} px): the PSF is clipped, "
                      f"use a smaller probe or more pixels")
    psf = embed(small, N)
    return convolve(sample, psf), psf

def simulate(base_diameter=base_diameter, contact_angle=contact_angle, aberrations=None, image_size=image_size, fov=None,
             microscope=None, detector=None, supersample=4, probe_deviation=None):
    """Droplet + aberration vector -> SEMResult with the sample, the PSF and the image = sample (*) PSF.

    base_diameter   footprint diameter [m]          contact_angle   Young's angle [deg]
    aberrations     [C1, A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i] [m]
    image_size      pixels per side (default 1024)
    fov             field of view [m]. Default: image_size * pixel_size, so a pixel is the same distance as in the CNN PSFs
                    (2.7 nm). Passing fov changes the pixel size and breaks that match.
    probe_deviation optional fixed upper bound on the ray deviation [m] that sizes the PSF window (see Probe)"""
    t0 = time.perf_counter()
    droplet = Droplet(base_diameter, contact_angle)
    microscope = microscope or Microscope()
    detector = detector or Detector()
    aberrations = np.zeros(10) if aberrations is None else np.asarray(aberrations, dtype=float)
    if aberrations.shape != (10,):
        raise ValueError(f"aberrations must be the 10-number vector {vector_labels}")
    N = int(image_size)
    pix = fov / N if fov else pixel_size
    if 2 * droplet.widest_radius > N * pix:
        warnings.warn(f"The droplet ({2 * droplet.widest_radius * 1e9:.0f} nm wide) does not fit the field of view "
                      f"({N * pix * 1e9:.0f} nm): use a smaller droplet or more pixels")

    sample, height, x = make_sample(droplet, detector, N, pix, supersample)
    image, psf = image_of_sample(sample, aberrations, pix, microscope, probe_deviation)
    return SEMResult(droplet=droplet, microscope=microscope, detector=detector, aberrations=aberrations, pixel_size=pix,
                     x=x, height=height, sample=sample, psf=psf, image=image, compute_time=time.perf_counter() - t0)

def get_sample_and_image(**kwargs):
    """Convenience: (sample, image). kwargs are passed to simulate()."""
    result = simulate(**kwargs)
    return result.sample, result.image

##################################################################################################################################################################################################################
"""Random probe and the overfocus / underfocus pair"""

n_coefficients = 9

def random_aberrations(n_coefficients=n_coefficients, seed=None):
    """One random set of the 9 shared coefficients [A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i] [m], drawn exactly like the
    training data: uniform within aberration_bounds, only the coefficients of coefficient_sets[n_coefficients] are non-zero.
    n_coefficients = 3 (A1 + C3), 7 (+ B2, A2) or 9 (+ A3). seed = None gives a new random probe every call."""
    shared, _ = make_aberration_sets(1, active=coefficient_sets[n_coefficients], seed=seed)
    return shared[0]

def focus_pair(shared=None, defocus=defocus, base_diameter=base_diameter, contact_angle=contact_angle, n_coefficients=n_coefficients,
               seed=None, **kwargs):
    """The sample and its SEM images in overfocus (C1 = +defocus) and underfocus (C1 = -defocus).
    shared = the 9 shared coefficients (None = a new random probe). kwargs go to simulate (image_size, fov, detector, ...).
    Returns a dict with the 'sample', the 'over' and 'under' SEMResults and the 'shared' coefficients."""
    if shared is None:
        if seed is None:
            seed = int(np.random.SeedSequence().entropy % 2**32)   # keep the seed, so the probe can be made again
        shared = random_aberrations(n_coefficients, seed)
    shared = np.asarray(shared, dtype=float)
    # One PSF window for every random draw: the worst case of the bounds. The ray deviation is linear in the coefficients, so
    # the sum of the per-coefficient maxima is an upper bound. Same window -> the generator is set up only once per session.
    microscope = kwargs.get("microscope") or Microscope()
    deviation = max_ray_deviation(np.r_[defocus, np.zeros(9)], microscope.alpha)
    for i, (label, (low, high)) in enumerate(zip(aberration_labels, aberration_bounds)):
        if label in coefficient_sets[n_coefficients] or shared[i] != 0:
            bound = max(abs(low), abs(high), abs(shared[i]))
            deviation += max_ray_deviation(np.r_[0.0, np.eye(9)[i] * bound], microscope.alpha)
    kwargs.setdefault("probe_deviation", deviation)
    over = simulate(base_diameter, contact_angle, aberrations=np.concatenate([[+defocus], shared]), **kwargs)
    under = simulate(base_diameter, contact_angle, aberrations=np.concatenate([[-defocus], shared]), **kwargs)
    return {"sample": over.sample, "over": over, "under": under, "shared": shared, "defocus": defocus,
            "seed": seed, "n_coefficients": n_coefficients}

##################################################################################################################################################################################################################
"""Saving (the aberration vector and PSFs are the ground truth to compare a retrieved PSF against)"""

def save_focus_pair(pair, folder=Path(__file__).resolve().parent / "Data", name=None):
    """Writes <name>.npz (sample, images, PSFs, vectors, settings) and <name>.json (the aberration vectors, readable).
    The PSFs are saved as their central psf_size x psf_size part (crop_psf), the CNN PSF size; the images at full size.
    Compressed, because a 1024 x 1024 frame is mostly smooth background. Returns the path of the .npz file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    over, under = pair["over"], pair["under"]
    name = name or f"focus_pair_{datetime.now():%Y%m%d_%H%M%S}" + (f"_seed{pair['seed']}" if pair.get("seed") is not None else "")
    np.savez_compressed(folder / f"{name}.npz",
             sample=pair["sample"], image_over=over.image, image_under=under.image,
             psf_over=crop_psf(over.psf), psf_under=crop_psf(under.psf),
             height=over.height, aberration_vectors=np.stack([over.aberrations, under.aberrations]),
             vector_labels=np.array(vector_labels), shared=pair["shared"], shared_labels=np.array(aberration_labels),
             defocus=pair["defocus"], pixel_size=over.pixel_size, x=over.x, base_diameter=over.droplet.base_diameter,
             contact_angle=over.droplet.contact_angle, voltage=over.microscope.voltage, alpha=over.microscope.alpha,
             detector=over.detector.kind, seed=-1 if pair.get("seed") is None else pair["seed"])
    info = {"vector_labels": vector_labels,
            "aberration_vector_over_m": over.aberrations.tolist(),
            "aberration_vector_under_m": under.aberrations.tolist(),
            "shared_m": dict(zip(aberration_labels, pair["shared"].tolist())),
            "defocus_m": pair["defocus"], "seed": pair.get("seed"), "n_coefficients": pair.get("n_coefficients"),
            "base_diameter_m": over.droplet.base_diameter, "contact_angle_deg": over.droplet.contact_angle,
            "pixel_size_m": over.pixel_size, "image_size_px": len(over.x), "psf_size_px": psf_size,
            "voltage_V": over.microscope.voltage, "alpha_rad": over.microscope.alpha, "detector": over.detector.kind}
    (folder / f"{name}.json").write_text(json.dumps(info, indent=2))
    return folder / f"{name}.npz"

##################################################################################################################################################################################################################
"""Plotting"""

def plot_focus_pair(pair, show=True):
    """Three panels: the sample (perfect probe), the overfocus image and the underfocus image, with the PSF as an inset."""
    over, under = pair["over"], pair["under"]
    scale, unit = (1e6, "µm") if over.pixel_size * len(over.x) >= 1e-6 else (1e9, "nm")   # axis unit follows the field of view
    ext = np.array(over.extent) * scale
    units = {"A1": (1e-9, "nm"), "C3": (1e-3, "mm")}                     # everything else in um
    coefficients = ", ".join(f"{name} = {value / units.get(name[:2], (1e-6, 'µm'))[0]:.3g} {units.get(name[:2], (1e-6, 'µm'))[1]}"
                             for name, value in zip(aberration_labels, pair["shared"]) if value != 0)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), layout="constrained")
    panels = [(pair["sample"], "Sample (perfect probe)"),
              (over.image, f"Overfocus, C1 = +{pair['defocus'] * 1e6:.1f} µm"),
              (under.image, f"Underfocus, C1 = −{pair['defocus'] * 1e6:.1f} µm")]
    vmax = max(np.percentile(img, 99.8) for img, _ in panels)          # one grey scale for all three, so they compare directly
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img, cmap="gray", origin="lower", extent=ext, vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel(f"x [{unit}]")
    axes[0].set_ylabel(f"y [{unit}]")
    for ax, result in zip(axes[1:], (over, under)):                     # inset: the PSF used
        nz = np.argwhere(result.psf > result.psf.max() * 1e-3)
        k = len(result.x) // 2
        h = min(k - 1, int(np.abs(nz - k).max()) + 2)                  # zoom on the PSF, never past the image edge
        crop = result.psf[k - h:k + h + 1, k - h:k + h + 1]
        inset = ax.inset_axes([0.68, 0.68, 0.3, 0.3])
        hn = h * result.pixel_size * 1e9
        inset.imshow(crop, cmap="inferno", origin="lower", extent=(-hn, hn, -hn, hn))
        inset.set_title("PSF", fontsize=7, color="w", pad=2)
        inset.set_xticks([]); inset.set_yticks([])
    fig.suptitle(f"Droplet {over.droplet.base_diameter * 1e9:.0f} nm, θ = {over.droplet.contact_angle:.0f}°   |   random probe: {coefficients}")
    if show:
        plt.show()
    return fig

##############################################################################################
""""Run this file"""

def main():
    """This function runs everything from this file"""
    pair = focus_pair()                                   # new random probe every run; pass seed=... to repeat one
    print("random shared coefficients [m]:", dict(zip(aberration_labels, pair["shared"].tolist())))
    print("saved:", save_focus_pair(pair))               # sample, images, PSFs and aberration vectors, for Extract_PSF.py
    plot_focus_pair(pair)

if __name__ == "__main__":
    main() # makes sure this only runs if you run *this* file, not if this file is imported somewhere else
