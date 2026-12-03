"""SEM images of the droplet (sample.py) made with a random aberrated probe from PSF_from_Image, in overfocus and underfocus.
Run: python sem_image.py   -> new random probe, saves the sample, both images and the aberration vectors to Data/, then plots.

Sections: settings, results, probe (PSF), image formation (simulate), random probe + focus pair, saving, plotting."""
# External imports
import json
import math
import os
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import numpy as np
import scipy.fft
import scipy.signal
import matplotlib.pyplot as plt
# Internal imports: the probe and the random aberrations come from the exact same code as the CNN training data (PSF_from_Image)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "PSF_from_Image"))
from generate_psf_dataset import (PSFGenerator, aberration_function, electron_wavelength, make_aberration_sets,
                                  coefficient_sets, defocus_values, aberration_bounds, aberration_labels, vector_labels)
from sample import Droplet, base_diameter, contact_angle

##################################################################################################################################################################################################################
"""How the SEM image of the droplet is formed

The SEM scans a focused probe over the sample and records the secondary electrons (SE) for every probe position x0:

    I(x0) = sum over the surface seen from above of  signal(x) * PSF_z(x)(x - x0)

  - PSF_z = probe intensity at the height z of the surface. Parts of the drop at different heights are at different focus,
    so each height sees the probe with defocus C1_eff = C1 + (z - focus_height). The surface is cut into thin horizontal
    LAYERS; each layer is imaged with the probe of its own height and the layers are added up.
  - signal = SE yield x detector collection:
      * secant law: the SE1 yield grows as 1/cos(tilt) of the local surface, so the steep rim of the drop is bright
        (capped at max_tilt because the yield saturates at grazing incidence)
      * in-lens detector: collects SEs from all directions (symmetric contrast)
      * Everhart-Thornley (ETD) side detector: surfaces facing the detector are brighter, the far side is darker
      * yield_ratio: SE yield of the liquid relative to the substrate (material contrast)
  - The probe intensity is the wave-optical PSF from PSF_from_Image/generate_psf_dataset.py (PSFGenerator), with the
    10-number aberration vector [C1, A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i] [m].
  - Pixels: the sample is averaged over each pixel and the PSF is summed (binned) over each pixel, exactly like the
    training data. The layer images are then I_k = sample_k (correlated with) PSF_k, so the returned pairs are exactly
    consistent: image = sum_k correlate(sample_k, psf_k).
  - Optional Poisson shot noise for a given number of SE counts per pixel on the flat substrate.

Not modelled: SE2 from backscattered electrons (a broad, nearly flat background at 30 kV for nm features), charging,
contamination, beam damage, and SEs blocked by the drop on their way to the detector."""

##################################################################################################################################################################################################################
"""Settings"""

defocus = defocus_values[0]         # |C1| of the two images [m]: 5 um, the same as the CNN channels (+5 um and -5 um)
# Sign convention: C1 > 0 is called OVERFOCUS and C1 < 0 UNDERFOCUS here (the usual convention, e.g. Krivanek).
# If PSF_from_Image uses the opposite convention, only the two labels swap; the images themselves do not change.

@dataclass
class Microscope:
    voltage: float = 30e3           # accelerating voltage [V]
    alpha: float = 20e-3            # half opening angle [rad]
    focus_height: float = 0.0       # height above the substrate where the probe has defocus C1 [m]
    defocus_sign: float = +1.0      # C1_eff = C1 + defocus_sign * (z - focus_height); see README for the convention

@dataclass
class Detector:
    kind: str = "in-lens"           # "in-lens" or "etd"
    azimuth: float = 0.0            # direction of the ETD in the image plane [deg], 0 = +x
    elevation: float = 30.0         # elevation of the ETD above the sample plane [deg]
    strength: float = 0.6           # how strongly the ETD favours surfaces facing it (0 = no shading)
    max_tilt: float = 80.0          # secant law cap [deg]
    yield_ratio: float = 1.0        # SE yield liquid / substrate

##################################################################################################################################################################################################################
"""Results"""

@dataclass
class Layer:
    """One horizontal slice of the surface seen from above, z_low <= z < z_high."""
    z_low: float
    z_high: float
    z_center: float
    defocus: float                  # C1_eff of the probe at this height [m]
    sample: np.ndarray              # SE signal of the part of the surface in this slice (image pixels)
    psf: np.ndarray                 # probe intensity at this height, summed per image pixel, odd size, centred, sums to ~1
    image: np.ndarray               # what the SEM records from this slice: correlate(sample, psf)

@dataclass
class SliceResult:
    z: float
    radius: float                   # radius of the droplet's horizontal cross-section at z [m]
    cross_section: np.ndarray       # bool mask of that cross-section (the 2D slice of the 3D drop)
    sample: np.ndarray              # SE signal of the surface seen from above within this slice
    image: np.ndarray               # SEM image of that part of the sample
    psf: np.ndarray                 # probe at this height (binned to image pixels)
    defocus: float                  # C1_eff [m]
    z_range: tuple                  # (z_low, z_high) of the layer that contains z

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
    image: np.ndarray               # SEM image with the aberrated probe (and noise if dose was given)
    image_noiseless: np.ndarray
    layers: list = field(repr=False)
    layer_step: float = 0.0         # height of one layer [m]
    probe: object = field(default=None, repr=False)
    compute_time: float = 0.0

    @property
    def extent(self):
        """(left, right, bottom, top) [m] for imshow(origin='lower')."""
        h = self.pixel_size * len(self.x) / 2
        return (-h, h, -h, h)

    def layer_at(self, z):
        for layer in self.layers:
            if layer.z_low <= z < layer.z_high:
                return layer
        return min(self.layers, key=lambda L: abs(L.z_center - z))

    def slice(self, z):
        """Sample and image for the horizontal slice at height z [m]."""
        layer = self.layer_at(z)
        X, Y = np.meshgrid(self.x, self.x)
        r = float(self.droplet.slice_radius(z))
        return SliceResult(z=z, radius=r, cross_section=X**2 + Y**2 <= r**2, sample=layer.sample, image=layer.image,
                           psf=layer.psf, defocus=layer.defocus, z_range=(layer.z_low, layer.z_high))

    def psf_fine(self, z):
        """Probe intensity at height z at the full PSF resolution (for viewing): (image, pixel size [m])."""
        return self.probe.fine(self.probe.vector(self.layer_at(z).defocus)), self.probe.p

##################################################################################################################################################################################################################
"""Probe (PSF) at the image pixel size"""

_thread_local = threading.local()
_shared = {"key": None, "generator": None, "lock": threading.Lock()}
SMALL_GRID = 1200       # up to this FFT size every thread gets its own generator; above it one generator is shared (memory)

def _generator(voltage, alpha, p, n, crop):
    """One PSFGenerator per thread and setting (PSFGenerator reuses an internal buffer, so it is not thread-safe)."""
    cache = getattr(_thread_local, "cache", None)
    if cache is None:
        cache = _thread_local.cache = {}
    key = (voltage, alpha, p, n, crop)
    if key not in cache:
        cache.clear()
        cache[key] = PSFGenerator(voltage, alpha, p, n, crop, fft_workers=1)
    return cache[key]

def _psf(voltage, alpha, p, n, crop, vector):
    """Fine PSF. Small grids: per-thread generators run in parallel. Large grids (strong defocus): one generator holds a basis
    of up to ~0.3 GB, so it is shared, guarded by a lock, and its FFT uses all cores instead."""
    if n <= SMALL_GRID:
        return _generator(voltage, alpha, p, n, crop)(vector)
    key = (voltage, alpha, p, n, crop)
    with _shared["lock"]:
        if _shared["key"] != key:
            _shared["generator"], _shared["key"] = None, None
            _shared["generator"], _shared["key"] = PSFGenerator(voltage, alpha, p, n, crop, fft_workers=-1), key
        return _shared["generator"](vector)

_pool = ThreadPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2) - 1)))

def max_ray_deviation(vector, alpha, n_points=61):
    """Largest geometric ray displacement |grad phi| [m] over the aperture: how far the probe spreads."""
    t = np.linspace(-alpha, alpha, n_points)
    TX, TY = np.meshgrid(t, t)
    W = aberration_function(TX, TY, alpha, vector)
    gy, gx = np.gradient(W, t, t)
    return float(np.max(np.hypot(gx, gy)[np.hypot(TX, TY) <= alpha]))

class Probe:
    """PSFs for one microscope setting, aberration vector and image pixel size, for any defocus in [c1_min, c1_max].
    PSF_from_Image needs pixels < lambda / (2 alpha) (~175 pm at 30 kV, 20 mrad), so the PSF is computed on a fine grid with an
    ODD number m of fine pixels per image pixel and summed per image pixel; the odd m keeps the probe centred on a pixel."""

    def __init__(self, microscope, aberrations, pixel_size, c1_min, c1_max, deviation=None):
        """deviation = largest ray deviation [m] to size the PSF window for (default: from these aberrations). Passing a fixed
        upper bound keeps the grid identical between calls, so the costly generator set-up is reused."""
        self.voltage, self.alpha = microscope.voltage, microscope.alpha
        self.aberrations = np.asarray(aberrations, dtype=float)
        wavelength = electron_wavelength(self.voltage)
        p_max = 0.8 * wavelength / (2 * self.alpha)
        m = max(1, math.ceil(pixel_size / p_max))
        self.m = m if m % 2 else m + 1
        self.p = pixel_size / self.m

        # Window: the largest ray deviation over the defocus range, plus a few diffraction widths and pixels
        dev = deviation or max(max_ray_deviation(self.vector(c1), self.alpha) for c1 in (c1_min, c1_max, 0.5 * (c1_min + c1_max)))
        half = 1.3 * dev + 3 * wavelength / self.alpha + 2 * pixel_size
        self.c = max(1, math.ceil(half / pixel_size))                          # binned PSF is (2c+1) x (2c+1)
        self.crop = self.m * self.c + (self.m - 1) // 2 + self.m               # fine half window, with a margin
        n = scipy.fft.next_fast_len(int(2.4 * self.crop))
        self.n = n + (n % 2)

    def vector(self, c1):
        v = self.aberrations.copy()
        v[0] = c1
        return v

    def fine(self, vector):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _psf(self.voltage, self.alpha, self.p, self.n, self.crop, vector)

    def binned(self, vector):
        """Probe intensity summed over image pixels, (2c+1) x (2c+1), centred, and the fraction of the probe inside it."""
        fine = self.fine(vector)
        size = (2 * self.c + 1) * self.m
        start = self.crop - self.m * self.c - (self.m - 1) // 2
        sub = fine[start:start + size, start:start + size]
        k = 2 * self.c + 1
        psf = sub.reshape(k, self.m, k, self.m).sum(axis=(1, 3))
        return psf, float(psf.sum())

##################################################################################################################################################################################################################
"""The simulation"""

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

def simulate(base_diameter=base_diameter, contact_angle=contact_angle, aberrations=None, focus_height=0.0, image_size=256, fov=None,
             microscope=None, detector=None, dose=None, seed=None, supersample=4, n_slices=20, probe_deviation=None):
    """Droplet + aberration vector -> SEMResult with the ideal sample, the SEM image and every horizontal slice.

    base_diameter   footprint diameter [m]          contact_angle   Young's angle [deg]
    aberrations     [C1, A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i] [m] (C1 = defocus at focus_height)
    focus_height    height above the substrate that C1 refers to [m]
    image_size      pixels per side                 fov             field of view [m] (default 1.5 x widest diameter)
    dose            SE counts per pixel on the flat substrate for Poisson noise (None = no noise)
    n_slices        at least this many horizontal slices over the drop height (more if the optics need thinner ones)
    probe_deviation optional fixed upper bound on the ray deviation [m] that sizes the PSF window (see Probe)"""
    t0 = time.perf_counter()
    droplet = Droplet(base_diameter, contact_angle)
    microscope = microscope or Microscope()
    microscope.focus_height = focus_height
    detector = detector or Detector()
    aberrations = np.zeros(10) if aberrations is None else np.asarray(aberrations, dtype=float)
    if aberrations.shape != (10,):
        raise ValueError(f"aberrations must be the 10-number vector {vector_labels}")
    fov = fov or 3 * droplet.widest_radius
    N = int(image_size)
    pix = fov / N
    x = (np.arange(N) - (N - 1) / 2) * pix

    # Sample seen from above on a supersampled grid, averaged per image pixel (anti-aliased edges)
    xf = (np.arange(N * supersample) - (N * supersample - 1) / 2) * (pix / supersample)
    XF, YF = np.meshgrid(xf, xf)
    signal_f, z_f = se_signal(droplet, detector, XF, YF)
    sample = _block_mean(signal_f, supersample)
    height = _block_mean(z_f, supersample)

    # Height layers: thin enough that the probe changes by less than ~half a pixel within a layer (alpha * dz < pix / 2),
    # and at least n_slices of them over the drop
    dz = min(0.5 * pix / microscope.alpha, droplet.height / n_slices)
    k_f = np.rint((z_f - focus_height) / dz).astype(int)
    ks = np.unique(k_f)
    c1 = aberrations[0]
    c1_of = lambda k: c1 + microscope.defocus_sign * k * dz
    probe = Probe(microscope, aberrations, pix, c1_of(ks.min()), c1_of(ks.max()), deviation=probe_deviation)

    # Split the pixel-averaged sample into layers in one pass: sum of the fine signal per (layer, image pixel)
    row = np.arange(N * supersample) // supersample
    pixel_f = (row[:, None] * N + row[None, :]).ravel()
    combined = (k_f.ravel() - ks.min()) * N * N + pixel_f
    per_layer = np.bincount(combined, weights=signal_f.ravel(), minlength=(ks.max() - ks.min() + 1) * N * N)
    per_layer = per_layer.reshape(-1, N, N) / supersample**2

    def image_layer(k):
        sample_k = per_layer[k - ks.min()]
        psf_k, energy = probe.binned(probe.vector(c1_of(k)))
        if energy < 0.98:
            warnings.warn(f"Only {energy:.1%} of the probe at layer {k} fits the PSF window")
        c = psf_k.shape[0] // 2
        padded = np.pad(sample_k, c, mode="edge")             # the substrate continues outside the field of view
        image_k = scipy.signal.fftconvolve(padded, psf_k[::-1, ::-1], mode="same")[c:-c, c:-c]   # correlation
        z_c = focus_height + k * dz
        return Layer(z_low=z_c - dz / 2, z_high=z_c + dz / 2, z_center=z_c, defocus=c1_of(k),
                     sample=sample_k, psf=psf_k, image=image_k)

    layers = list(_pool.map(image_layer, ks))                  # layers in parallel (FFTs release the GIL)
    image = np.sum([L.image for L in layers], axis=0)

    noiseless = image.copy()
    if dose:
        rng = np.random.default_rng(seed)
        image = rng.poisson(np.clip(image, 0, None) * dose) / dose

    return SEMResult(droplet=droplet, microscope=microscope, detector=detector, aberrations=aberrations, pixel_size=pix,
                     x=x, height=height, sample=sample, image=image, image_noiseless=noiseless, layers=layers,
                     layer_step=dz, probe=probe, compute_time=time.perf_counter() - t0)

def get_sample_and_image(z=None, **kwargs):
    """Convenience: (sample, image) of the whole droplet, or of the horizontal slice at height z [m].
    kwargs are passed to simulate()."""
    result = simulate(**kwargs)
    if z is None:
        return result.sample, result.image
    s = result.slice(z)
    return s.sample, s.image

##################################################################################################################################################################################################################
"""Random probe and the overfocus / underfocus pair"""

def random_aberrations(n_coefficients=3, seed=None):
    """One random set of the 9 shared coefficients [A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i] [m], drawn exactly like the
    training data: uniform within aberration_bounds, only the coefficients of coefficient_sets[n_coefficients] are non-zero.
    n_coefficients = 3 (A1 + C3), 7 (+ B2, A2) or 9 (+ A3). seed = None gives a new random probe every call."""
    shared, _ = make_aberration_sets(1, active=coefficient_sets[n_coefficients], seed=seed)
    return shared[0]

def focus_pair(shared=None, defocus=defocus, base_diameter=base_diameter, contact_angle=contact_angle, n_coefficients=3,
               seed=None, **kwargs):
    """The real sample and its SEM images in overfocus (C1 = +defocus) and underfocus (C1 = -defocus).
    shared = the 9 shared coefficients (None = a new random probe). kwargs go to simulate (image_size, detector, ...).
    C1 is the defocus at the substrate; higher parts of the drop get extra defocus (see the README).
    Returns a dict with the 'sample', the 'over' and 'under' SEMResults and the 'shared' coefficients."""
    if shared is None:
        if seed is None:
            seed = int(np.random.SeedSequence().entropy % 2**32)   # keep the seed, so the probe can be made again
        shared = random_aberrations(n_coefficients, seed)
    shared = np.asarray(shared, dtype=float)
    # Slices only as thin as the optics need (probe changes < half a pixel per slice): at 5 um defocus the PSF grid is large,
    # so forcing 20 slices would cost minutes without changing the image
    kwargs.setdefault("n_slices", 1)
    # One PSF window for every random draw: the worst case of the bounds. The ray deviation is linear in the coefficients, so
    # the sum of the per-coefficient maxima is an upper bound. Same window -> the generator is set up only once per session.
    microscope = kwargs.get("microscope") or Microscope()
    height = Droplet(base_diameter, contact_angle).height
    focus = kwargs.get("focus_height", 0.0)
    worst_c1 = defocus + max(height - focus, focus)
    deviation = max_ray_deviation(np.r_[worst_c1, np.zeros(9)], microscope.alpha)
    for label, (low, high) in zip(aberration_labels, aberration_bounds):
        if label in coefficient_sets[n_coefficients] or shared[aberration_labels.index(label)] != 0:
            bound = max(abs(low), abs(high), abs(shared[aberration_labels.index(label)]))
            deviation += max_ray_deviation(np.r_[0.0, np.eye(9)[aberration_labels.index(label)] * bound], microscope.alpha)
    kwargs.setdefault("probe_deviation", deviation)
    over = simulate(base_diameter, contact_angle, aberrations=np.concatenate([[+defocus], shared]), **kwargs)
    under = simulate(base_diameter, contact_angle, aberrations=np.concatenate([[-defocus], shared]), **kwargs)
    return {"sample": over.sample, "over": over, "under": under, "shared": shared, "defocus": defocus,
            "seed": seed, "n_coefficients": n_coefficients}

##################################################################################################################################################################################################################
"""Saving (the aberration vector is the ground truth to compare a retrieved PSF against)"""

def save_focus_pair(pair, folder=Path(__file__).resolve().parent / "Data", name=None):
    """Writes <name>.npz (images + everything needed to compare) and <name>.json (the aberration vector, readable).
    Returns the path of the .npz file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    over, under = pair["over"], pair["under"]
    name = name or f"focus_pair_{datetime.now():%Y%m%d_%H%M%S}" + (f"_seed{pair['seed']}" if pair.get("seed") is not None else "")
    vectors = np.stack([over.aberrations, under.aberrations])            # (2, 10): overfocus, underfocus
    np.savez(folder / f"{name}.npz",
             sample=pair["sample"], image_over=over.image, image_under=under.image, height=over.height,
             aberration_vectors=vectors, vector_labels=np.array(vector_labels), shared=pair["shared"],
             shared_labels=np.array(aberration_labels), defocus=pair["defocus"],
             psf_over=over.layer_at(0.0).psf, psf_under=under.layer_at(0.0).psf,
             pixel_size=over.pixel_size, x=over.x, base_diameter=over.droplet.base_diameter,
             contact_angle=over.droplet.contact_angle, focus_height=over.microscope.focus_height,
             voltage=over.microscope.voltage, alpha=over.microscope.alpha, detector=over.detector.kind,
             seed=-1 if pair.get("seed") is None else pair["seed"])
    info = {"vector_labels": vector_labels,
            "aberration_vector_over_m": over.aberrations.tolist(),
            "aberration_vector_under_m": under.aberrations.tolist(),
            "shared_m": dict(zip(aberration_labels, pair["shared"].tolist())),
            "defocus_m": pair["defocus"], "seed": pair.get("seed"), "n_coefficients": pair.get("n_coefficients"),
            "base_diameter_m": over.droplet.base_diameter, "contact_angle_deg": over.droplet.contact_angle,
            "focus_height_m": over.microscope.focus_height, "pixel_size_m": over.pixel_size,
            "voltage_V": over.microscope.voltage, "alpha_rad": over.microscope.alpha, "detector": over.detector.kind}
    (folder / f"{name}.json").write_text(json.dumps(info, indent=2))
    return folder / f"{name}.npz"

##################################################################################################################################################################################################################
"""Plotting"""

def plot_focus_pair(pair, show=True):
    """Three panels: the real sample (perfect probe), the overfocus image and the underfocus image, with the probe used."""
    over, under = pair["over"], pair["under"]
    ext = np.array(over.extent) * 1e9
    units = {"A1": (1e-9, "nm"), "C3": (1e-3, "mm")}                     # everything else in um
    coefficients = ", ".join(f"{name} = {value / units.get(name[:2], (1e-6, 'µm'))[0]:.3g} {units.get(name[:2], (1e-6, 'µm'))[1]}"
                             for name, value in zip(aberration_labels, pair["shared"]) if value != 0)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), layout="constrained")
    panels = [(pair["sample"], "Real sample (perfect probe)"),
              (over.image, f"Overfocus, C1 = +{pair['defocus'] * 1e6:.1f} µm"),
              (under.image, f"Underfocus, C1 = −{pair['defocus'] * 1e6:.1f} µm")]
    vmax = max(np.percentile(img, 99.8) for img, _ in panels)          # one grey scale for all three, so they compare directly
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img, cmap="gray", origin="lower", extent=ext, vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("x [nm]")
    axes[0].set_ylabel("y [nm]")
    for ax, result in zip(axes[1:], (over, under)):                     # inset: the probe at the substrate
        psf = result.layer_at(0.0).psf
        inset = ax.inset_axes([0.68, 0.68, 0.3, 0.3])
        h = psf.shape[0] // 2 * result.pixel_size * 1e9
        inset.imshow(psf, cmap="inferno", origin="lower", extent=(-h, h, -h, h))
        inset.set_title("probe", fontsize=7, color="w", pad=2)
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
    print("saved:", save_focus_pair(pair))               # images + aberration vectors, to compare a retrieved PSF with later
    plot_focus_pair(pair)

if __name__ == "__main__":
    main() # makes sure this only runs if you run *this* file, not if this file is imported somewhere else
