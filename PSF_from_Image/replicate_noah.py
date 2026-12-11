"""Noah's method (SEM Aberrations Report, Ghys, Lievens, Maasdam & Schoones, 2026), replicated: overfocus and underfocus PSFs from
SEM images, then the aberration vector from the CNN of iteration 6.
Run: python replicate_noah.py                       -> ONE random aberration vector -> images -> PSFs -> CNN: prints and plots the
                                                       true and predicted coefficients and their errors as in Pipeline/V1/main.py
     python replicate_noah.py --seed <n>            -> the same, for the vector of seed n (printed by every run)
     python replicate_noah.py --evaluate [N]        -> N random vectors (default 50): errors over all of them
     python replicate_noah.py --figures [set names] -> the image sets in figures/ (see "Images in figures/" below)

The CNN never gets PSFs straight from an aberration vector: the vector is applied to a sample, giving a focused, an overfocus and
an underfocus image (all with the same other aberrations, so none of them is perfect), the overfocus and underfocus PSFs are
computed from those images like the report does (Eq. 9), and those two PSFs are the CNN input (evaluate, run_set).

For now everything runs CLEAN: no noise, no blur and none of Noah's noise protection (clean = True below): w_c = 0, no Tukey
window, no contour, no source size, no centring. With clean = False the settings are the report's (w_c = 0.5, Tukey 0.3,
contour 0.2 + 15 px, d50geo = 10 nm, centring).

TODO
  * Tomorrow: run the image-based evaluation (python replicate_noah.py --evaluate 50, ~15 s per vector; one vector: no option) and look at how well the CNN
    does on PSFs computed from images. Noise-free, Noah's PSF is the defocused probe RELATIVE to the focused one (Eq. 7), not the
    probe the CNN was trained on, so expect larger errors than on the training PSFs, mostly in C3 and A3. If so: train the CNN on
    PSFs made this way (images -> Eq. 9), not on the plain probe.
  * The real overfocus / underfocus images may not be at C1 = +5 / -5 um. The CNN was only trained at +-5 um, so other defocus
    values give PSFs it never saw and will bias the prediction. Fix later (e.g. a CNN trained at the measured defocus, or the
    defocus as an input). For now defocus_m in the json is used for the generated PSFs only, with a warning.
  * Noise: real images are noisy, and Eq. 9 with w_c = 0 divides by their spectrum. Add noise to the simulation
    (simulate_series) and turn Noah's noise protection back on (clean = False, or tune w_c) before using real images.

What the report does, and where it is here:

  III A  PSF extraction (from a through-focus series of images)          extract_psf
         1. Tukey window (alpha = 0.3) on the raw images, so the edges do not match up badly        tukey_window
         2. Psi_extracted = F^-1[ I_df * conj(I_f) / (|I_f|^2 + w_c) ],  w_c = 0.5        (Eq. 9)   wiener_ratio
            with the DFT of Eq. 10 (normalised by 1 / MN)
         3. Contour at intensity 0.2 of the peak, dilated by 15 px, everything outside set to 0    contour_denoise
  III B  PSF generation (from an aberration vector)                      generated_psf
         OTFs from Noah's own calcPSFOTFwave (WavePSF0.py, loaded as is: pupil -> PSF -> OTF, Gaussian source of size d50geo,
         Eq. 11 + 12), then the same Wiener step on the OTFs:
            Psi_generated = F^-1[ Phi_df * conj(Phi_f) / (|Phi_f|^2 + w_c) ]                (Eq. 13)
         pixel L_pix = lambda / (2 theta zpf) (Eq. 16), downscaled to the pixel of the extracted PSF               rebin
  III C  Both PSFs are centred on their centroid before they are compared                            centre_on_centroid

The result goes to the CNN: the two PSFs (overfocus C1 = +5 um, underfocus C1 = -5 um, the CNN channel order) are resampled to
128 x 128 px of 2.7 nm, scaled to sum 1 like the training PSFs, divided by images_std and passed through
ConvolutionalNeural_Net_Iter.6. The PSFs of the predicted vector are then generated with Noah's method (Eq. 13) and compared
with the extracted ones, like the residual of the report.

Images in figures/  (any of .tif .tiff .png .jpg .bmp .npy, greyscale or colour, all images of one set the same size)

    <name>_focus.tif   +  <name>_over.tif  +  <name>_under.tif     a real through-focus series: the PSFs are extracted from them
    <name>_focus.tif   (alone), or any image without a suffix      only a focused image: the overfocus and underfocus images
                                                                   are simulated from it with Noah's OTFs (I = Phi * S, Eq. 6),
                                                                   for the vector simulate_vector. No noise yet.
    <name>.json        (optional)  {"pixel_size_m": 2.7e-9, "defocus_m": 5e-6, "voltage_V": 30000, "alpha_rad": 0.02,
                                    "vector_m": [A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i]}
                       pixel_size_m is the size of one image pixel (default: 2.7 nm, the CNN pixel). vector_m = the true
                       vector of a simulated set (default simulate_vector), or of a real set if it is known (to compare).

Results are written to figures/output/: <name>_noah.npz (the images, extracted and generated PSFs, prediction) and <name>_noah.png.

Two things in Noah's code differ from generate_psf_dataset_NEW.py (the CNN training data), and are handled here:
  * Noah's ZernikePhase has no 1/4 prefactor on the four-fold astigmatism A3. Vectors in this file follow the CNN convention
    (with the 1/4), so A3 is divided by 4 before it goes into Noah's code (to_noah_vector). The physical aberration is the same.
  * Noah's PSF includes the finite source size d50geo (Gaussian blur); the CNN training PSFs do not. d50geo = 10 nm is the
    report's starting value; set it to 0 to leave the blur out."""
# External imports
import json
import sys
import types
import warnings
from pathlib import Path
import numpy as np
import scipy.ndimage
import scipy.signal
import matplotlib.pyplot as plt
from PIL import Image
# Internal imports
here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(here))
from generate_psf_dataset_NEW import aberration_labels, aberration_bounds, defocus_values

##################################################################################################################################################################################################################
"""Settings (the values of the report unless said otherwise)"""

figures_folder = here / "figures"
output_folder = figures_folder / "output"

clean = True                            # True: no noise protection and no blur (see the top of the file); False: the report's settings

# Microscope
voltage = 30e3                          # [V], the CNN training data
theta = 20e-3                           # half opening angle [rad], the CNN training data (Noah fits it from Eq. 15)
defocus = float(defocus_values.max())   # |C1| of the overfocus and underfocus images [m]: the CNN channels (+5 um, -5 um)

# Generation, III B
zpf = 1.10                              # zero padding factor (report: start value 1.10, bounds 1.09-1.11)
d50geo = 0.0 if clean else 10e-9       # source size, diameter holding 50% of the beam [m] (report: start value 10 nm)
n_generation = 3072                     # pupil / PSF grid of calcPSFOTFwave: 3072 px of lambda / (2 theta zpf) = 0.159 nm -> 488 nm field,
                                        # enough for the +-5 um defocus disk (+-100 nm) plus the other aberrations of the training range

# Extraction, III A
wiener_constant = 0.0 if clean else 0.5 # w_c in Eq. 9 and Eq. 13 (report, section IV A: 0.5). 0 = the plain ratio I_df / I_f
use_tukey = not clean                   # Tukey window on the images before Eq. 9
use_contour = not clean                 # contour denoising after Eq. 9
tukey_alpha = 0.3                       # fraction of the image that is tapered (report, Fig. 5)
contour_threshold = 0.2                 # contour level, as a fraction of the PSF peak
contour_dilation = 15                   # margin added around the contour [px]
grey_levels = 255                       # images are put on an 8-bit grey scale (0-255) before Eq. 9, like Noah's SEM images: w_c only
                                        # means the same if |I_f|^2 is on the same scale (see wiener_ratio)
remove_bottom_rows = 0                  # rows to cut off the bottom of every image, e.g. the data bar of a SEM TIFF
centre_psfs = not clean                 # III C: centre extracted and generated PSFs on their centroid before comparing / the CNN

# Evaluation
evaluation_vectors = 50                 # random aberration vectors in the evaluation (python replicate_noah.py --evaluate N)
evaluation_seed = 2026                  # not 0: the training set is drawn with seed 0
evaluation_sample = None                # the sample the images are made of: None = the repo's droplet (PSF_From_Real_Image/sem_image.py,
                                        # 1024 x 1024 px of 2.7 nm, as in the Pipeline), or the path of an image (pixels of 2.7 nm)

# Simulated sets (a focused image only)
simulate_vector = None                  # 9 coefficients [m] (CNN convention); None = validation_analysis_vector of the CNN script

# CNN
cnn_script = root / "ConvolutionalNeural_Net_Iter.6" / "CNN_iteration_6_Through_Focus.py"
cnn_script_marker = "###Creation of the CNN object instance"   # the CNN script trains / evaluates from this line on: only the part above is loaded
model_folder = root / "ConvolutionalNeural_Net_Iter.6" / "Trained_Models" / "CNN_iteration_6_v1_9"
cnn_pixel_size = 150e-12 * 18           # 2.7 nm: the pixel of the CNN training PSFs (150 pm binned by 18, generate_psf_dataset_NEW)
cnn_size = 128                          # CNN PSFs are 128 x 128 px
cnn_centre = cnn_size // 2 - (0.5 - 0.5 / 18)   # where the optical axis sits in the training PSFs [px] (63.53, not 64): the binning by 18
                                        # puts the centre on the first fine pixel of bin 64. Off by those 0.47 px, the CNN reads ~1 um of coma

show_plots = True
image_extensions = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".npy")

##################################################################################################################################################################################################################
"""Noah's code (WavePSF0.py), used as is"""

wavepsf0_file = here / "WavePSF0.py"
wavepsf0_marker = "# -------------------------- begin program"   # WavePSF0.py computes and plots an example PSF from this line on

def noah_code():
    """The function definitions of WavePSF0.py (ZernikePhase, fill_aperture, calcPSFOTFwave) as a module, without running the
    example program at the bottom of that file (it computes a PSF and opens a plot window)."""
    if "wavepsf0" not in sys.modules:
        source = wavepsf0_file.read_text(encoding="utf-8")
        if wavepsf0_marker not in source:
            raise RuntimeError(f"'{wavepsf0_marker}' is not in {wavepsf0_file.name}: update wavepsf0_marker in replicate_noah.py")
        module = types.ModuleType("wavepsf0")
        module.__file__ = str(wavepsf0_file)
        exec(compile(source[:source.index(wavepsf0_marker)], str(wavepsf0_file), "exec"), module.__dict__)
        sys.modules["wavepsf0"] = module
    return sys.modules["wavepsf0"]

def noah_wavelength(U=voltage):
    """Electron wavelength [m] exactly as in WavePSF0.py (relativistic, 1.226 nm / sqrt(U*), within 0.01% of Eq. 1)."""
    eps = 9.785e-7
    return 1.226e-9 / (U + eps * U**2)**0.5

def generation_pixel(theta=theta, zpf=zpf, U=voltage):
    """L_pix = lambda / (2 theta zpf) [m]: the pixel of the generated PSF (Eq. 16, = pix in calcPSFOTFwave)."""
    return noah_wavelength(U) / (2 * theta * zpf)

def safe_divide(numerator, denominator):
    """numerator / denominator, 0 where the denominator is 0 (with w_c = 0: the frequencies where the focused OTF or image
    spectrum is exactly 0, e.g. beyond the aperture cut-off 2 theta / lambda of the generated OTFs)."""
    return np.divide(numerator, denominator, out=np.zeros(np.broadcast(numerator, denominator).shape, complex), where=denominator > 0)

def to_noah_vector(c1, shared):
    """C1 [m] + 9 coefficients [A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i] [m] in the CNN convention -> the 10-number vector
    of WavePSF0.py, [C1, A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i]. Same order; only A3 is divided by 4, because Noah's
    ZernikePhase has A3 * (...) where generate_psf_dataset_NEW.py has 0.25 * A3 * (...)."""
    v = np.r_[float(c1), np.asarray(shared, dtype=float)]
    v[8:10] *= 0.25
    return v

def noah_otf(c1, shared, theta=theta, zpf=zpf, d50geo=d50geo, n=n_generation, U=voltage):
    """Noah's OTF (DC = 1, centre at index 0) for defocus c1 and the 9 shared coefficients, from calcPSFOTFwave."""
    _, otf = noah_code().calcPSFOTFwave(n, zpf, noah_wavelength(U), theta, d50geo, to_noah_vector(c1, shared))
    return otf

def noah_psf(c1, shared, **kwargs):
    """The plain probe PSF (no Wiener step) for defocus c1 [m], centred at index n // 2, summing to 1, at pixel L_pix."""
    psf = np.fft.fftshift(np.fft.ifft2(noah_otf(c1, shared, **kwargs)).real)
    return psf / psf.sum()

def generated_psf(c1, shared, wc=wiener_constant, otf_focus=None, **kwargs):
    """III B, Eq. 13: Psi_generated = F^-1[ Phi_df conj(Phi_f) / (|Phi_f|^2 + w_c) ] at pixel L_pix, centred at index n // 2.
    Phi_f = the focused OTF (C1 = 0, same other aberrations), Phi_df = the OTF at C1 = c1. otf_focus can be passed to reuse it."""
    phi_f = noah_otf(0.0, shared, **kwargs) if otf_focus is None else otf_focus
    phi_df = noah_otf(c1, shared, **kwargs)
    return np.fft.fftshift(np.fft.ifft2(safe_divide(phi_df * np.conj(phi_f), np.abs(phi_f)**2 + wc)).real)

##################################################################################################################################################################################################################
"""Pixels: resampling and centring"""

def _overlap_matrix(n_src, p_src, n_dst, p_dst, dst_centre=None):
    """(n_dst, n_src) fractions of every source pixel that fall in every destination pixel. The source grid has its centre
    pixel (index n_src // 2) centred on 0; the destination grid has 0 at pixel coordinate dst_centre (default n_dst // 2)."""
    src = (np.arange(n_src) - n_src // 2) * p_src
    dst = (np.arange(n_dst) - (n_dst // 2 if dst_centre is None else dst_centre)) * p_dst
    lo = np.maximum(dst[:, None] - p_dst / 2, src[None, :] - p_src / 2)
    hi = np.minimum(dst[:, None] + p_dst / 2, src[None, :] + p_src / 2)
    return np.clip(hi - lo, 0, None) / p_src

def rebin(psf, p_src, p_dst, shape, centre=None):
    """Resamples a PSF (centre at index N // 2 on each axis) from pixel p_src to pixel p_dst and a new shape (rows, cols), keeping
    the total intensity: every new pixel gets the part of every old pixel that it covers. Works for down- and upsampling.
    The PSF centre lands at pixel coordinate `centre` of the new grid (default: index shape // 2)."""
    rows = _overlap_matrix(psf.shape[0], p_src, shape[0], p_dst, centre)
    cols = _overlap_matrix(psf.shape[1], p_src, shape[1], p_dst, centre)
    return rows @ psf @ cols.T

def centroid(psf):
    total = psf.sum()
    r, c = np.indices(psf.shape)
    return (r * psf).sum() / total, (c * psf).sum() / total

def centre_on_centroid(psf):
    """III C: shifts the PSF (sub-pixel, in the Fourier domain) so its centroid is at index (rows // 2, cols // 2)."""
    r, c = centroid(np.clip(psf, 0, None))
    shift = (psf.shape[0] // 2 - r, psf.shape[1] // 2 - c)
    return np.fft.ifft2(scipy.ndimage.fourier_shift(np.fft.fft2(psf), shift)).real

##################################################################################################################################################################################################################
"""III A: PSF extraction from the images"""

def tukey_window(shape, alpha=tukey_alpha):
    """2-D Tukey window: flat in the middle, a half cosine over the outer alpha / 2 of each side (Fig. 5a)."""
    return np.outer(scipy.signal.windows.tukey(shape[0], alpha), scipy.signal.windows.tukey(shape[1], alpha))

def dft(image):
    """Eq. 10: the 2-D DFT with the 1 / MN in front (numpy's norm='forward')."""
    return np.fft.fft2(image, norm="forward")

def wiener_ratio(image_defocus, image_focus, wc=wiener_constant):
    """Eq. 9: Psi = F^-1[ I_df conj(I_f) / (|I_f|^2 + w_c) ], centred at index (rows // 2, cols // 2).
    With the 1 / MN of Eq. 10, I(0, 0) is the mean grey value, so how strongly w_c smooths depends on the grey scale of the images:
    they are put on Noah's 8-bit scale first (grey_levels)."""
    I_f, I_df = dft(image_focus), dft(image_defocus)
    return np.fft.fftshift(np.fft.ifft2(safe_divide(I_df * np.conj(I_f), np.abs(I_f)**2 + wc), norm="forward").real)

def contour_denoise(psf, threshold=contour_threshold, dilation=contour_dilation):
    """The contour at threshold x the peak around the PSF (the connected region that holds the peak, holes filled), dilated by
    `dilation` px with a round element; everything outside is set to 0. Returns (denoised PSF, mask)."""
    above = psf >= threshold * psf.max()
    labels, _ = scipy.ndimage.label(above)
    region = scipy.ndimage.binary_fill_holes(labels == labels[np.unravel_index(np.argmax(psf), psf.shape)])
    y, x = np.ogrid[-dilation:dilation + 1, -dilation:dilation + 1]
    mask = scipy.ndimage.binary_dilation(region, structure=x**2 + y**2 <= dilation**2)
    return np.where(mask, psf, 0.0), mask

def extract_psf(image_focus, image_defocus, wc=wiener_constant, window=use_tukey, denoise=use_contour):
    """III A: the PSF of the defocused image relative to the focused one, from the two images only (same size, same grey scale).
    Returns (PSF scaled to peak 1 with its centre at index N // 2, raw Eq. 9 result scaled to peak 1, contour mask)."""
    if image_focus.shape != image_defocus.shape:
        raise ValueError(f"The focused and defocused images must be the same size, got {image_focus.shape} and {image_defocus.shape}")
    w = tukey_window(image_focus.shape) if window else 1.0
    raw = wiener_ratio(image_defocus * w, image_focus * w, wc)
    raw = raw / raw.max()
    if not denoise:
        return raw, raw, np.ones(raw.shape, bool)
    psf, mask = contour_denoise(raw)
    return psf, raw, mask

##################################################################################################################################################################################################################
"""Simulated defocus images (only a focused image given): I = Phi * S (Eq. 6), no noise yet"""

def otf_on_image(c1, shared, shape, pixel_size, **kwargs):
    """Noah's probe for defocus c1, resampled to the image pixels and made image-sized -> its OTF on the image grid (DC = 1)."""
    psf = rebin(noah_psf(c1, shared, **kwargs), generation_pixel(kwargs.get("theta", theta), kwargs.get("zpf", zpf),
                                                                  kwargs.get("U", voltage)), pixel_size, shape)
    if psf.sum() < 0.98:
        warnings.warn(f"Only {psf.sum():.1%} of the C1 = {c1 * 1e6:+.1f} um probe fits the image: use a larger image")
    return np.fft.fft2(np.fft.ifftshift(psf / psf.sum()))

def simulate_series(sample, shared, pixel_size, defocus=defocus, **kwargs):
    """The given image is taken as the intrinsic signal S. Returns the focused (C1 = 0), overfocus (C1 = +defocus) and
    underfocus (C1 = -defocus) images I = F^-1[Phi S] (periodic edges, like the FFT method of the report)."""
    S = np.fft.fft2(sample)
    images = {}
    for key, c1 in (("focus", 0.0), ("over", +defocus), ("under", -defocus)):
        image = np.fft.ifft2(otf_on_image(c1, shared, sample.shape, pixel_size, **kwargs) * S).real
        # noise goes here later, e.g. image = rng.poisson(image * dose) / dose
        images[key] = image
    return images

##################################################################################################################################################################################################################
"""CNN of iteration 6"""

def cnn_definitions():
    """CNN_iteration_6_Through_Focus.py up to cnn_script_marker as a module (CNN, labels_to_meters, validation_analysis_vector, ...),
    like Pipeline/V1/main.py: the rest of that script trains or evaluates as soon as it runs."""
    if "cnn_iteration_6" not in sys.modules:
        source = cnn_script.read_text(encoding="utf-8")
        if cnn_script_marker not in source:
            raise RuntimeError(f"'{cnn_script_marker}' is not in {cnn_script.name}: update cnn_script_marker in replicate_noah.py")
        module = types.ModuleType("cnn_iteration_6")
        module.__file__ = str(cnn_script)
        exec(compile(source[:source.index(cnn_script_marker)], str(cnn_script), "exec"), module.__dict__)
        sys.modules["cnn_iteration_6"] = module
    return sys.modules["cnn_iteration_6"]

_model = None

def load_cnn():
    """-> (model, images_std, ranges), loaded once. The weights are not in git (OneDrive folder, see the main README)."""
    global _model
    if _model is None:
        import torch
        weights = model_folder / f"{model_folder.name}.pth"
        if not weights.exists():
            raise FileNotFoundError(f"No CNN weights at {weights}: get {model_folder.name}.pth and model_data.npz from the OneDrive folder")
        model = cnn_definitions().CNN()
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model.eval()
        with np.load(model_folder / "model_data.npz") as d:
            _model = model, float(d["images_std"]), d["ranges"]
    return _model

def to_cnn_psf(psf, pixel_size):
    """A PSF centred at index N // 2 with pixels of pixel_size -> 128 x 128 px of 2.7 nm with its centre where the training PSFs
    have theirs (cnn_centre), negative values set to 0, sum 1 (the training PSFs sum to ~1: they are probe intensities, binned)."""
    small = rebin(np.clip(psf, 0, None), pixel_size, cnn_pixel_size, (cnn_size, cnn_size), cnn_centre)
    return small / small.sum()

def predict(psf_over, psf_under):
    """Two CNN-sized PSFs -> the 9 coefficients [A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i] [m]. Channels in the training order
    (defocus_values: +5 um first), divided by the training images_std, like Pipeline/V1/main.py."""
    import torch
    model, images_std, ranges = load_cnn()
    channels = {+defocus: psf_over, -defocus: psf_under}
    x = np.stack([channels[min(channels, key=lambda c: abs(c - d))] for d in defocus_values])[None] / images_std
    with torch.no_grad():
        labels = model(torch.from_numpy(x).float())[0].numpy()
    return np.asarray(cnn_definitions().labels_to_meters(labels, ranges), dtype=float)

##################################################################################################################################################################################################################
"""Images in figures/"""

def load_image(path):
    """Image file -> (2-D float array on the 8-bit grey scale 0-255, full scale of the file). Integer images are scaled by their
    bit depth (a 16-bit image by 255 / 65535); colour is averaged to grey."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        image = np.load(path, allow_pickle=False)
    else:
        image = np.asarray(Image.open(path))
    full_scale = float(np.iinfo(image.dtype).max) if np.issubdtype(image.dtype, np.integer) else None
    image = np.asarray(image, dtype=float)
    if image.ndim == 3:
        image = image[..., :3].mean(axis=2)
    if image.ndim != 2:
        raise ValueError(f"{path.name}: not a 2-D image, shape {image.shape}")
    if remove_bottom_rows:
        image = image[:-remove_bottom_rows]
    return image, full_scale

def find_sets(folder=figures_folder):
    """{name: {"focus": path, "over": path, "under": path (the ones that exist), "json": path or None}}.
    <name>_focus / _over / _under belong together; any other image is the focused image of its own set."""
    sets = {}
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() not in image_extensions or not path.is_file():
            continue
        stem = path.stem
        for key in ("focus", "over", "under"):
            if stem.lower().endswith(f"_{key}"):
                name = stem[:-len(key) - 1]
                break
        else:
            name, key = stem, "focus"
        if key in sets.setdefault(name, {}):
            raise ValueError(f"Two {key} images for set '{name}' in {folder}: {sets[name][key].name} and {path.name}")
        sets[name][key] = path
    for name, files in sets.items():
        files["json"] = (Path(folder) / f"{name}.json") if (Path(folder) / f"{name}.json").exists() else None
    return sets

def read_settings(json_path):
    info = json.loads(Path(json_path).read_text()) if json_path else {}
    settings = {"pixel_size": float(info.get("pixel_size_m", cnn_pixel_size)), "defocus": float(info.get("defocus_m", defocus)),
                "U": float(info.get("voltage_V", voltage)), "theta": float(info.get("alpha_rad", theta)),
                "vector": None if info.get("vector_m") is None else np.asarray(info["vector_m"], dtype=float)}
    if "pixel_size_m" not in info:
        warnings.warn(f"No pixel_size_m given{' in ' + Path(json_path).name if json_path else ''}: assuming {cnn_pixel_size * 1e9:.1f} nm, the CNN pixel")
    return settings

##################################################################################################################################################################################################################
"""The whole method for one set"""

def run_set(name, files):
    """One set of figures/ -> dict with the images, the extracted PSFs (image pixels and CNN size), the CNN prediction and the
    PSFs generated with Noah's method (Eq. 13) for the prediction (and for the true vector, if known)."""
    s = read_settings(files.get("json"))
    gen = {"theta": s["theta"], "U": s["U"]}
    if not np.isclose(s["defocus"], defocus) or not np.isclose(s["theta"], 20e-3) or not np.isclose(s["U"], 30e3):
        warnings.warn("The CNN was trained at C1 = +-5 um, alpha = 20 mrad, 30 kV: other settings give PSFs it never saw")

    focus, full_scale = load_image(files["focus"])
    simulated = not ("over" in files and "under" in files)
    if simulated:
        if "over" in files or "under" in files:
            raise ValueError(f"Set '{name}' has only one of the _over / _under images: give both, or only the focused image")
        shared_true = s["vector"] if s["vector"] is not None else (
            np.asarray(simulate_vector, dtype=float) if simulate_vector is not None else np.asarray(cnn_definitions().validation_analysis_vector, dtype=float))
        sample = focus * (grey_levels / (full_scale or focus.max()))            # the given image = the intrinsic signal S, 8-bit scale
        images = simulate_series(sample, shared_true, s["pixel_size"], s["defocus"], **gen)
    else:
        shared_true = s["vector"]
        loaded = {"focus": (focus, full_scale)}
        for key in ("over", "under"):
            loaded[key] = load_image(files[key])
            if loaded[key][0].shape != focus.shape:
                raise ValueError(f"Set '{name}': the {key} image is {loaded[key][0].shape}, the focused image {focus.shape}")
        scale = grey_levels / (full_scale or max(loaded[k][0].max() for k in loaded))   # one grey scale for the whole series
        images = {k: v[0] * scale for k, v in loaded.items()}

    # III A: extracted PSFs (image pixels, peak 1), then CNN size
    result = {"name": name, "simulated": simulated, "settings": s, "images": images, "true": shared_true}
    for key in ("over", "under"):
        psf, raw, mask = extract_psf(images["focus"], images[key])
        if centre_psfs:
            psf = centre_on_centroid(psf)
        result[f"extracted_{key}"], result[f"raw_{key}"], result[f"mask_{key}"] = psf, raw, mask
        result[f"cnn_in_{key}"] = to_cnn_psf(psf, s["pixel_size"])

    # CNN
    try:
        result["predicted"] = predict(result["cnn_in_over"], result["cnn_in_under"])
    except (ImportError, FileNotFoundError) as error:
        warnings.warn(f"No CNN prediction: {error}")
        result["predicted"] = None

    # III B: PSFs generated with Noah's method for the true and the predicted vector, at CNN size (to compare with the extracted ones)
    for which in ("true", "predicted"):
        shared = result[which]
        if shared is None:
            continue
        otf_f = noah_otf(0.0, shared, **gen)
        window = int(np.ceil(cnn_size * cnn_pixel_size / s["pixel_size"])) + 2           # image pixels that hold the CNN field
        window = tuple(min(window, n) for n in images["focus"].shape)
        for key, c1 in (("over", +s["defocus"]), ("under", -s["defocus"])):
            # downscaled to the pixel of the extracted PSF (report, after Eq. 16), then to the CNN size like the extracted PSF
            psf = rebin(generated_psf(c1, shared, otf_focus=otf_f, **gen), generation_pixel(s["theta"], zpf, s["U"]), s["pixel_size"], window)
            psf = psf / psf.max()
            if centre_psfs:
                psf = centre_on_centroid(psf)
            result[f"generated_{which}_{key}"] = to_cnn_psf(psf, s["pixel_size"])
    return result

def save_result(r):
    output_folder.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in r.items() if isinstance(v, np.ndarray)}
    arrays.update({f"image_{k}": v for k, v in r["images"].items()})
    np.savez_compressed(output_folder / f"{r['name']}_noah.npz", labels=np.array(aberration_labels), simulated=r["simulated"],
                        pixel_size=r["settings"]["pixel_size"], cnn_pixel_size=cnn_pixel_size, wiener_constant=wiener_constant,
                        **arrays)
    return output_folder / f"{r['name']}_noah.npz"

##################################################################################################################################################################################################################
"""Evaluation: aberration vector -> images of a sample -> Noah's method -> PSFs -> CNN

The CNN never gets the PSFs straight from the vector. For every random vector:
    1. the sample is imaged three times, I = PSF (*) S (Eq. 6): focused (C1 = 0), overfocus (C1 = +5 um), underfocus (C1 = -5 um),
       all with the same other aberrations, so the focused image is not perfect either                       simulate_series
    2. the overfocus and underfocus PSFs are computed from the images exactly like the report (Eq. 9)          extract_psf
    3. those two PSFs go into the CNN -> the 9 coefficients                                                     predict
The CNN on the training PSFs of the same vector is computed alongside, only as a reference."""

evaluation_methods = {"images": "Noah's method: PSFs from the images", "reference": "Reference: training PSFs given directly"}

def default_sample():
    """(sample, pixel size [m]): the image in evaluation_sample, or the repo's droplet sample of the Pipeline."""
    if evaluation_sample is not None:
        image, full_scale = load_image(evaluation_sample)
        return image * (grey_levels / (full_scale or image.max())), cnn_pixel_size
    sys.path.insert(0, str(root / "PSF_From_Real_Image"))
    import sem_image
    sample = sem_image.make_sample(sem_image.Droplet(sem_image.base_diameter, sem_image.contact_angle), sem_image.Detector(),
                                   sem_image.image_size, sem_image.pixel_size)[0]
    return sample * (grey_levels / sample.max()), sem_image.pixel_size

def psfs_from_images(shared, sample, pixel_size, defocus=defocus):
    """One vector: the sample imaged at focus / overfocus / underfocus -> (images, extracted PSFs over and under at CNN size)."""
    images = simulate_series(sample, shared, pixel_size, defocus)
    psfs = []
    for key in ("over", "under"):
        psf = extract_psf(images["focus"], images[key])[0]
        psfs.append(to_cnn_psf(centre_on_centroid(psf) if centre_psfs else psf, pixel_size))
    return images, tuple(psfs)

def relative_error(predicted, truth):
    """Error per coefficient exactly as Pipeline/V1/main.py (and singleanalysis of the CNN scripts): (CNN - true) / true * 100 [%],
    on the coefficients in metres. Undefined (NaN) where the true coefficient is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(truth != 0, (predicted - truth) / np.where(truth != 0, truth, 1) * 100, np.nan)

def compare_one(seed=None, show=show_plots):
    """One random aberration vector (uniform in aberration_bounds, like the training data) -> focused / overfocus / underfocus
    images of the sample -> Noah's PSFs -> CNN. Prints and plots the true and predicted coefficients and the error per coefficient
    as in the Pipeline. seed = None draws a new vector every run (the seed is printed so a vector can be repeated: --seed <n>)."""
    from generate_psf_dataset_NEW import make_aberration_sets
    seed = int(np.random.SeedSequence().entropy % 2**32) if seed is None else int(seed)
    shared = make_aberration_sets(1, seed=seed)[0][0]
    sample, pixel_size = default_sample()
    images, (over, under) = psfs_from_images(shared, sample, pixel_size)
    predicted = predict(over, under)
    r = {"seed": seed, "true": shared, "predicted": predicted, "error_pct": relative_error(predicted, shared),
         "images": images, "over": over, "under": under, "pixel_size": pixel_size}
    print_comparison(r)
    output_folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_folder / f"vector_seed{seed}.npz", labels=np.array(aberration_labels), seed=seed, true=shared,
                        predicted=predicted, error_pct=r["error_pct"], psf_over=over, psf_under=under,
                        **{f"image_{k}": v for k, v in images.items()})
    plot_comparison(r, show)
    return r

def print_comparison(r):
    units = {"A1": (1e-9, "nm"), "B2": (1e-6, "um"), "A2": (1e-6, "um"), "C3": (1e-3, "mm"), "A3": (1e-6, "um")}   # as Pipeline/V1/main.py
    print(f"\nRandom aberration vector, seed {r['seed']} (repeat it with: python replicate_noah.py --seed {r['seed']})")
    print(f"  {'':>4}  {'true':>12}  {'CNN':>12}  {'error':>9}")
    for label, t, p, e in zip(aberration_labels, r["true"], r["predicted"], r["error_pct"]):
        scale, unit = units[label[:2]]
        print(f"  {label:>4}  {t / scale:9.3f} {unit}  {p / scale:9.3f} {unit}  {'n/a' if np.isnan(e) else f'{e:+8.1f}%':>9}")
    valid = r["error_pct"][~np.isnan(r["error_pct"])]
    if valid.size:
        print(f"  mean |error| {np.abs(valid).mean():.1f}%, largest {np.abs(valid).max():.1f}% "
              f"({aberration_labels[int(np.nanargmax(np.abs(r['error_pct'])))]})")

def evaluate(n_vectors=evaluation_vectors, seed=evaluation_seed, reference=True):
    """n_vectors random aberration vectors (uniform in aberration_bounds, like the training data) -> images -> Noah's PSFs -> CNN.
    Prints the errors per coefficient, saves figures/output/evaluation.npz and .png. Returns (true, {method: predicted})."""
    from generate_psf_dataset_NEW import make_aberration_sets
    true, _ = make_aberration_sets(n_vectors, seed=seed)
    sample, pixel_size = default_sample()
    methods = [m for m in evaluation_methods if reference or m != "reference"]
    predicted = {m: np.empty_like(true) for m in methods}
    for i, shared in enumerate(true):
        _, (over, under) = psfs_from_images(shared, sample, pixel_size)
        predicted["images"][i] = predict(over, under)
        if reference:
            predicted["reference"][i] = predict(*cnn_definitions().make_cnn_input(shared)[0].numpy().astype(float))
        print(f"\r  {i + 1}/{n_vectors} vectors", end="", flush=True)
    print()
    output_folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_folder / "evaluation.npz", true=true, labels=np.array(aberration_labels), seed=seed, clean=clean,
                        **{f"predicted_{m}": p for m, p in predicted.items()})
    print_evaluation(true, predicted)
    plot_evaluation(true, predicted)
    return true, predicted

def print_evaluation(true, predicted):
    width = aberration_bounds[:, 1] - aberration_bounds[:, 0]
    print(f"\nCNN on {len(true)} random vectors ({'clean' if clean else 'report settings'}): mean |predicted - true| as % of the training range"
          f" (high - low), and R^2")
    print(f"  {'':>4}  " + "  ".join(f"{m:>18}" for m in predicted))
    for j, label in enumerate(aberration_labels):
        cells = []
        for m in predicted:
            err = predicted[m][:, j] - true[:, j]
            r2 = 1 - (err**2).sum() / ((true[:, j] - true[:, j].mean())**2).sum() if len(true) >= 3 else np.nan   # R^2 needs a spread of true values
            cells.append(f"{np.abs(err).mean() / width[j]:6.1%}  R²={r2:5.2f}")
        print(f"  {label:>4}  " + "  ".join(f"{c:>18}" for c in cells))
    print(f"  {'all':>4}  " + "  ".join(f"{np.mean(np.abs(predicted[m] - true) / width):6.1%}{'':12}" for m in predicted))

##################################################################################################################################################################################################################
"""Plotting"""

def plot_comparison(r, show=show_plots):
    """Top: the focused / overfocus / underfocus images and the two PSFs computed from them (the CNN input).
    Bottom left: the coefficients on the CNN label scale c / (high - low), true and CNN, as the Pipeline's vector chart.
    Bottom right: (CNN - true) / true * 100 per coefficient, as the Pipeline's error chart: green < 5%, orange < 20%, red above,
    n/a where the true coefficient is 0 (left out of the mean and the largest error)."""
    fig = plt.figure(figsize=(16, 9.5), layout="constrained")
    grid = fig.add_gridspec(2, 5, height_ratios=[1, 1.25])
    top = max(np.percentile(v, 99.8) for v in r["images"].values())
    titles = {"focus": "Focused image (C1 = 0)", "over": f"Overfocus image (C1 = +{defocus * 1e6:g} µm)",
              "under": f"Underfocus image (C1 = −{defocus * 1e6:g} µm)"}
    for i, key in enumerate(("focus", "over", "under")):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(r["images"][key], cmap="gray", vmin=0, vmax=top)
        ax.set_title(titles[key], fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    h = cnn_size * cnn_pixel_size * 1e9 / 2
    for i, key in enumerate(("over", "under")):
        ax = fig.add_subplot(grid[0, 3 + i])
        ax.imshow(r[key], cmap="inferno", origin="lower", extent=(-h, h, -h, h))
        ax.set_title(f"PSF from the images, {key}focus\n(CNN input)", fontsize=10); ax.set_xlabel("x [nm]")

    y = np.arange(len(aberration_labels))
    width = aberration_bounds[:, 1] - aberration_bounds[:, 0]
    ax = fig.add_subplot(grid[1, :3])
    ax.barh(y - 0.2, r["true"] / width, height=0.4, color="#9c9c9c", label="True")
    ax.barh(y + 0.2, r["predicted"] / width, height=0.4, color="#257de0", label="CNN")
    ax.set_yticks(y, aberration_labels); ax.invert_yaxis(); ax.axvline(0, color="#4d4d4d", lw=0.8)
    ax.set_xlabel("c / (high − low)  (the CNN label scale)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.04), ncols=2, fontsize=9)
    ax.set_title("Aberration vector: true and predicted by the CNN", pad=24); ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)

    ax = fig.add_subplot(grid[1, 3:])
    error = r["error_pct"]
    colours = ["#9c9c9c" if np.isnan(e) else "#0aac23" if abs(e) < 5 else "#fbb315" if abs(e) < 20 else "#dc3c3d" for e in error]
    ax.barh(y, np.nan_to_num(error), height=0.6, color=colours)
    limit = max(5.0, np.nanmax(np.abs(error)) * 1.35) if np.any(~np.isnan(error)) else 5.0
    for yi, e in zip(y, error):                                 # value at the end of each bar
        if np.isnan(e):
            ax.text(0, yi, "  n/a (true = 0)", va="center", ha="left", fontsize=9)
        else:
            ax.text(e, yi, f"  {e:+.1f}%" if e >= 0 else f"{e:+.1f}%  ", va="center", ha="left" if e >= 0 else "right", fontsize=9)
    ax.set_xlim(-limit, limit); ax.set_yticks(y, aberration_labels); ax.invert_yaxis(); ax.axvline(0, color="#4d4d4d", lw=0.8)
    for x in (-20, -5, 5, 20):
        if abs(x) < limit:
            ax.axvline(x, color="#e6e6e6", lw=0.8, zorder=0)
    valid = error[~np.isnan(error)]
    summary = f"mean |error| {np.abs(valid).mean():.1f}%, largest {np.abs(valid).max():.1f}%" if valid.size else "no defined errors"
    ax.set_xlabel("(CNN − true) / true × 100  [%]      green < 5%, orange < 20%, red ≥ 20%")
    ax.set_title(f"Relative error per coefficient · {summary}", pad=24)
    for a in fig.axes[5:]:
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.suptitle(f"Noah's method on one random aberration vector (seed {r['seed']}) · sample imaged at focus, +{defocus * 1e6:g} µm and "
                 f"−{defocus * 1e6:g} µm · PSFs computed from the images → CNN · {'clean: no noise, no blur' if clean else 'report settings'}")
    fig.savefig(output_folder / f"vector_seed{r['seed']}.png", dpi=110)
    if show:
        plt.show()
    return fig

def plot_evaluation(true, predicted, show=show_plots):
    """Predicted against true per coefficient, one panel each, the three methods on top of each other (y = x is perfect)."""
    colours = {"images": "#257de0", "reference": "#f47230"}
    markers = {"images": "o", "reference": "s"}
    units = {"A1": (1e-9, "nm"), "C3": (1e-3, "mm")}
    fig, axes = plt.subplots(3, 3, figsize=(12, 11), layout="constrained")
    for j, (label, ax) in enumerate(zip(aberration_labels, axes.ravel())):
        scale, unit = units.get(label[:2], (1e-6, "µm"))
        low, high = aberration_bounds[j] / scale
        ax.plot([low, high], [low, high], color="#9c9c9c", lw=1, zorder=0)
        for m in predicted:
            ax.scatter(true[:, j] / scale, predicted[m][:, j] / scale, s=22, marker=markers[m], color=colours[m],
                       edgecolor="white", linewidth=0.6, alpha=0.9, label=evaluation_methods[m])
        ax.set_title(label); ax.set_xlabel(f"true [{unit}]"); ax.set_ylabel(f"predicted [{unit}]")
        ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle(f"CNN iteration 6 on {len(true)} random aberration vectors, PSFs from images (Noah's method) · "
                 f"{'clean: no noise, no blur, w_c = 0' if clean else 'report settings'} · line = perfect")
    fig.savefig(output_folder / "evaluation.png", dpi=120)
    if show:
        plt.show()
    return fig

def plot_result(r, show=show_plots):
    """Row 1: focused / overfocus / underfocus image. Row 2: extracted PSFs (CNN input) and the PSFs Noah's method generates for the
    predicted (and true) vector. Right: the vectors on the CNN label scale c / (high - low)."""
    gens = [w for w in ("true", "predicted") if f"generated_{w}_over" in r]
    fig = plt.figure(figsize=(4 * (2 + 2 * len(gens)) if gens else 12, 8.5), layout="constrained")
    cols = max(3, 2 + 2 * len(gens))
    grid = fig.add_gridspec(3, cols + 1)
    top = max(np.percentile(v, 99.8) for v in r["images"].values())
    for i, key in enumerate(("focus", "over", "under")):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(r["images"][key], cmap="gray", vmin=0, vmax=top)
        ax.set_title({"focus": "Focused", "over": f"Overfocus C1 = +{r['settings']['defocus'] * 1e6:g} µm",
                      "under": f"Underfocus C1 = −{r['settings']['defocus'] * 1e6:g} µm"}[key] + (" (simulated)" if r["simulated"] and key != "focus" else ""))
        ax.set_xticks([]); ax.set_yticks([])
    panels = [(r["cnn_in_over"], "Extracted, overfocus (CNN input)"), (r["cnn_in_under"], "Extracted, underfocus (CNN input)")]
    for w in gens:
        panels += [(r[f"generated_{w}_over"], f"Generated (Eq. 13), {w}, over"), (r[f"generated_{w}_under"], f"Generated (Eq. 13), {w}, under")]
    for i, (psf, title) in enumerate(panels):
        ax = fig.add_subplot(grid[1:, i] if len(panels) <= cols else grid[1 + i // cols, i % cols])
        h = cnn_size * cnn_pixel_size * 1e9 / 2
        ax.imshow(psf, cmap="inferno", origin="lower", extent=(-h, h, -h, h))
        ax.set_title(title, fontsize=9); ax.set_xlabel("x [nm]")
    ax = fig.add_subplot(grid[:, cols])
    width = aberration_bounds[:, 1] - aberration_bounds[:, 0]
    y = np.arange(len(aberration_labels))
    for k, (w, colour) in enumerate((("true", "tab:gray"), ("predicted", "tab:blue"))):
        if r[w] is not None:
            ax.barh(y + (k - 0.5) * 0.4, r[w] / width, height=0.4, color=colour, label=w)
    ax.set_yticks(y, aberration_labels); ax.invert_yaxis(); ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("c / (high − low)"); ax.legend(fontsize=8); ax.set_title("Aberration vector")
    fig.suptitle(f"Noah's method · {r['name']} · w_c = {wiener_constant}, Tukey α = {tukey_alpha}, contour {contour_threshold} + {contour_dilation} px"
                 f" · image pixel {r['settings']['pixel_size'] * 1e9:.3g} nm")
    output_folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_folder / f"{r['name']}_noah.png", dpi=120)
    if show:
        plt.show()
    return fig

def print_result(r):
    print(f"\n=== {r['name']} ({'simulated from the focused image' if r['simulated'] else 'through-focus series'}) ===")
    units = {"A1": (1e-9, "nm"), "C3": (1e-3, "mm")}
    for i, label in enumerate(aberration_labels):
        scale, unit = units.get(label[:2], (1e-6, "um"))
        true = "" if r["true"] is None else f"true {r['true'][i] / scale:9.4g} {unit:>2}"
        pred = "" if r["predicted"] is None else f"predicted {r['predicted'][i] / scale:9.4g} {unit:>2}"
        print(f"  {label:>4}  {true}   {pred}")
    for w in ("true", "predicted"):
        if f"generated_{w}_over" in r:
            err = [np.sqrt(((r[f"generated_{w}_{k}"] - r[f"cnn_in_{k}"])**2).sum() / (r[f"cnn_in_{k}"]**2).sum()) for k in ("over", "under")]
            print(f"  extracted vs generated ({w} vector): relative RMS difference over {err[0]:.1%}, under {err[1]:.1%}")

##############################################################################################
""""Run this file"""

def main():
    """This function runs everything from this file"""
    args = sys.argv[1:]
    if not args:
        compare_one()
        return
    if args[0] == "--seed":
        compare_one(int(args[1]))
        return
    if args[0] == "--evaluate":
        evaluate(int(args[1]) if len(args) > 1 else evaluation_vectors)
        return
    if args[0] != "--figures":
        raise SystemExit(f"Unknown option {args[0]}: use no option, --seed <n>, --evaluate [N] or --figures [set names]")
    sets = find_sets() if figures_folder.exists() else {}
    if args[1:]:
        sets = {k: v for k, v in sets.items() if k in args[1:]}
    if not sets:
        print(f"No images in {figures_folder} yet (see the top of this file).")
        return
    for name, files in sets.items():
        result = run_set(name, files)
        print_result(result)
        print("  saved:", save_result(result))
        plot_result(result)

if __name__ == "__main__":
    main() # makes sure this only runs if you run *this* file, not if this file is imported somewhere else
