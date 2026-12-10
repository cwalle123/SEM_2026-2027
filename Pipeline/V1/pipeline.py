"""Pipeline V1, the computation:   SEM images -> PSF -> CNN (iteration 6) -> aberration vector
main.py serves the web page and calls run() here. Everything is the existing code of the repository:
  PSF_From_Real_Image/sem_image.py     sample of a droplet, PSF on the CNN training grid, image = sample (*) PSF, 128 x 128 crop
  PSF_From_Real_Image/Extract_PSF.py   PSF = I / S
  PSF_from_Image/generate_psf_dataset_NEW.py   labels, bounds, defocus channels of the training data
  ConvolutionalNeural_Net_Iter.6       the trained network (weights in Trained_Models/CNN_iteration_6_v1_9)
See README.md for the assumptions."""
# External imports
import hashlib
import io
import json
import re
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from PIL import Image
# Internal imports
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "PSF_From_Real_Image"))                 # sem_image.py adds PSF_from_Image itself
import sem_image
from Extract_PSF import extract_psf
from sample import Droplet, base_diameter, contact_angle
from generate_psf_dataset_NEW import aberration_bounds, aberration_labels, coefficient_sets, defocus_values

##################################################################################################################################################################################################################
"""Settings"""

model_folder = root / "ConvolutionalNeural_Net_Iter.6" / "Trained_Models" / "CNN_iteration_6_v1_9"   # <name>.pth and model_data.npz
samples_folder = Path(__file__).resolve().parent / "Samples"   # simulated samples and SEM images are saved here (save_simulation)
images_subfolder = "images"     # Samples/<sample>/images/: the same sample and SEM images as 16-bit PNG (see save_png)

# Example vector for simulated images, order [A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i] [m], inside the training bounds.
# No C1: the overfocus image gets C1 = +5 um and the underfocus image C1 = -5 um, like the CNN channels.
example_aberrations = np.array([2e-7, -1e-7,   2e-6, -1e-6,   3e-6, 1e-6,   2e-3,   5e-5, -3e-5])

##################################################################################################################################################################################################################
"""Loading"""

def load_image(data, name):
    """File bytes + file name -> 2-D float array. .npy, or any image Pillow reads (.png, .tif, .jpg, ...); colour is averaged to grey."""
    if name.lower().endswith(".npy"):
        image = np.load(io.BytesIO(data), allow_pickle=False)
    else:
        image = np.asarray(Image.open(io.BytesIO(data)))
    image = np.asarray(image, dtype=float)
    if image.ndim == 3:
        image = image[..., :3].mean(axis=2)
    if image.ndim != 2:
        raise ValueError(f"{name}: expected a 2-D image, got shape {image.shape}")
    return image

_cnn = {}

def load_cnn(folder=model_folder):
    """Trained CNN from its folder -> (model, images_std, ranges). Loaded once, then reused.
    The CNN scripts start training when imported, so the network is rebuilt here with the layout every iteration uses
    (conv, activation, conv, activation, max pool; twice; then dense), sized from the saved weights. The activation is the one
    the iteration's own script uses (LeakyReLU in iteration 6)."""
    folder = Path(folder)
    if folder in _cnn:
        return _cnn[folder]
    weights = torch.load(folder / f"{folder.name}.pth", map_location="cpu", weights_only=True)
    script = next(folder.parent.parent.glob("CNN_iteration_*.py")).read_text(encoding="utf-8")
    act = torch.nn.LeakyReLU if "LeakyReLU" in script else torch.nn.ReLU

    def conv(key):
        w = weights[f"{key}.weight"]
        return torch.nn.Conv2d(w.shape[1], w.shape[0], w.shape[2], padding="same")

    dense_1, dense_2 = weights["dense.2.weight"], weights["dense.4.weight"]
    c4 = weights["conv_pass_2.2.weight"].shape[0]
    pool = round((sem_image.psf_size**2 * c4 / dense_1.shape[1]) ** 0.25)   # Linear input = c4 * (128 / pool^2)^2
    model = torch.nn.Sequential(OrderedDict(
        conv_pass_1=torch.nn.Sequential(conv("conv_pass_1.0"), act(), conv("conv_pass_1.2"), act(), torch.nn.MaxPool2d(pool)),
        conv_pass_2=torch.nn.Sequential(conv("conv_pass_2.0"), act(), conv("conv_pass_2.2"), act(), torch.nn.MaxPool2d(pool)),
        dense=torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Dropout(0.2), torch.nn.Linear(dense_1.shape[1], dense_1.shape[0]),
                                  act(), torch.nn.Linear(dense_2.shape[1], dense_2.shape[0]))))
    model.load_state_dict(weights)
    model.eval()
    with np.load(folder / "model_data.npz") as d:
        _cnn[folder] = model, float(d["images_std"]), d["ranges"]
    return _cnn[folder]

##################################################################################################################################################################################################################
"""Pipeline"""

def training_psfs(shared):
    """9 shared coefficients -> the two 128 x 128 PSFs (C1 = +5 um, -5 um) exactly as in the training data."""
    probe = sem_image.Probe(sem_image.Microscope(), sem_image.pixel_size, 0.0)
    return np.stack([probe.binned(np.r_[c1, shared])[0] for c1 in (+sem_image.defocus, -sem_image.defocus)])

##################################################################################################################################################################################################################
"""Saving simulated samples and images (Samples/), to upload them again later"""

name_units = {"A1": (1e-9, "nm"), "B2": (1e-6, "um"), "A2": (1e-6, "um"), "C3": (1e-3, "mm"), "A3": (1e-6, "um")}

def vector_name(shared):
    """9 coefficients [m] -> 'A1r=200nm_A1i=-100nm_..._C3=2mm' (only the non-zero ones, 4 significant digits)."""
    parts = [f"{label}={value / name_units[label[:2]][0]:.4g}{name_units[label[:2]][1]}"
             for label, value in zip(aberration_labels, shared) if value != 0]
    return "_".join(parts) or "no_aberrations"

def save_png(path, array, full_scale):
    """2-D array -> 16-bit greyscale PNG: 0 -> 0 and full_scale -> 65535 (values outside are clipped).
    All PNGs of one sample use the same full_scale (the brightest sample pixel), so the sample and its SEM images keep one grey
    scale with no offset. They are for viewing: the 16-bit rounding breaks plain I / S, so analyse the .npy files. Row 0 of the array is the
    top row of the PNG, as load_image reads it back; the page draws row 0 at the bottom, so a viewer shows the PNG upside down
    compared with the page."""
    pixels = np.round(np.clip(np.asarray(array, dtype=float) / full_scale, 0, 1) * 65535).astype(np.uint16)
    Image.fromarray(pixels).save(path)

def save_simulation(folder_name, sample, image_over, image_under, shared, sample_info):
    """Writes into Samples/<folder_name>/ (one folder per sample):
         sample.npy + sample.json                                  the sample and where it came from
         <vector>__over_C1=+5um.npy, <vector>__under_C1=-5um.npy   the two SEM images of that aberration vector
         <vector>.json                                             the exact vector [m] (the file name is rounded)
         images/sample.png, images/<vector>__over_C1=+5um.png, images/<vector>__under_C1=-5um.png
                                                                   the same three as 16-bit PNG, to view or upload (save_png)
    .npy keeps full precision, which plain I / S needs (see README). Returns the paths written."""
    folder = samples_folder / folder_name
    images = folder / images_subfolder
    images.mkdir(parents=True, exist_ok=True)
    name, c1 = vector_name(shared), f"{sem_image.defocus * 1e6:g}um"
    stems = {"sample": sample, f"{name}__over_C1=+{c1}": image_over, f"{name}__under_C1=-{c1}": image_under}
    full_scale = float(sample.max()) if sample.max() > 0 else 1.0   # image = sample (*) PSF with PSF >= 0 and sum <= 1, so no image is brighter than this
    for stem, array in stems.items():
        np.save(folder / f"{stem}.npy", array)
        save_png(images / f"{stem}.png", array, full_scale)
    settings = {"pixel_size_m": sem_image.pixel_size, "size_px": sample.shape[0]}
    (folder / "sample.json").write_text(json.dumps({**sample_info, **settings, "png_full_scale": full_scale}, indent=2))
    (folder / f"{name}.json").write_text(json.dumps({
        "aberrations_m": dict(zip(aberration_labels, np.asarray(shared, dtype=float).tolist())),
        "defocus_over_m": +sem_image.defocus, "defocus_under_m": -sem_image.defocus,
        "voltage_V": sem_image.Microscope().voltage, "alpha_rad": sem_image.Microscope().alpha, **settings}, indent=2))
    return ([folder / f"{stem}.npy" for stem in stems] + [folder / "sample.json", folder / f"{name}.json"]
            + [images / f"{stem}.png" for stem in stems])

def sample_folder_name(sample, upload_name):
    """Folder for an uploaded sample. A sample already saved in Samples/ (e.g. uploaded back from there, as sample.npy or as
    images/sample.png) keeps its folder.
    Otherwise: its file name + the first 8 hex digits of a hash of its pixels, so the same sample always lands in the same
    folder and different samples with the same file name (e.g. 'sample.npy') do not mix."""
    for saved in sorted(samples_folder.glob("*/sample.npy")):
        if np.load(saved, mmap_mode="r").shape == sample.shape and np.array_equal(np.load(saved), sample):
            return saved.parent.name
    for saved in sorted(samples_folder.glob(f"*/{images_subfolder}/sample.png")):
        if np.array_equal(load_image(saved.read_bytes(), saved.name), sample):
            return saved.parent.parent.name
    stem = re.sub(r"[^A-Za-z0-9=+.-]+", "_", Path(upload_name or "sample").stem).strip("_") or "sample"
    return f"uploaded_{stem}_{hashlib.sha1(np.ascontiguousarray(sample).tobytes()).hexdigest()[:8]}"

##################################################################################################################################################################################################################
"""Run the whole pipeline"""

def run(sample=None, image_over=None, image_under=None, aberrations=None, diameter=base_diameter, angle=contact_angle,
        sample_name=None, save=True):
    """sample, image_over, image_under: 2-D arrays or None. aberrations: 9 coefficients [m] for simulated images (None = example).
    diameter [m] and angle [deg]: the droplet used when no sample is given. sample_name: file name of an uploaded sample.
      images given  -> PSF = I / S needs the sample too
      no images     -> the images are made from the sample (or droplet) with `aberrations`, and with save=True the sample and
                       both images are saved in Samples/ (see save_simulation)
    Returns a dict with every array and number the web page shows."""
    t0 = time.perf_counter()
    notes = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", message="Using padding='same'")   # PyTorch note on the even CNN kernels, harmless

        # 1. Sample: uploaded or the droplet of sample.py
        if (image_over is None) != (image_under is None):
            raise ValueError("Give both SEM images (overfocus and underfocus), or neither to simulate them.")
        if image_over is not None and sample is None:
            raise ValueError("PSF = I / S divides by the sample: upload the sample the SEM images show.")
        if sample is None:
            detector = sem_image.Detector()
            sample, _, _ = sem_image.make_sample(Droplet(diameter, angle), detector, sem_image.image_size, sem_image.pixel_size)
            notes.append(f"Sample: droplet {diameter * 1e9:.0f} nm, contact angle {angle:.0f}°, {sem_image.image_size} x {sem_image.image_size} px.")
            folder_name = f"droplet_d={diameter * 1e9:.4g}nm_angle={angle:.4g}deg"
            sample_info = {"source": "droplet (PSF_From_Real_Image/sample.py)", "base_diameter_m": diameter, "contact_angle_deg": angle,
                           "detector": detector.kind}
        else:
            folder_name = sample_folder_name(sample, sample_name)
            sample_info = {"source": f"uploaded file {sample_name}"}

        # 2. SEM images: uploaded, or made from the sample
        truth, saved_to = None, None
        if image_over is None:
            truth = example_aberrations if aberrations is None else np.asarray(aberrations, dtype=float)
            outside = (truth < aberration_bounds[:, 0]) | (truth > aberration_bounds[:, 1])
            if outside.any():
                notes.append(f"Outside the training bounds: {', '.join(l for l, o in zip(aberration_labels, outside) if o)}. The CNN never saw such PSFs.")
            image_over, _ = sem_image.image_of_sample(sample, np.r_[+sem_image.defocus, truth])
            image_under, _ = sem_image.image_of_sample(sample, np.r_[-sem_image.defocus, truth])
            notes.append("SEM images simulated from the sample with the aberration vector you set (no noise).")
            if save:
                saved = save_simulation(folder_name, sample, image_over, image_under, truth, sample_info)
                folder = saved[0].parent
                saved_to = {"folder": folder.relative_to(root).as_posix(), "files": [p.relative_to(folder).as_posix() for p in saved]}
        if not sample.shape == image_over.shape == image_under.shape or sample.shape[0] != sample.shape[1]:
            raise ValueError(f"Sample {sample.shape}, overfocus {image_over.shape} and underfocus {image_under.shape} must be the same square size.")
        if sample.shape[0] < sem_image.psf_size:
            raise ValueError(f"Images must be at least {sem_image.psf_size} px wide (the CNN PSF size).")

        # 3. PSF = I / S, central 128 x 128, scaled to sum 1 like the training PSFs (the image brightness drops out)
        psfs = np.stack([sem_image.crop_psf(extract_psf(sample, image)) for image in (image_over, image_under)])
        psfs /= psfs.sum(axis=(1, 2), keepdims=True)

        # 4. CNN: channels in the training order (defocus_values: +C1 first), divided by the training pixel std
        model, images_std, ranges = load_cnn()
        channels = psfs if defocus_values[0] > 0 else psfs[::-1]
        with torch.no_grad():
            labels = model(torch.from_numpy(channels[None] / images_std).float())[0].numpy()
        predicted = np.zeros(len(aberration_labels))
        active = coefficient_sets[len(labels)]                     # the coefficients this model predicts (3, 7 or 9)
        predicted[[aberration_labels.index(label) for label in active]] = labels * (ranges[:, 1] - ranges[:, 0])   # labels -> [m]

        # 5. Check: the PSFs the predicted vector gives, against the PSFs that went into the CNN
        reconstructed = training_psfs(predicted)
        rel_error = np.sqrt(((reconstructed - psfs)**2).sum(axis=(1, 2)) / (psfs**2).sum(axis=(1, 2)))
    notes += [str(w.message) for w in caught]
    return {"sample": sample, "image_over": image_over, "image_under": image_under, "psfs": psfs, "reconstructed": reconstructed,
            "rel_error": rel_error, "predicted": predicted, "truth": truth, "notes": notes, "saved_to": saved_to,
            "seconds": time.perf_counter() - t0}
