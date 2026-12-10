"""Pipeline V1: run this file and a web page opens (index.html) that runs the whole pipeline and shows every step.
Run: python Pipeline/V1/main.py          (stop with Ctrl+C)

  1. Sample           a droplet (PSF_From_Real_Image/sample.py + sem_image.make_sample), or an uploaded image
  2. Aberrations      the example vector of the CNN script (validation_analysis_vector), a random one drawn like the training
                      data (sem_image.random_aberrations), or read from the names of uploaded SEM images (see parse_image_name)
  3. PSF + images     sem_image.image_of_sample: PSF for C1 = +5 um (overfocus) and -5 um (underfocus), image = sample (*) PSF.
                      Or the two SEM images are uploaded; they are then checked against the sample and their vector.
  4. PSF = I / S      Extract_PSF.extract_psf on each image and the sample, central 128 x 128 (sem_image.crop_psf)
  5. CNN              ConvolutionalNeural_Net_Iter.6 (CNN, labels_to_meters, make_cnn_input), weights in Trained_Models/CNN_iteration_6_v1_9
  6. Compare          predicted against true coefficients; true, extracted and predicted PSFs and their differences

Simulated runs are saved in Samples/<sample>/<aberration vector>/ (the sample and its overfocus and underfocus images).
Only existing code of the repository does the work; this file glues it together and serves the page on 127.0.0.1 (this computer only)."""
# External imports
import base64
import contextlib
import io
import json
import re
import sys
import threading
import time
import traceback
import types
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")                   # the repository modules import pyplot; no plot windows from the server
import torch
from PIL import Image
# Internal imports
here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root / "PSF_From_Real_Image"))                 # sem_image.py adds PSF_from_Image itself
import sem_image
from Extract_PSF import extract_psf
from sample import Droplet, base_diameter, contact_angle
from generate_psf_dataset_NEW import aberration_bounds, aberration_labels, defocus_values

##################################################################################################################################################################################################################
"""Settings"""

port = 8765                             # first port tried; the next free one is used if it is taken
samples_folder = here / "Samples"       # Samples/<sample>/<aberration vector>/: the sample and its overfocus / underfocus images
cnn_script = root / "ConvolutionalNeural_Net_Iter.6" / "CNN_iteration_6_Through_Focus.py"
cnn_script_marker = "###Creation of the CNN object instance"   # the script trains / evaluates from this line on; only the part above is loaded
model_folder = root / "ConvolutionalNeural_Net_Iter.6" / "Trained_Models" / "CNN_iteration_6_v1_9"   # <name>.pth and model_data.npz
channels = {"over": +sem_image.defocus, "under": -sem_image.defocus}   # C1 of the two images [m]
match_tolerance = 1e-3                  # uploaded image vs sample (*) PSF of its vector: relative difference allowed. A matching pair
                                        # is ~1e-6 off (4-digit names) and a 16-bit PNG ~1e-5; a wrong vector or sample is ~1e-2 or more
gain_tolerance = 1e-3                   # uploaded images brighter / darker than sample (*) PSF by more than this -> rescaled, with a warning

##################################################################################################################################################################################################################
"""The CNN of iteration 6"""

def cnn_definitions():
    """CNN_iteration_6_Through_Focus.py up to cnn_script_marker as a module (CNN, make_cnn_input, labels_to_meters,
    validation_analysis_vector, ...). The rest of that script trains or evaluates as soon as it runs, so it is left out."""
    if "cnn_iteration_6" not in sys.modules:
        source = cnn_script.read_text(encoding="utf-8")
        if cnn_script_marker not in source:
            raise RuntimeError(f"'{cnn_script_marker}' is not in {cnn_script.name}: update cnn_script_marker in main.py")
        module = types.ModuleType("cnn_iteration_6")
        module.__file__ = str(cnn_script)
        exec(compile(source[:source.index(cnn_script_marker)], str(cnn_script), "exec"), module.__dict__)
        sys.modules["cnn_iteration_6"] = module
    return sys.modules["cnn_iteration_6"]

_model = None

def load_cnn():
    """-> (model, images_std, ranges): the CNN class with the trained weights, loaded once."""
    global _model
    if _model is None:
        model = cnn_definitions().CNN()
        model.load_state_dict(torch.load(model_folder / f"{model_folder.name}.pth", map_location="cpu", weights_only=True))   # saved on a GPU
        model.eval()
        with np.load(model_folder / "model_data.npz") as d:
            _model = model, float(d["images_std"]), d["ranges"]
    return _model

##################################################################################################################################################################################################################
"""Sample and aberration vector"""

def droplet_sample(diameter, angle):
    """Droplet [m], [deg] -> sample (SE signal per pixel), image_size x image_size px of 2.7 nm."""
    return sem_image.make_sample(Droplet(diameter, angle), sem_image.Detector(), sem_image.image_size, sem_image.pixel_size)[0]

def load_image(data, name, what="image"):
    """Uploaded file -> 2-D float array (.npy, or any image Pillow reads; colour is averaged to grey)."""
    try:
        image = np.load(io.BytesIO(data), allow_pickle=False) if name.lower().endswith(".npy") else np.asarray(Image.open(io.BytesIO(data)))
    except Exception as error:
        raise ValueError(f"{name}: cannot read this file as an image ({error})")
    image = np.asarray(image, dtype=float)
    if image.ndim == 3:
        image = image[..., :3].mean(axis=2)
    if image.ndim != 2 or image.shape[0] != image.shape[1] or image.shape[0] < sem_image.psf_size:
        raise ValueError(f"{name}: the {what} must be a square greyscale image of at least {sem_image.psf_size} px, got {image.shape}")
    return image

def aberration_vector(mode, seed=None):
    """'example' -> validation_analysis_vector of the CNN script; 'random' -> sem_image.random_aberrations (like the training data).
    Returns (9 coefficients [m], seed or None)."""
    if mode == "example":
        return np.asarray(cnn_definitions().validation_analysis_vector, dtype=float), None
    seed = int(np.random.SeedSequence().entropy % 2**32) if seed is None else int(seed)
    return sem_image.random_aberrations(seed=seed), seed

##################################################################################################################################################################################################################
"""File names: the aberration vector and the channel of a SEM image

Convention (what save_run writes, and what an uploaded overfocus / underfocus image must be called):

    A1r=200nm_A1i=0nm_B2r=2um_B2i=0um_A2r=3um_A2i=1um_C3=3mm_A3r=200um_A3i=0um__over_C1=+5um.tif
    A1r=200nm_A1i=0nm_B2r=2um_B2i=0um_A2r=3um_A2i=1um_C3=3mm_A3r=200um_A3i=0um__under_C1=-5um.tif

  * all 9 coefficients, in this order, separated by '_', each as <label>=<number><unit>, unit nm, um (or µm) or mm
  * then '__over_C1=+5um' or '__under_C1=-5um', then the extension (.tif, .png or .npy)
  * a copy suffix added by Windows or a browser, like ' (1)', is ignored
A .tif written by save_run also holds the exact vector in its ImageDescription tag; the name is then checked against it."""

name_units = {"A1": (1e-9, "nm"), "B2": (1e-6, "um"), "A2": (1e-6, "um"), "C3": (1e-3, "mm"), "A3": (1e-6, "um")}
unit_scale = {"nm": 1e-9, "um": 1e-6, "µm": 1e-6, "mm": 1e-3}

def vector_name(shared):
    """9 coefficients [m] -> 'A1r=200nm_A1i=0nm_..._A3i=0um' (4 significant digits)."""
    return "_".join(f"{l}={v / name_units[l[:2]][0]:.4g}{name_units[l[:2]][1]}" for l, v in zip(aberration_labels, shared))

def channel_name(key):
    return f"{key}_C1={channels[key] * 1e6:+g}um"

def parse_image_name(name):
    """'<vector>__over_C1=+5um.tif' -> (9 coefficients [m], 'over' or 'under'). Raises ValueError saying what is wrong."""
    stem = re.sub(r"\s*\(\d+\)$", "", Path(name).stem)
    if "__" not in stem:
        raise ValueError(f"'{name}' does not follow the naming convention <vector>__over_C1=+5um / <vector>__under_C1=-5um")
    vector_part, channel_part = stem.rsplit("__", 1)
    match = re.fullmatch(r"(over|under)_C1=([+-]?[\d.]+)(nm|um|µm|mm)", channel_part)
    if not match:
        raise ValueError(f"'{name}': the part after '__' must be over_C1=+5um or under_C1=-5um, got '{channel_part}'")
    key, c1 = match[1], float(match[2]) * unit_scale[match[3]]
    if not np.isclose(c1, channels[key]):
        raise ValueError(f"'{name}': {key}focus must have C1 = {channels[key] * 1e6:+g} um (the CNN channels), the name says {c1 * 1e6:+g} um")
    vector, seen = np.zeros(len(aberration_labels)), set()
    for token in vector_part.split("_"):
        m = re.fullmatch(r"([A-Z]\d[ri]?)=([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(nm|um|µm|mm)", token)
        if not m or m[1] not in aberration_labels:
            raise ValueError(f"'{name}': cannot read '{token}' as <coefficient>=<number><unit> (coefficients {', '.join(aberration_labels)}; units nm, um, mm)")
        if m[1] in seen:
            raise ValueError(f"'{name}': {m[1]} appears twice")
        seen.add(m[1])
        vector[aberration_labels.index(m[1])] = float(m[2]) * unit_scale[m[3]]
    missing = [l for l in aberration_labels if l not in seen]
    if missing:
        raise ValueError(f"'{name}': the name must give all 9 coefficients, missing {', '.join(missing)}")
    return vector, key

def tiff_record(data, name):
    """What save_run stored in a .tif (ImageDescription tag): (exact vector [m], sample info dict), or (None, None)."""
    if not name.lower().endswith((".tif", ".tiff")):
        return None, None
    try:
        record = json.loads(Image.open(io.BytesIO(data)).tag_v2.get(270))
        return np.array([record["aberrations_m"][l] for l in aberration_labels], dtype=float), record.get("sample")
    except Exception:
        return None, None

def inspect_images(over, under):
    """over, under: (bytes, file name) of the uploaded SEM images.
    -> {"vector": 9 coefficients [m] or None, "source": text, "droplet": {"diameter_nm", "angle"} the pair was made from (if the TIFFs
    say so) or None, "messages": [...]}. Raises ValueError for a pair that cannot be used."""
    if over[0] == under[0]:
        raise ValueError("The same image was given as overfocus and as underfocus image.")
    found, messages, problems, samples = {}, [], {}, []
    for expected, (data, name) in (("over", over), ("under", under)):
        try:
            vector, key = parse_image_name(name)
        except ValueError as error:
            found[expected], problems[expected] = None, str(error)
            continue
        if key != expected:
            raise ValueError(f"The file given as {expected}focus image is named as the {key}focus image (…__{channel_name(key)}). Swap the two.")
        exact, sample_info = tiff_record(data, name)
        if sample_info:
            samples.append(sample_info)
        if exact is not None:
            if not np.all(np.abs(vector - exact) <= 6e-4 * np.abs(exact) + 1e-15):
                raise ValueError(f"The {expected}focus file name gives a different vector than the exact one stored inside the TIFF. Was the file renamed?")
            vector = exact
        found[expected] = (vector, exact is not None)
    if found["over"] is None or found["under"] is None:
        if found["over"] is not None or found["under"] is not None:
            raise ValueError("Only one of the two images follows the naming convention, so the true vector is unclear. "
                             + " ".join(problems.values()))
        messages.append({"level": "info", "text": "The file names hold no aberration vector (naming convention: <vector>__over_C1=+5um.tif), "
                         "so there is no true vector to compare with. The CNN still predicts one."})
        return {"vector": None, "source": None, "droplet": None, "made_from": None, "messages": messages}
    (v_over, exact_over), (v_under, exact_under) = found["over"], found["under"]
    width = aberration_bounds[:, 1] - aberration_bounds[:, 0]
    if not np.all(np.abs(v_over - v_under) <= 1e-3 * width):
        differ = [l for l, a, b in zip(aberration_labels, v_over, v_under) if abs(a - b) > 1e-3 * width[aberration_labels.index(l)]]
        raise ValueError(f"The overfocus and underfocus images come from different aberration vectors (they differ in {', '.join(differ)}). "
                         "Both images must be made with the same probe.")
    outside = [l for l, v, (lo, hi) in zip(aberration_labels, v_over, aberration_bounds) if not lo <= v <= hi]
    if outside:
        messages.append({"level": "warning", "text": f"The vector is outside the training range in {', '.join(outside)}: the CNN never saw such PSFs."})
    exact = exact_over and exact_under
    source = "exact vector stored in the TIFF files" if exact else "file names (4 significant digits)"
    droplet, made_from = None, None
    if samples and samples[0].get("source") == "droplet":
        droplet = {"diameter_nm": samples[0]["base_diameter_m"] * 1e9, "angle": samples[0]["contact_angle_deg"]}
    elif samples:
        made_from = samples[0].get("source", "an uploaded sample")
    return {"vector": v_over if exact_over else v_under if exact_under else v_over, "source": source, "droplet": droplet,
            "made_from": made_from, "messages": messages}

##################################################################################################################################################################################################################
"""Saving (Samples/<sample>/<vector>/)"""

def sample_folder(sample, droplet, upload_name):
    """Folder name for this sample: the droplet settings, a saved sample uploaded again (same pixels), or the uploaded file name."""
    if droplet is not None:
        return f"droplet_d={droplet[0] * 1e9:.4g}nm_angle={droplet[1]:.4g}deg"
    for saved in sorted(samples_folder.glob("*/*/sample.tif")):
        if np.array_equal(np.asarray(Image.open(saved), dtype=float), sample.astype(np.float32)):
            return saved.parent.parent.name
    return "uploaded_" + (re.sub(r"[^A-Za-z0-9=+.-]+", "_", re.sub(r"\s*\(\d+\)$", "", Path(upload_name).stem)).strip("_") or "sample")

def save_image(folder, stem, array, full_scale, description=None):
    """array -> <stem>.tif (32-bit float: the exact values, to upload again; `description` as JSON in its ImageDescription tag) and
    <stem>.png (16-bit, to view; 0 -> 0 and the brightest sample pixel -> 65535). Row 0 is the top row of the file."""
    info = {270: json.dumps(description)} if description else {}
    Image.fromarray(np.asarray(array, dtype=np.float32), mode="F").save(folder / f"{stem}.tif", tiffinfo=info)
    Image.fromarray(np.round(np.clip(array / full_scale, 0, 1) * 65535).astype(np.uint16)).save(folder / f"{stem}.png")
    return [f"{stem}.tif", f"{stem}.png"]

def save_run(sample_name, sample, images, shared, predicted, seed, sample_info):
    """Samples/<sample_name>/<vector>/ : sample.tif/.png, <vector>__over_C1=+5um.tif/.png, <vector>__under_C1=-5um.tif/.png and
    vector.json (exact true vector, prediction, seed, settings)."""
    name = vector_name(shared)
    folder = samples_folder / sample_name / name
    folder.mkdir(parents=True, exist_ok=True)
    full_scale = float(sample.max()) if sample.max() > 0 else 1.0      # image = sample (*) PSF, PSF >= 0 with sum <= 1: nothing is brighter
    record = {"aberrations_m": dict(zip(aberration_labels, shared.tolist())), "seed": seed,
              "predicted_m": dict(zip(aberration_labels, predicted.tolist())), "model": model_folder.name,
              "defocus_m": dict(channels), "pixel_size_m": sem_image.pixel_size, "size_px": sample.shape[0],
              "png_full_scale": full_scale, "sample": sample_info}
    files = save_image(folder, "sample", sample, full_scale, {"sample": sample_info})
    for key in channels:
        files += save_image(folder, f"{name}__{channel_name(key)}", images[key], full_scale, {**record, "channel": key})
    (folder / "vector.json").write_text(json.dumps(record, indent=2))
    return {"folder": folder.relative_to(root).as_posix(), "files": files + ["vector.json"]}

##################################################################################################################################################################################################################
"""The pipeline"""

def rel(a, b):
    """Relative difference of two arrays: |a - b| / |b| (root of the summed squares)."""
    return float(np.sqrt(((a - b)**2).sum() / (b**2).sum()))

def relative_error(predicted, truth):
    """Error per coefficient as in the CNN scripts (singleanalysis): (out - ref) / ref * 100 [%], on the coefficients in metres.
    Undefined (NaN) where the true coefficient is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(truth != 0, (predicted - truth) / np.where(truth != 0, truth, 1) * 100, np.nan)

def run(shared, sample=None, upload_name=None, diameter=base_diameter, angle=contact_angle, seed=None, images=None, source=None,
        messages=None, save=True):
    """shared: 9 coefficients [m] (None = unknown, only with uploaded images). sample: uploaded 2-D array, or None for the droplet
    (diameter [m], angle [deg]). images: {"over": array, "under": array} uploaded SEM images, or None to simulate them.
    Returns every array and number the page shows."""
    t0, messages = time.perf_counter(), list(messages or [])
    log = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(log):
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", message="Using padding='same'")         # PyTorch note on even kernels, harmless
        # 1. Sample
        droplet = None
        if sample is None:
            droplet = (diameter, angle)
            sample = droplet_sample(diameter, angle)
            sample_info = {"source": "droplet", "base_diameter_m": diameter, "contact_angle_deg": angle}
        else:
            sample_info = {"source": f"uploaded {upload_name}"}
        shared = None if shared is None else np.asarray(shared, dtype=float)
        uploaded = images is not None
        if uploaded:
            for key, image in images.items():
                if image.shape != sample.shape:
                    raise ValueError(f"The {key}focus image is {image.shape[0]} x {image.shape[1]} px, the sample {sample.shape[0]} x {sample.shape[1]} px: "
                                     "they must be the same size (the same field of view).")

        # 2-3. True PSFs for C1 = +5 um and -5 um and the SEM images = sample (*) PSF; uploaded images are checked against them
        psf_true, simulated = {}, {}
        if shared is not None:
            for key, c1 in channels.items():
                simulated[key], psf = sem_image.image_of_sample(sample, np.r_[c1, shared])
                psf_true[key] = sem_image.crop_psf(psf)
        if not uploaded:
            images = simulated
            outside = [l for l, v, (lo, hi) in zip(aberration_labels, shared, aberration_bounds) if not lo <= v <= hi]
            if outside:
                messages.append({"level": "warning", "text": f"The vector is outside the training range in {', '.join(outside)}: the CNN never saw such PSFs, "
                                 "so expect larger errors there."})
        elif shared is not None:
            for key in channels:
                gain = float((images[key] * simulated[key]).sum() / (images[key]**2).sum())   # best grey-scale factor
                mismatch = rel(images[key] * gain, simulated[key])
                if mismatch > match_tolerance:
                    messages.append({"level": "error", "text": f"The {key}focus image does not match this sample with the vector in its name "
                                     f"(difference {mismatch:.1%}). Check that the sample is the one the images were made from, and the file names."})
                elif abs(gain - 1) > gain_tolerance:
                    messages.append({"level": "warning", "text": f"The {key}focus image is on a different grey scale than the sample (factor {1 / gain:.4g}); "
                                     "it was rescaled before I / S. Save the sample and the images on one grey scale."})
                    images[key] = images[key] * gain

        # 4. PSF = I / S from the image and the sample only
        psf_extracted = {key: sem_image.crop_psf(extract_psf(sample, images[key])) for key in channels}
        if shared is not None:
            for key in channels:
                if rel(psf_extracted[key], psf_true[key]) > 0.05 and not any(m["level"] == "error" for m in messages):
                    messages.append({"level": "warning", "text": f"The {key}focus PSF from I / S is {rel(psf_extracted[key], psf_true[key]):.0%} off the true PSF: "
                                     "rounding in the image file is blown up by I / S. Upload 32-bit .tif (or .npy) files, not PNGs."})
        else:
            for key in channels:
                energy = psf_extracted[key].sum()
                if not 0.95 < energy < 1.02:
                    messages.append({"level": "warning", "text": f"The {key}focus PSF from I / S sums to {energy:.3g} instead of ~1: the image may not come "
                                     "from this sample, or is on another grey scale."})

        # 5. CNN: channels in the training order (defocus_values), divided by the training std; labels -> metres
        cnn = cnn_definitions()
        model, images_std, ranges = load_cnn()
        order = [next(k for k, c1 in channels.items() if np.isclose(c1, d)) for d in defocus_values]
        x = np.stack([psf_extracted[k] for k in order])[None] / images_std
        with torch.no_grad():
            predicted = np.asarray(cnn.labels_to_meters(model(torch.from_numpy(x).float())[0].numpy(), ranges), dtype=float)

        # 6. PSFs of the predicted vector, made like the training data
        outside = [l for l, v, (lo, hi) in zip(aberration_labels, predicted, aberration_bounds) if not lo <= v <= hi]
        if outside:
            messages.append({"level": "warning", "text": f"The CNN predicts values outside the training range ({', '.join(outside)}): "
                             "the prediction is unreliable, the input PSFs are unlike any it was trained on."})
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):   # its notes repeat the warning above
            warnings.simplefilter("ignore")
            made = cnn.make_cnn_input(predicted)[0].numpy().astype(float)
        psf_predicted = {k: made[i] for i, k in enumerate(order)}

        saved = None
        if save and not uploaded:
            saved = save_run(sample_folder(sample, droplet, upload_name), sample, images, shared, predicted, seed, sample_info)
    messages += [{"level": "warning", "text": str(w.message)} for w in caught]
    messages += [{"level": "warning", "text": line} for line in log.getvalue().splitlines() if line.strip()]

    differences = {}
    for key in channels:
        pairs = {"cnn_minus_is": (psf_predicted[key], psf_extracted[key])}           # without a true vector only this one
        if shared is not None:
            pairs = {"is_minus_true": (psf_extracted[key], psf_true[key]), "cnn_minus_true": (psf_predicted[key], psf_true[key]), **pairs}
        differences[key] = {name: a - b for name, (a, b) in pairs.items()}
    recovery = None if shared is None else {k: rel(psf_extracted[k], psf_true[k]) for k in channels}   # I / S vs true PSF
    return {"sample": sample, "images": images, "uploaded": uploaded, "source": source, "recovery": recovery,
            "psf_true": psf_true or None, "psf_extracted": psf_extracted, "psf_predicted": psf_predicted, "differences": differences,
            "truth": shared, "predicted": predicted, "error_pct": None if shared is None else relative_error(predicted, shared),
            "messages": messages, "saved": saved, "seconds": time.perf_counter() - t0}

##################################################################################################################################################################################################################
"""Arrays -> the page"""

def png(array, cmap="gray", vmin=None, vmax=None):
    """2-D array -> 'data:image/png;base64,...'. Row 0 at the bottom (origin='lower', like the plots in the repository)."""
    a = np.asarray(array, dtype=float)
    lo = np.percentile(a, 0.2) if vmin is None else vmin
    hi = np.percentile(a, 99.8) if vmax is None else vmax
    scaled = np.clip((a - lo) / (hi - lo if hi > lo else 1.0), 0, 1)
    rgb = (matplotlib.colormaps[cmap](np.flipud(scaled))[..., :3] * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

def to_json(r):
    top = float(r["sample"].max())                                     # sample and SEM images on one grey scale, from 0
    psf, diff = {}, {}
    for k in channels:
        kinds = {"true": (r["psf_true"] or {}).get(k), "extracted": r["psf_extracted"][k], "predicted": r["psf_predicted"][k]}
        peak = max(a.max() for a in kinds.values() if a is not None)                       # one scale for the PSFs of a channel
        psf[k] = {name: png(a, "inferno", 0, peak) for name, a in kinds.items() if a is not None}
        span = max(np.abs(d).max() for d in r["differences"][k].values()) or peak          # one symmetric scale for the differences
        diff[k] = {"scale_pct": 100 * span / peak,
                   "maps": {name: {"png": png(d, "RdBu_r", -span, span), "max_pct": 100 * float(np.abs(d).max()) / peak}
                            for name, d in r["differences"][k].items()}}
    return {"sample": png(r["sample"], vmin=0, vmax=top), "images": {k: png(v, vmin=0, vmax=top) for k, v in r["images"].items()},
            "psf": psf, "diff": diff, "uploaded": r["uploaded"], "source": r["source"], "recovery": r["recovery"],
            "truth": None if r["truth"] is None else r["truth"].tolist(), "predicted": r["predicted"].tolist(),
            "error_pct": None if r["error_pct"] is None else [None if np.isnan(e) else float(e) for e in r["error_pct"]],
            "messages": r["messages"], "saved": r["saved"], "seconds": r["seconds"],
            "size_px": int(r["sample"].shape[0]), "fov_um": r["sample"].shape[0] * sem_image.pixel_size * 1e6}

def info():
    return {"labels": aberration_labels, "bounds": aberration_bounds.tolist(), "defocus_um": sem_image.defocus * 1e6,
            "pixel_nm": sem_image.pixel_size * 1e9, "image_size": sem_image.image_size, "psf_size": sem_image.psf_size,
            "psf_fov_nm": sem_image.psf_size * sem_image.pixel_size * 1e9, "model": model_folder.name,
            "diameter_nm": base_diameter * 1e9, "angle": contact_angle,
            "name_example": {k: f"{vector_name(cnn_definitions().validation_analysis_vector)}__{channel_name(k)}.tif" for k in channels}}

##################################################################################################################################################################################################################
"""Server"""

lock = threading.Lock()                 # one run at a time (the PSF generator and the CNN are shared)

def decode(upload):
    return (base64.b64decode(upload["data"]), upload["name"]) if upload else None

class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send(200, (here / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/info":
            self.send(200, info())
        else:
            self.send(404, {"error": "not found"})

    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            if self.path == "/vector":                  # {"mode": "example" | "random"}
                vector, seed = aberration_vector(request.get("mode", "example"))
                return self.send(200, {"vector": vector.tolist(), "seed": seed})
            over, under = decode(request.get("over")), decode(request.get("under"))
            if self.path == "/inspect":                 # uploaded SEM images: their vector and any problem, before running
                if not (over and under):
                    return self.send(200, {"vector": None, "source": None, "droplet": None, "made_from": None, "messages": []})
                found = inspect_images(over, under)
                return self.send(200, {**found, "vector": None if found["vector"] is None else found["vector"].tolist()})
            if self.path != "/run":
                return self.send(404, {"error": "not found"})
            upload = decode(request.get("sample"))
            sample = load_image(*upload, "sample") if upload else None
            kwargs = {"diameter": float(request.get("diameter_nm", base_diameter * 1e9)) * 1e-9,
                      "angle": float(request.get("angle", contact_angle))}
            if over or under:
                if not (over and under):
                    raise ValueError("Upload both SEM images (overfocus and underfocus), or switch back to simulating them.")
                found = inspect_images(over, under)
                images = {"over": load_image(*over, "overfocus image"), "under": load_image(*under, "underfocus image")}
                kwargs.update(images=images, source=found["source"], messages=found["messages"])
                vector = found["vector"]
            else:
                vector = request.get("vector")
                if vector is None or len(vector) != len(aberration_labels) or not all(isinstance(v, (int, float)) and np.isfinite(v) for v in vector):
                    raise ValueError(f"The aberration vector must be {len(aberration_labels)} numbers ({', '.join(aberration_labels)}).")
                kwargs["seed"] = request.get("seed")
            with lock:
                result = run(vector, sample, upload[1] if upload else None, **kwargs)
            self.send(200, to_json(result))
        except Exception as error:                      # shown on the page instead of a crash
            traceback.print_exc()
            self.send(400, {"error": str(error)})

    def log_message(self, *args):                       # keep the terminal quiet
        pass

def main():
    """This function runs everything from this file"""
    print(f"Loading the CNN ({model_folder.name}) ...")
    load_cnn()
    for p in range(port, port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", p), Handler)
            break
        except OSError:
            continue
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Pipeline V1 running at {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")

if __name__ == "__main__":
    main() # makes sure this only runs if you run *this* file, not if this file is imported somewhere else
