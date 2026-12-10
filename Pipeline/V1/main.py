"""Pipeline V1: run this file and a web page opens (index.html) that runs the whole pipeline and shows every step.
Run: python Pipeline/V1/main.py          (stop with Ctrl+C)

  1. Sample           a droplet (PSF_From_Real_Image/sample.py + sem_image.make_sample), or an uploaded image
  2. Aberrations      the example vector of the CNN script (validation_analysis_vector), or a random one drawn like the
                      training data (sem_image.random_aberrations)
  3. PSF + images     sem_image.image_of_sample: PSF for C1 = +5 um (overfocus) and -5 um (underfocus), image = sample (*) PSF
  4. PSF = I / S      Extract_PSF.extract_psf on each image and the sample, central 128 x 128 (sem_image.crop_psf)
  5. CNN              ConvolutionalNeural_Net_Iter.6 (CNN, labels_to_meters, make_cnn_input), weights in Trained_Models/CNN_iteration_6_v1_9
  6. Compare          predicted against true coefficients; the PSFs of the predicted vector against the extracted PSFs

Every run saves the sample and its overfocus and underfocus images in Samples/<sample>/.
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
samples_folder = here / "Samples"       # Samples/<sample>/: the sample and its overfocus / underfocus images of every run
cnn_script = root / "ConvolutionalNeural_Net_Iter.6" / "CNN_iteration_6_Through_Focus.py"
cnn_script_marker = "###Creation of the CNN object instance"   # the script trains / evaluates from this line on; only the part above is loaded
model_folder = root / "ConvolutionalNeural_Net_Iter.6" / "Trained_Models" / "CNN_iteration_6_v1_9"   # <name>.pth and model_data.npz
channels = {"over": +sem_image.defocus, "under": -sem_image.defocus}   # C1 of the two images [m]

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

def load_image(data, name):
    """Uploaded file -> 2-D float array (.npy, or any image Pillow reads; colour is averaged to grey)."""
    image = np.load(io.BytesIO(data), allow_pickle=False) if name.lower().endswith(".npy") else np.asarray(Image.open(io.BytesIO(data)))
    image = np.asarray(image, dtype=float)
    if image.ndim == 3:
        image = image[..., :3].mean(axis=2)
    if image.ndim != 2 or image.shape[0] != image.shape[1] or image.shape[0] < sem_image.psf_size:
        raise ValueError(f"{name}: the sample must be a square greyscale image of at least {sem_image.psf_size} px, got {image.shape}")
    return image

def aberration_vector(mode, seed=None):
    """'example' -> validation_analysis_vector of the CNN script; 'random' -> sem_image.random_aberrations (like the training data).
    Returns (9 coefficients [m], seed or None)."""
    if mode == "example":
        return np.asarray(cnn_definitions().validation_analysis_vector, dtype=float), None
    seed = int(np.random.SeedSequence().entropy % 2**32) if seed is None else int(seed)
    return sem_image.random_aberrations(seed=seed), seed

##################################################################################################################################################################################################################
"""Saving (Samples/)"""

name_units = {"A1": (1e-9, "nm"), "B2": (1e-6, "um"), "A2": (1e-6, "um"), "C3": (1e-3, "mm"), "A3": (1e-6, "um")}

def vector_name(shared):
    """9 coefficients [m] -> 'A1r=200nm_A1i=0nm_..._A3i=0um' (4 significant digits; the .json holds the exact values)."""
    return "_".join(f"{l}={v / name_units[l[:2]][0]:.4g}{name_units[l[:2]][1]}" for l, v in zip(aberration_labels, shared))

def sample_folder(sample, droplet, upload_name):
    """Folder name for this sample: the droplet settings, a saved sample uploaded again (same pixels), or the uploaded file name."""
    if droplet is not None:
        return f"droplet_d={droplet[0] * 1e9:.4g}nm_angle={droplet[1]:.4g}deg"
    for saved in sorted(samples_folder.glob("*/sample.tif")):
        if np.array_equal(np.asarray(Image.open(saved), dtype=float), sample.astype(np.float32)):
            return saved.parent.name
    return "uploaded_" + (re.sub(r"[^A-Za-z0-9=+.-]+", "_", Path(upload_name).stem).strip("_") or "sample")

def save_image(stem, array, folder, full_scale):
    """array -> <stem>.tif (32-bit float: the exact values, to use again) and <stem>.png (16-bit, to view; one grey scale per sample,
    0 -> 0 and the brightest sample pixel -> 65535). Row 0 is the top row of the file."""
    Image.fromarray(np.asarray(array, dtype=np.float32), mode="F").save(folder / f"{stem}.tif")
    Image.fromarray(np.round(np.clip(array / full_scale, 0, 1) * 65535).astype(np.uint16)).save(folder / f"{stem}.png")
    return [f"{stem}.tif", f"{stem}.png"]

def save_run(folder_name, sample, images, shared, predicted, seed, sample_info):
    """Samples/<folder_name>/ : sample.tif/.png, <vector>__over_C1=+5um.tif/.png, <vector>__under_C1=-5um.tif/.png and <vector>.json."""
    folder = samples_folder / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    full_scale = float(sample.max()) if sample.max() > 0 else 1.0      # image = sample (*) PSF, PSF >= 0 with sum <= 1: nothing is brighter
    name = vector_name(shared)
    files = save_image("sample", sample, folder, full_scale)
    for key, c1 in channels.items():
        files += save_image(f"{name}__{key}_C1={c1 * 1e6:+g}um", images[key], folder, full_scale)
    record = {"aberrations_m": dict(zip(aberration_labels, shared.tolist())), "seed": seed,
              "predicted_m": dict(zip(aberration_labels, predicted.tolist())), "model": model_folder.name,
              "defocus_m": {k: c1 for k, c1 in channels.items()}, "pixel_size_m": sem_image.pixel_size, "size_px": sample.shape[0],
              "png_full_scale": full_scale, "sample": sample_info}
    (folder / f"{name}.json").write_text(json.dumps(record, indent=2))
    return {"folder": folder.relative_to(root).as_posix(), "files": files + [f"{name}.json"]}

##################################################################################################################################################################################################################
"""The pipeline"""

def run(shared, sample=None, upload_name=None, diameter=base_diameter, angle=contact_angle, seed=None, save=True):
    """shared: 9 coefficients [m] (seed: the seed it was drawn with, if random; only saved). sample: uploaded 2-D array, or None for the droplet (diameter [m], angle [deg]).
    Returns every array and number the page shows."""
    t0, notes = time.perf_counter(), []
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
        shared = np.asarray(shared, dtype=float)

        # 2-3. True PSFs for C1 = +5 um and -5 um, and the SEM images = sample (*) PSF
        images, psf_true, psf_extracted = {}, {}, {}
        for key, c1 in channels.items():
            images[key], psf = sem_image.image_of_sample(sample, np.r_[c1, shared])
            psf_true[key] = sem_image.crop_psf(psf)
            # 4. PSF = I / S from the image and the sample only
            psf_extracted[key] = sem_image.crop_psf(extract_psf(sample, images[key]))

        # 5. CNN: channels in the training order (defocus_values), divided by the training std; labels -> metres
        cnn = cnn_definitions()
        model, images_std, ranges = load_cnn()
        order = [next(k for k, c1 in channels.items() if np.isclose(c1, d)) for d in defocus_values]
        x = np.stack([psf_extracted[k] for k in order])[None] / images_std
        with torch.no_grad():
            predicted = np.asarray(cnn.labels_to_meters(model(torch.from_numpy(x).float())[0].numpy(), ranges), dtype=float)

        # 6. PSFs of the predicted vector, made like the training data
        made = cnn.make_cnn_input(predicted)[0].numpy().astype(float)
        psf_predicted = {k: made[i] for i, k in enumerate(order)}

        saved = save_run(sample_folder(sample, droplet, upload_name), sample, images, shared, predicted,
                         seed, sample_info) if save else None
    notes += [str(w.message) for w in caught] + [line for line in log.getvalue().splitlines() if line.strip()]
    rel = lambda a, b: float(np.sqrt(((a - b)**2).sum() / (b**2).sum()))     # relative difference of two PSFs
    width = aberration_bounds[:, 1] - aberration_bounds[:, 0]
    return {"sample": sample, "images": images, "psf_true": psf_true, "psf_extracted": psf_extracted, "psf_predicted": psf_predicted,
            "extraction_error": {k: rel(psf_extracted[k], psf_true[k]) for k in channels},
            "fit_error": {k: rel(psf_predicted[k], psf_extracted[k]) for k in channels},
            "truth": shared, "predicted": predicted, "error_pct": (predicted - shared) / width * 100,
            "notes": notes, "saved": saved, "seconds": time.perf_counter() - t0}

##################################################################################################################################################################################################################
"""Arrays -> the page"""

def png(array, cmap="gray", vmax=None):
    """2-D array -> 'data:image/png;base64,...'. Row 0 at the bottom (origin='lower', like the plots in the repository)."""
    a = np.asarray(array, dtype=float)
    lo, hi = (0.0, vmax) if vmax is not None else (np.percentile(a, 0.2), np.percentile(a, 99.8))
    scaled = np.clip((a - lo) / (hi - lo if hi > lo else 1.0), 0, 1)
    rgb = (matplotlib.colormaps[cmap](np.flipud(scaled))[..., :3] * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

def to_json(r):
    psf = {}
    for k in channels:
        top = max(r["psf_true"][k].max(), r["psf_extracted"][k].max(), r["psf_predicted"][k].max())   # one scale per channel
        psf[k] = {name: png(r[f"psf_{name}"][k], "inferno", top) for name in ("true", "extracted", "predicted")}
    top = float(r["sample"].max())                                     # sample and SEM images on one grey scale, from 0
    return {"sample": png(r["sample"], vmax=top), "images": {k: png(v, vmax=top) for k, v in r["images"].items()}, "psf": psf,
            "extraction_error": r["extraction_error"], "fit_error": r["fit_error"],
            "truth": r["truth"].tolist(), "predicted": r["predicted"].tolist(), "error_pct": r["error_pct"].tolist(),
            "notes": r["notes"], "saved": r["saved"], "seconds": r["seconds"],
            "size_px": int(r["sample"].shape[0]), "fov_um": r["sample"].shape[0] * sem_image.pixel_size * 1e6}

def info():
    return {"labels": aberration_labels, "bounds": aberration_bounds.tolist(), "defocus_um": sem_image.defocus * 1e6,
            "pixel_nm": sem_image.pixel_size * 1e9, "image_size": sem_image.image_size, "psf_size": sem_image.psf_size,
            "psf_fov_nm": sem_image.psf_size * sem_image.pixel_size * 1e9, "model": model_folder.name,
            "diameter_nm": base_diameter * 1e9, "angle": contact_angle}

##################################################################################################################################################################################################################
"""Server"""

lock = threading.Lock()                 # one run at a time (the PSF generator and the CNN are shared)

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
            if self.path != "/run":
                return self.send(404, {"error": "not found"})
            upload = request.get("sample")
            sample = load_image(base64.b64decode(upload["data"]), upload["name"]) if upload else None
            with lock:
                result = run(request["vector"], sample, upload["name"] if upload else None,
                             float(request.get("diameter_nm", base_diameter * 1e9)) * 1e-9, float(request.get("angle", contact_angle)), request.get("seed"))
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
