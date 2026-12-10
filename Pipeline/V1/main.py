"""Pipeline V1: run this file, a web page opens where you upload the images and see every step and the result.
Run: python Pipeline/V1/main.py          (stop with Ctrl+C)

The page (index.html) talks to this small local server; the server runs pipeline.run() and sends back the images as PNGs
and the numbers as JSON. It only listens on this computer (127.0.0.1), nothing is sent anywhere else."""
# External imports
import base64
import io
import json
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import matplotlib
from PIL import Image
# Internal imports
import pipeline
from pipeline import aberration_bounds, aberration_labels, sem_image

here = Path(__file__).resolve().parent
port = 8765                     # first port tried; the next free one is used if it is taken

##################################################################################################################################################################################################################
"""Arrays -> PNG for the page"""

def png(array, cmap="gray", vmin=None, vmax=None):
    """2-D array -> 'data:image/png;base64,...'. Row 0 is drawn at the BOTTOM (origin='lower', like the plots in the repository)."""
    a = np.asarray(array, dtype=float)
    vmin = np.percentile(a, 0.2) if vmin is None else vmin
    vmax = np.percentile(a, 99.8) if vmax is None else vmax
    scaled = np.clip((a - vmin) / (vmax - vmin if vmax > vmin else 1.0), 0, 1)
    rgb = (matplotlib.colormaps[cmap](np.flipud(scaled))[..., :3] * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

def to_json(result):
    psfs, rec = result["psfs"], result["reconstructed"]
    pairs = []
    for i, name in enumerate(("over", "under")):
        top = max(psfs[i].max(), rec[i].max())                     # input and reconstruction on one scale
        pairs.append({"name": name, "input": png(psfs[i], "inferno", 0, top), "reconstructed": png(rec[i], "inferno", 0, top),
                      "difference": png(np.abs(psfs[i] - rec[i]), "inferno", 0, top), "rel_error": float(result["rel_error"][i])})
    n = result["sample"].shape[0]
    return {"images": {"sample": png(result["sample"]), "over": png(result["image_over"]), "under": png(result["image_under"])},
            "psfs": pairs, "predicted": result["predicted"].tolist(),
            "truth": None if result["truth"] is None else result["truth"].tolist(),
            "notes": result["notes"], "seconds": result["seconds"], "size_px": n, "saved_to": result["saved_to"],
            "fov_um": n * sem_image.pixel_size * 1e6, "psf_fov_nm": sem_image.psf_size * sem_image.pixel_size * 1e9}

def info():
    """Settings the page shows and uses for its form."""
    return {"labels": aberration_labels, "bounds": aberration_bounds.tolist(), "example": pipeline.example_aberrations.tolist(),
            "defocus_um": sem_image.defocus * 1e6, "pixel_nm": sem_image.pixel_size * 1e9, "image_size": sem_image.image_size,
            "psf_size": sem_image.psf_size, "model": pipeline.model_folder.name,
            "diameter_nm": pipeline.base_diameter * 1e9, "angle": pipeline.contact_angle}

##################################################################################################################################################################################################################
"""Server"""

lock = threading.Lock()         # one pipeline run at a time (the PSF generator and CNN are shared)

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
        if self.path != "/run":
            return self.send(404, {"error": "not found"})
        try:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            files = {key: pipeline.load_image(base64.b64decode(f["data"]), f["name"]) if f else None
                     for key, f in ((k, request.get(k)) for k in ("sample", "over", "under"))}
            with lock:
                result = pipeline.run(files["sample"], files["over"], files["under"], aberrations=request.get("aberrations"),
                                      diameter=float(request.get("diameter_nm", info()["diameter_nm"])) * 1e-9,
                                      angle=float(request.get("angle", info()["angle"])),
                                      sample_name=(request.get("sample") or {}).get("name"))
            self.send(200, to_json(result))
        except Exception as error:                              # shown on the page instead of a crash
            traceback.print_exc()
            self.send(400, {"error": str(error)})

    def log_message(self, *args):                               # keep the terminal quiet
        pass

def main():
    """This function runs everything from this file"""
    print(f"Loading the CNN ({pipeline.model_folder.name}) ...")
    pipeline.load_cnn()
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
