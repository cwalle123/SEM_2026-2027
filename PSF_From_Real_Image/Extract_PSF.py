"""Get the PSF back from the SEM image and the known sample ONLY:   PSF = IFFT( FFT(image) / FFT(sample) )
Run: python Extract_PSF.py               -> uses the newest Data/focus_pair_*.npz written by sem_image.py (makes one if there is none)
     python Extract_PSF.py <file>.npz    -> uses that file

The PSF is computed from 'sample', 'image_over' and 'image_under' only. The PSFs and aberration vectors that sem_image.py
also saved are NOT used for it; compare_with_truth() only loads them afterwards to check the result."""
# External imports
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
# Internal imports
from sem_image import crop_psf, psf_size

data_folder = Path(__file__).resolve().parent / "Data"

##################################################################################################################################################################################################################
"""PSF = I / S"""

def extract_psf(sample, image):
    """sem_image.py makes image = sample (*) PSF (one convolution), so in the Fourier domain I = S * P and P = I / S.
    Returns the PSF with its centre at index N // 2, like the PSF sem_image.py used."""
    S = np.fft.fft2(sample)
    if np.any(S == 0):
        raise ValueError("FFT(sample) has exact zeros, I / S is undefined there. Is the sample centred between pixels? (see sem_image.py)")
    return np.fft.fftshift(np.fft.ifft2(np.fft.fft2(image) / S).real)

def extract_focus_pair(path):
    """Overfocus and underfocus PSFs from a file written by sem_image.save_focus_pair, using the sample and images only.
    psf_over / psf_under are the central psf_size x psf_size (128 x 128) part, the CNN PSF size; the image-sized PSFs are
    kept as psf_over_full / psf_under_full."""
    with np.load(path) as d:
        sample, image_over, image_under, pixel_size = d["sample"], d["image_over"], d["image_under"], float(d["pixel_size"])
    full_over, full_under = extract_psf(sample, image_over), extract_psf(sample, image_under)
    return {"psf_over": crop_psf(full_over), "psf_under": crop_psf(full_under), "psf_over_full": full_over, "psf_under_full": full_under,
            "sample": sample, "image_over": image_over, "image_under": image_under, "pixel_size": pixel_size,
            "source": str(path)}

def save_extracted(result):
    """Writes <source>_psf_extracted.npz next to the source file (the 128 x 128 PSFs). Returns its path."""
    path = Path(str(result["source"]).replace(".npz", "_psf_extracted.npz"))
    np.savez(path, psf_over=result["psf_over"], psf_under=result["psf_under"], pixel_size=result["pixel_size"],
             source=result["source"])
    return path

##################################################################################################################################################################################################################
"""Checking (only AFTER the extraction): compare with the PSFs sem_image.py used"""

def compare_with_truth(result):
    with np.load(result["source"]) as d:
        truth = {"over": crop_psf(d["psf_over"]), "under": crop_psf(d["psf_under"]), "vectors": d["aberration_vectors"]}   # older files hold image-sized PSFs
    for key in ("over", "under"):
        truth[f"error_{key}"] = float(np.abs(result[f"psf_{key}"] - truth[key]).max() / truth[key].max())
    return truth

##################################################################################################################################################################################################################
"""Plotting"""

def plot_extraction(result, truth=None, show=True):
    """Top: the inputs (sample and the two images). Bottom: the extracted PSFs, and the PSFs sem_image.py used if given."""
    n = len(result["sample"])
    half = result["pixel_size"] * n / 2 * 1e6                                  # image half width [um]
    cols = 4 if truth is not None else 3
    fig, ax = plt.subplots(2, cols, figsize=(4.4 * cols, 8.4), layout="constrained")
    vmax = max(np.percentile(result[k], 99.8) for k in ("sample", "image_over", "image_under"))
    for a, key, title in zip(ax[0], ("sample", "image_over", "image_under"),
                             ("Sample (input)", "Overfocus image (input)", "Underfocus image (input)")):
        a.imshow(result[key], cmap="gray", origin="lower", extent=(-half, half, -half, half), vmin=0, vmax=vmax)
        a.set_title(title); a.set_xlabel("x [µm]")

    panels = [(result["psf_over"], "Extracted PSF, overfocus"), (result["psf_under"], "Extracted PSF, underfocus")]
    if truth is not None:
        panels = [panels[0], (truth["over"], "PSF used, overfocus (truth)"), panels[1], (truth["under"], "PSF used, underfocus (truth)")]
        ax[0, 3].axis("off")
        ax[0, 3].text(0, 0.5, "Aberration vector (truth):\n\n"
                      + "\n".join(f"{l:>4} = {v: .3e} m" for l, v in zip(
                          ["C1", "A1r", "A1i", "B2r", "B2i", "A2r", "A2i", "C3", "A3r", "A3i"], truth["vectors"][0]))
                      + f"\n\n(underfocus: C1 = {truth['vectors'][1][0]:.1e} m)"
                      + f"\n\nmax |extracted - truth| / max truth:\n  over  {truth['error_over']:.1e}\n  under {truth['error_under']:.1e}",
                      family="monospace", fontsize=8.5, va="center", transform=ax[0, 3].transAxes)
    k = len(result["psf_under"]) // 2                                          # PSF centre (the PSFs are psf_size x psf_size)
    big = np.argwhere(np.abs(result["psf_under"]) > np.abs(result["psf_under"]).max() * 1e-3)
    h = min(k - 1, int(np.abs(big - k).max()) + 3) if len(big) else k - 1     # zoom on the PSF
    for a, (psf, title) in zip(ax[1], panels):
        hn = h * result["pixel_size"] * 1e9
        a.imshow(psf[k - h:k + h + 1, k - h:k + h + 1], cmap="inferno", origin="lower", extent=(-hn, hn, -hn, hn))
        a.set_title(title); a.set_xlabel("x [nm]")
    for a in ax[1, len(panels):]:
        a.axis("off")
    fig.suptitle(f"PSF = I / S from image and sample only  ·  image {n} x {n} px, PSF {len(result['psf_under'])} x "
                 f"{len(result['psf_under'])} px, {result['pixel_size'] * 1e9:.2g} nm/px  ·  {Path(result['source']).name}")
    if show:
        plt.show()
    return fig

##############################################################################################
""""Run this file"""

def newest_focus_pair(folder=data_folder):
    files = sorted((p for p in Path(folder).glob("focus_pair_*.npz") if not p.stem.endswith("_psf_extracted")),
                   key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None

def main():
    """This function runs everything from this file"""
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else newest_focus_pair()
    if path is None:                                           # nothing saved yet: let sem_image.py make a sample and its images
        from sem_image import focus_pair, save_focus_pair
        print("No focus pair in Data/ yet, making one with sem_image.py ...")
        path = save_focus_pair(focus_pair())
    print("input:", path)
    result = extract_focus_pair(path)                          # sample + images only
    print("saved:", save_extracted(result))
    truth = compare_with_truth(result)                         # only now look at the PSFs sem_image.py used
    print(f"max |extracted - true PSF| / max: overfocus {truth['error_over']:.1e}, underfocus {truth['error_under']:.1e}")
    plot_extraction(result, truth)

if __name__ == "__main__":
    main() # makes sure this only runs if you run *this* file, not if this file is imported somewhere else
