"""Numerical checks of the sample, the image (= sample (*) PSF) and the PSF extraction (= I / S). Run: python validate.py"""
# External imports
import math
import numpy as np
# Internal imports
from sample import Droplet
from sem_image import Microscope, Probe, convolve, max_ray_deviation, simulate
from generate_psf_dataset_NEW import PSFGenerator
from Extract_PSF import extract_psf

ok = True

def check(name, value, expected, rtol=None, atol=None):
    global ok
    err = abs(value - expected)
    passed = err <= (atol if atol is not None else rtol * abs(expected))
    ok &= passed
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {value:.6g} vs {expected:.6g}")

print("1) Spherical cap geometry")
d = Droplet(400e-9, 90)
check("hemisphere: height = base radius", d.height, 200e-9, rtol=1e-12)
check("hemisphere: volume = 2/3 pi R^3", d.volume, 2 / 3 * math.pi * (200e-9)**3, rtol=1e-12)
d = Droplet(400e-9, 150)
check("theta=150: slice radius at equator = sphere radius", float(d.slice_radius(d.center_z)), d.sphere_radius, rtol=1e-12)
check("Bond number of a 2 um water drop is negligible", Droplet(2e-6, 90).bond_number(1000, 0.072) < 1e-6, True, atol=0)

print("2) Probe matches PSF_from_Image exactly (same code, same settings)")
mic = Microscope()
ab = np.array([0.5e-6, 0, 0, 0, 0, 0, 10e-6, 1e-3, 0, 0])
pr = Probe(mic, 2e-9, max_ray_deviation(ab, mic.alpha))
ref = PSFGenerator(mic.voltage, mic.alpha, pr.p, pr.n, pr.crop)(ab)
check("max |difference|", float(np.abs(pr.fine(ab) - ref).max()), 0.0, atol=1e-12)
psf, energy = pr.binned(ab)
check("binned probe keeps the intensity (sum)", energy, 1.0, rtol=0.01)

print("3) Large defocus -> geometric disk of radius C1*alpha (rms radius = C1*alpha/sqrt(2))")
v = np.array([5e-6, 0, 0, 0, 0, 0, 0, 0, 0, 0])
pr = Probe(mic, 2e-9, max_ray_deviation(v, mic.alpha))
psf, _ = pr.binned(v)
k = psf.shape[0] // 2
yy, xx = (np.indices(psf.shape) - k) * 2e-9
rms = math.sqrt((psf * (xx**2 + yy**2)).sum() / psf.sum())
check("rms radius", rms, v[0] * mic.alpha / math.sqrt(2), rtol=0.05)
cx, cy = (psf * xx).sum() / psf.sum(), (psf * yy).sum() / psf.sum()
check("probe centred on a pixel (centroid)", math.hypot(cx, cy), 0.0, atol=0.05e-9)

print("4) Image = sample (*) PSF")
r = simulate(400e-9, 70, aberrations=np.zeros(10), image_size=127)
check("no aberrations -> image = sample (max |image - sample| / max)", float(np.abs(r.image - r.sample).max() / r.sample.max()), 0.0, atol=0.02)
delta = np.zeros_like(r.sample); delta[63, 63] = 1.0
check("convolving with a centred delta changes nothing", float(np.abs(convolve(r.sample, delta) - r.sample).max()), 0.0, atol=1e-12)
sharp = simulate(400e-9, 60, aberrations=np.zeros(10), image_size=127)
blur = simulate(400e-9, 60, aberrations=np.array([3e-6, 0, 0, 0, 0, 0, 0, 0, 0, 0]), image_size=127)
check("defocus blurs the bright rim (lower maximum)", float(blur.image.max() < sharp.image.max()), 1.0, atol=0)

print("5) PSF = I / S gives back exactly the PSF that made the image")
ab = np.array([2e-6, -7e-7, 4e-7, 5e-6, -5e-6, -8e-6, 1.5e-5, 5e-4, 0, 0])      # asymmetric probe (coma, 3-fold)
for theta in (70, 130):
    r = simulate(500e-9, theta, aberrations=ab)
    err = float(np.abs(extract_psf(r.sample, r.image) - r.psf).max() / r.psf.max())
    check(f"theta = {theta} deg: max |extracted - PSF| / max PSF", err, 0.0, atol=1e-8)

r = simulate()
print(f"\nDefault simulation ({len(r.x)} px): {r.compute_time:.2f} s")
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
