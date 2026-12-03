"""Numerical checks of the droplet + SEM image model. Run: python validate.py"""
# External imports
import math
import numpy as np
# Internal imports
from sample import Droplet
from sem_image import Microscope, Probe, simulate
from generate_psf_dataset import PSFGenerator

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
pr = Probe(mic, ab, 2e-9, 0.5e-6, 0.5e-6)
ref = PSFGenerator(mic.voltage, mic.alpha, pr.p, pr.n, pr.crop)(ab)
check("max |difference|", float(np.abs(pr.fine(ab) - ref).max()), 0.0, atol=1e-12)
psf, energy = pr.binned(ab)
check("binned probe keeps the intensity (sum)", energy, 1.0, rtol=0.01)

print("3) Large defocus -> geometric disk of radius C1*alpha (rms radius = C1*alpha/sqrt(2))")
c1 = 5e-6
pr = Probe(mic, [c1, 0, 0, 0, 0, 0, 0, 0, 0, 0], 2e-9, c1, c1)
psf, _ = pr.binned(pr.vector(c1))
k = psf.shape[0] // 2
yy, xx = (np.indices(psf.shape) - k) * 2e-9
rms = math.sqrt((psf * (xx**2 + yy**2)).sum() / psf.sum())
check("rms radius", rms, c1 * mic.alpha / math.sqrt(2), rtol=0.05)
cx, cy = (psf * xx).sum() / psf.sum(), (psf * yy).sum() / psf.sum()
check("probe centred on a pixel (centroid)", math.hypot(cx, cy), 0.0, atol=0.05e-9)

print("4) Perfect probe (no aberrations, tiny diffraction) -> image equals sample")
r = simulate(400e-9, 70, aberrations=np.zeros(10), image_size=128)
check("max |image - sample| / max(sample)", float(np.abs(r.image - r.sample).max() / r.sample.max()), 0.0, atol=0.02)
check("sum of layer images = image", float(np.abs(sum(L.image for L in r.layers) - r.image).max()), 0.0, atol=1e-12)
check("sum of layer samples = sample", float(np.abs(sum(L.sample for L in r.layers) - r.sample).max()), 0.0, atol=1e-12)

print("5) Height-dependent defocus: a layer at height z with C1 = 0 sees the probe of C1 = z")
r = simulate(1000e-9, 90, aberrations=np.zeros(10), image_size=128)
top = r.layers[-1]
check("defocus of top layer = its height", top.defocus, top.z_center, rtol=1e-12)
check("top layer is near the apex", top.z_center, r.droplet.height, atol=r.layer_step)

print("6) Defocus blurs the rim: edge width grows with C1")
sharp = simulate(400e-9, 60, aberrations=np.zeros(10), image_size=128)
blur = simulate(400e-9, 60, aberrations=np.array([3e-6, 0, 0, 0, 0, 0, 0, 0, 0, 0]), image_size=128)
check("blurred rim is dimmer than the sharp rim", float(blur.image.max() < sharp.image.max()), 1.0, atol=0)

r = simulate()
print(f"\nDefault simulation (256 px, {len(r.layers)} layers): {r.compute_time:.2f} s")
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
