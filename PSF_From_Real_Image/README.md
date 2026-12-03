# PSF from real image

Getting the PSF of the probe from an SEM image of a known sample.

`sem_image.py` makes a **known sample** (a liquid nanodroplet on a flat substrate) and its **SEM images** in overfocus and
underfocus: `image = sample ⊛ PSF`, with a random aberrated probe from [`PSF_from_Image`](../PSF_from_Image).
`Extract_PSF.py` then gets the PSFs back from the sample and the images only: `PSF = IFFT(FFT(image) / FFT(sample))`.
Because the sample and the aberration vector are known exactly, the result can be checked against the truth.

## Files

| File             | What it does                                                                                                    |
|------------------|-----------------------------------------------------------------------------------------------------------------|
| `sem_image.py`   | **Makes the data.** Random probe (drawn like the CNN training data) → sample, overfocus and underfocus images, saved with the PSFs and aberration vectors, and plotted |
| `Extract_PSF.py` | **Gets the PSF.** PSF = I / S in the Fourier domain, from the saved sample and images only, then checks against the PSFs that were used |
| `sample.py`      | The sample: exact droplet shape (`Droplet`, a spherical cap) and a simple 3-D matplotlib plot (`make_droplet`, `plot_droplet`) |
| `validate.py`    | Numerical checks, including that I / S gives the PSF back exactly                                               |
| `Data/`          | Output folder for the saved pairs                                                                               |

Needs `numpy`, `scipy` and `matplotlib`, the same as `PSF_from_Image`.

## Usage

```
python sem_image.py     # new random probe -> sample, overfocus and underfocus images; saved to Data/ and plotted
python Extract_PSF.py   # PSFs from the newest saved sample + images (or: python Extract_PSF.py Data/<file>.npz)
python sample.py        # 3-D plot of the droplet
python validate.py      # checks
```

From code:

```python
from sem_image import focus_pair, plot_focus_pair, save_focus_pair, simulate
from Extract_PSF import extract_psf

pair = focus_pair(n_coefficients=3)     # random A1r, A1i, C3 within aberration_bounds (7 or 9 for more coefficients)
plot_focus_pair(pair)                   # sample | overfocus (C1 = +defocus) | underfocus (C1 = -defocus)
path = save_focus_pair(pair)            # Data/focus_pair_<date>_<time>_seed<seed>.npz and .json

r = simulate(aberrations=[2e-6, 0, 0, 0, 0, 0, 0, 1e-3, 0, 0])     # one image with your own vector [m]
psf = extract_psf(r.sample, r.image)                                # == r.psf
```

`focus_pair()` options: `shared` (your own 9 coefficients instead of random ones), `seed` (makes the same probe again),
`defocus` (default: the CNN channels in `generate_psf_dataset_NEW.py`), `base_diameter` (default 500 nm),
`contact_angle` (default 70°), and anything `simulate()` takes (`image_size`, `fov`, `microscope`, `detector`).
The defaults are set at the top of `sample.py` (droplet) and `sem_image.py` (defocus, image size).

## Making the data (`sem_image.py`)

1. **Sample.** The droplet is a spherical cap with base diameter D and contact angle θ. Every pixel gets the
   secondary-electron (SE) signal of the surface seen from straight above: secant law × detector × material. The steep
   rim of the drop is therefore bright, as in real SEM images of particles.
2. **PSF.** The probe intensity for the full aberration vector `[C1, A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i]`, computed
   with `PSFGenerator` from `PSF_from_Image/generate_psf_dataset_NEW.py` (the same code as the CNN training data) on a
   fine grid (< λ/2α), summed per image pixel and centred in an image-sized array.
3. **Image.** `image = sample ⊛ PSF`: one convolution, done with FFTs.

- The random coefficients come from `make_aberration_sets` in `generate_psf_dataset_NEW.py`, so they follow the same
  bounds and coefficient sets as the CNN training data. The defocus is taken from `defocus_values` there (+C1 and −C1),
  so changing it in that file changes it here too.
- **Saved:** the `.npz` holds `sample`, `image_over`, `image_under`, `psf_over`, `psf_under` (the PSFs used, image-sized,
  centre at index N // 2), `aberration_vectors` (2 × 10: overfocus, underfocus, in metres, order `vector_labels`), the 9
  `shared` coefficients, the `seed`, the pixel size and all settings. The `.json` holds the vectors and settings in
  readable form. The `.npz` files are git-ignored like the other datasets; the `.json` files are not.
- **Speed:** µm-scale defocus needs a large PSF grid. The first pair in a Python session takes up to ~30 s while
  `PSFGenerator` builds its basis maps; every next random pair reuses that grid (the window is sized from the worst case
  of the bounds) and takes a few seconds.

## Getting the PSF (`Extract_PSF.py`)

1. Reads **only** `sample`, `image_over`, `image_under` and `pixel_size` from the saved file, the same things a real
   measurement gives. It never uses the saved PSFs or aberration vectors for the estimate.
2. For each image: **PSF = IFFT(FFT(image) / FFT(sample))**. Since the image is exactly `sample ⊛ PSF`, this gives the PSF
   back exactly (to ~1e-12, rounding only).
3. Saves `Data/focus_pair_<...>_psf_extracted.npz` (`psf_over`, `psf_under`, `pixel_size`, `source`).
4. Only then, `compare_with_truth()` loads the PSFs that were used and reports `max |extracted − truth| / max truth`, and
   the plot shows the inputs, the extracted PSFs and the true PSFs side by side.

**Why the drop is centred on a pixel.** The image is 128 × 128 px and the drop centre is the centre of pixel 64. If it
were centred between two pixels, the FFT of the symmetric sample would be exactly zero on the Nyquist row and column,
and I / S would be undefined there. Centred on a pixel, the FFT of the sample has no zeros (any image size works).
`extract_psf` stops with an error if it finds exact zeros.

## Assumptions

### Droplet (sample)

1. **The liquid is at rest.** No flow, so viscosity plays no role and the surface obeys the Young–Laplace equation.
2. **Gravity is neglected.** The Bond number (R/l_c)² is 10⁻¹² to 10⁻⁶ for 20 nm–2 µm drops (l_c ≈ 2 mm), so the mean
   curvature is constant and the shape is an exact **spherical cap**.
3. **The substrate is flat, smooth, rigid and chemically uniform.** There is a single contact angle θ (Young's angle), so
   the drop is axisymmetric. There is no contact-angle hysteresis and no pinning.
4. **Nanoscale corrections are neglected:** line tension, disjoining pressure (thin-film forces) and the size dependence of
   surface tension (Tolman length). These only matter below about 10–20 nm.
5. **The drop does not evaporate.** The liquid is assumed to have a negligible vapour pressure in vacuum (e.g. an ionic
   liquid or vacuum oil), so the drop does not change during the scan.
6. **The beam does not change the sample.** No heating, charging, deformation, contamination or beam damage.
7. **The surface is a sharp interface.** It has no thickness.
8. **The sample does not move.** No drift or vibration during the scan.

### Probe (electron optics)

9. **The probe comes from PSF_from_Image's wave-optical model** (`generate_psf_dataset_NEW.py`), with the same aberration
   function (Zernike-balanced B2 and C3, 1/n prefactors) and the same 10-number vector
   `[C1, A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i]`.
10. **The source is a fully coherent, monochromatic point source.** There is no finite source size (`d50geo`), no
    chromatic aberration (Cc, energy spread), and no vibration or stray fields.
11. **The aperture is circular and hard-edged**, with half opening angle α. The wavelength is relativistic.
12. **One PSF for the whole sample.** The whole drop is imaged with the probe at defocus C1, as if it were flat. In
    reality the top of the drop is a few 100 nm closer to the lens and sees slightly different defocus; against µm-scale
    defocus this is a small effect, and leaving it out makes the image exactly `sample ⊛ PSF`.
13. **C1 > 0 is labelled overfocus and C1 < 0 underfocus** (the usual convention). If `PSF_from_Image` uses the opposite
    convention, only the two labels swap; the saved vectors stay correct.
14. **The PSF is used as the convolution kernel as generated.** A scanning probe strictly gives a correlation, which is a
    convolution with the probe rotated by 180°. Here the generated PSF array is used directly as the kernel, which is the
    same as assuming the PSF orientation of `PSF_from_Image`'s FFT convention. It only matters for aberrations without
    inversion symmetry (B2, A2), and the extracted PSF is always in the same orientation as the saved one.
15. **The PSF window is truncated** where it still contains at least 98% of the intensity (a warning is printed
    otherwise). The saved PSF is the truncated one, so extraction is still exact.

### Signal and detector

16. **Only SE1 electrons make the signal.** Secondary electrons are produced where the probe enters. The yield follows
    the secant law, δ ∝ 1/cos(tilt), capped at 80° tilt where real yields saturate.
17. **Not included:** SE2 and SE3 (secondary electrons made by backscattered electrons, a broad, nearly flat background
    at 30 kV for nm-sized features), the backscattered-electron signal itself, and the extra edge brightening from the SE
    escape depth (about 1–10 nm) beyond what the secant law gives.
18. **In-lens detector (default):** collects SEs from all directions equally, which gives symmetric contrast.
19. **Everhart–Thornley detector (`Detector(kind="etd")`):** a simple collection factor 1 + s·(n·d), normalised so a flat
    substrate gives 1. Here n is the surface normal, d the direction to the detector (azimuth, 30° elevation) and s = 0.6
    the strength. SEs blocked by the drop on their way to the detector (shadowing) are not modelled.
20. **Material contrast is one constant ratio** of the liquid's SE yield to the substrate's (default 1). The flat
    substrate has signal 1.
21. **No noise.** The detector is linear, with no saturation, no gamma and no shot, detector or scan noise.

### Pixels and image

22. **A pixel records the mean signal over its area.** The sample is averaged over each pixel (4 × 4 supersampling) and
    the probe is summed over each pixel, like the binned PSFs of the CNN training data. An odd number of fine PSF pixels
    per image pixel keeps the probe centred.
23. **Pixels are square**, in a square field of view of 128 × 128 px, by default 1.5 × the widest drop diameter
    (e.g. 5.9 nm pixels for the default 500 nm, 70° drop).
24. **The image wraps around at the edges** (periodic convolution with FFTs). The substrate is flat there, so this
    changes nothing visible as long as the PSF is smaller than the margin around the drop.
25. **The scan is ideal:** no distortion, line-time effects, drift or hysteresis.

## Validation (`validate.py`)

- Spherical cap: a hemisphere has height R and volume 2/3·πR³, slice radii are exact, and the Bond number is negligible.
- The probe is identical to `PSF_from_Image`'s `PSFGenerator` (difference 0) and keeps its total intensity when binned.
- A large defocus gives the geometric disk of radius C1·α (rms radius within 0.01% of C1·α/√2), centred on a pixel.
- With no aberrations the image equals the sample to within 0.5% (the remaining blur is diffraction), and convolving
  with a centred delta changes nothing.
- **PSF = I / S gives back the PSF that made the image to ~1e-12**, for asymmetric probes (coma, 3-fold astigmatism)
  on a flat (70°) and an overhanging (130°) drop.
