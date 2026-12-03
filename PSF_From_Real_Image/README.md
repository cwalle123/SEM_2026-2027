# PSF from real image

Getting the PSF of the probe from an SEM image of a known sample.

The simulation part makes a **known sample** (a liquid nanodroplet on a flat substrate) and its **SEM images** in overfocus and underfocus,
made with a random aberrated probe from [`PSF_from_Image`](../PSF_from_Image). Because both the sample and the aberration
vector are known exactly, the result can be used to test methods that determine the PSF from an image.

## Files

| File           | What it does                                                                                                      |
|----------------|-------------------------------------------------------------------------------------------------------------------|
| `sem_image.py` | **Main file.** Random probe (drawn like the CNN training data) → SEM images of the sample in overfocus and underfocus, plotted next to the real sample and saved with the aberration vector. Also holds the image formation (`simulate`) and the probe |
| `sample.py`    | The sample: exact droplet shape (`Droplet`, a spherical cap) and a simple 3-D matplotlib plot (`make_droplet`, `plot_droplet`) |
| `validate.py`  | Numerical checks against exact results                                                                            |
| `Extract_PSF.py` | Estimates the PSF from a reference (sample) image and a measured SEM image by regularised Fourier deconvolution: `H = I·S* / (|S|² + ε)` |
| `Data/`        | Output folder for the saved image pairs                                                                           |

Needs `numpy`, `scipy` and `matplotlib`, the same as `PSF_from_Image`.

## Usage

```
python sem_image.py     # new random probe -> sample, overfocus and underfocus images; saved to Data/ and plotted
python sample.py        # 3-D plot of the droplet
python validate.py      # checks
```

From code:

```python
from sem_image import focus_pair, plot_focus_pair, save_focus_pair

pair = focus_pair(n_coefficients=3)     # random A1r, A1i, C3 within aberration_bounds (7 or 9 for more coefficients)
plot_focus_pair(pair)                   # real sample | overfocus (C1 = +5 um) | underfocus (C1 = -5 um)
save_focus_pair(pair)                   # Data/focus_pair_<date>_<time>_seed<seed>.npz and .json
```

`focus_pair()` options: `shared` (your own 9 coefficients instead of random ones), `seed` (makes the same probe again),
`defocus` (default 5 µm), `base_diameter` (default 500 nm), `contact_angle` (default 70°), and anything `simulate()`
takes (`image_size`, `fov`, `focus_height`, `microscope`, `detector`, `dose`). The defaults are set at the top of
`sample.py` (droplet) and `sem_image.py` (defocus).

- The random coefficients come from `make_aberration_sets` in `PSF_from_Image/generate_psf_dataset.py`, so they follow the
  same bounds and coefficient sets as the CNN training data. The defocus is ±5 µm, the same as the CNN channels.
- **Saved for comparison:** the `.npz` holds `aberration_vectors` (2 × 10: overfocus, underfocus, in metres, order
  `vector_labels`), the 9 `shared` coefficients, the `seed`, the `sample`, `image_over`, `image_under`, the probes at the
  substrate (`psf_over`, `psf_under`), the pixel size and all droplet and microscope settings. The `.json` holds the same
  vectors and settings in readable form. The `.npz` files are git-ignored like the other datasets; the `.json` files are not.
- **Speed:** ±5 µm defocus needs a ~3900² PSF grid. The first pair in a Python session takes ~30 s while `PSFGenerator`
  builds its basis maps. Every next random pair reuses that grid (the window is sized from the worst case of the bounds)
  and takes ~5 s.

## How the image is made

1. **Sample.** The droplet is a spherical cap with base diameter D and contact angle θ. Seen from straight above, every
   pixel shows the topmost surface: the drop, or the substrate around it.
2. **SE signal.** Each point of that surface gives a secondary-electron signal: secant law × detector collection × material.
   The steep rim of the drop is therefore bright, as in real SEM images of particles.
3. **Slices.** The surface is cut into thin horizontal slices. A slice at height z sees the probe with defocus
   `C1_eff = C1 + (z − focus_height)`. All other aberrations are the same for every slice. Slices are only as thin as the
   optics need: the probe changes by less than half a pixel within one slice.
4. **Probe.** The probe of each slice is computed with `PSFGenerator` from `PSF_from_Image/generate_psf_dataset.py`,
   the same code as the CNN training data. It is computed on a fine grid (< λ/2α) and summed over each image pixel.
5. **Scanning.** The image of each slice is that slice's signal correlated with its probe, `I(x0) = Σ S(x) P(x − x0)`.
   The slice images are added up.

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

9. **The probe comes from PSF_from_Image's wave-optical model**, with the same aberration function (Zernike-balanced B2
   and C3, 1/n prefactors) and the same 10-number vector `[C1, A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i]`.
10. **The source is a fully coherent, monochromatic point source.** There is no finite source size (`d50geo`), no
    chromatic aberration (Cc, energy spread), and no vibration or stray fields.
11. **The aperture is circular and hard-edged**, with half opening angle α. The wavelength is relativistic.
12. **Defocus changes with height as `C1_eff = C1 + (z − focus_height)`.** This is the change in focus for a specimen
    plane shifted by z − focus_height along the beam, assuming the propagation phase exp(+ikz) together with the project's
    phase exp(+i·2π/λ·W) and W = ½·C1·θ². If the project's sign convention turns out to be the opposite, set
    `Microscope(defocus_sign=-1)`.
13. **C1 > 0 is labelled overfocus and C1 < 0 underfocus** (the usual convention). If `PSF_from_Image` uses the opposite
    convention, only the two labels swap; the saved vectors stay correct.
14. **Only C1 depends on height.** A3, C3, B2 and the others belong to the lens and do not change measurably for a
    specimen shift of about 1 µm.
15. **The probe is evaluated at the centre of each slice.** Slices are thin enough that the probe changes by less than
    half a pixel inside one (α·Δz ≤ pixel/2).
16. **The probe is used where it first hits the surface.** Electrons are not refracted by the liquid surface, and
    penetration below the surface is part of the signal model, not the probe.
17. **The probe window is truncated** where it still contains at least 98% of the intensity (a warning is printed
    otherwise).
18. **The PSF orientation follows the project's FFT convention.** For aberrations without inversion symmetry (B2, A2)
    the image depends on it, because the image is the sample *correlated* with the probe, which equals convolution with
    the flipped probe.

### Signal and detector

19. **Only SE1 electrons make the signal.** Secondary electrons are produced where the probe enters. The yield follows
    the secant law, δ ∝ 1/cos(tilt), capped at 80° tilt where real yields saturate.
20. **Not included:** SE2 and SE3 (secondary electrons made by backscattered electrons, a broad, nearly flat background
    at 30 kV for nm-sized features), the backscattered-electron signal itself, and the extra edge brightening from the SE
    escape depth (about 1–10 nm) beyond what the secant law gives.
21. **In-lens detector (default):** collects SEs from all directions equally, which gives symmetric contrast.
22. **Everhart–Thornley detector (`Detector(kind="etd")`):** a simple collection factor 1 + s·(n·d), normalised so a flat
    substrate gives 1. Here n is the surface normal, d the direction to the detector (azimuth, 30° elevation) and s = 0.6
    the strength. SEs blocked by the drop on their way to the detector (shadowing) are not modelled.
23. **Material contrast is one constant ratio** of the liquid's SE yield to the substrate's (default 1). The flat
    substrate has signal 1.
24. **The detector is linear**, with no saturation and no gamma. The saved arrays are the raw signal.
25. **Noise is off by default.** With `dose=...` there is only Poisson shot noise on the SE counts, with `dose` counts per
    pixel on the flat substrate. There is no detector, amplifier or scan noise.

### Pixels and image

26. **A pixel records the mean signal over its area.** The sample is averaged over each pixel (4 × 4 supersampling) and
    the probe is summed over each pixel, like the binned PSFs of the CNN training data. An odd number of fine PSF pixels
    per image pixel keeps the probe centred.
27. **Pixels are square**, in a square field of view, by default 1.5 × the widest drop diameter.
28. **The substrate continues outside the field of view** (edge padding), so the image border is not darkened.
29. **The scan is ideal:** no distortion, line-time effects, drift or hysteresis.

## Validation (`validate.py`)

- Spherical cap: a hemisphere has height R and volume 2/3·πR³, slice radii are exact, and the Bond number is negligible.
- The probe is identical to `PSF_from_Image`'s `PSFGenerator` (difference 0) and keeps its total intensity when binned.
- A large defocus gives the geometric disk of radius C1·α (rms radius within 0.01% of C1·α/√2), centred on a pixel.
- With no aberrations the image equals the sample to within about 1% (the remaining blur is diffraction), and the slices
  add up exactly to the full image.
- Each slice gets defocus C1 + its height, and defocus blurs the rim.
