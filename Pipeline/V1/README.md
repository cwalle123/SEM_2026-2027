# Pipeline V1: sample → PSF → SEM images → PSF = I / S → CNN → aberration vector

One page that runs the whole chain of this repository and shows every step. Only existing code of the repository does the
work; `main.py` glues it together and serves the page.

## Run it

```
pip install numpy scipy matplotlib pillow torch tqdm
python Pipeline/V1/main.py
```

A browser tab opens at `http://127.0.0.1:8765/` (the server only listens on this computer). Stop it with Ctrl+C.
The first run takes about 15–25 s (the PSF generator is set up once); later runs about 10 s. No GPU is needed.

The CNN weights must be in `ConvolutionalNeural_Net_Iter.6/Trained_Models/CNN_iteration_6_v1_9/`:
`CNN_iteration_6_v1_9.pth` (131 MB) and `model_data.npz`. They are not in git (`.gitignore`, and the `.pth` is over GitHub's
100 MB limit); get them from the project OneDrive folder (see the top-level README).

## Files

```
Pipeline/V1/
  main.py       the pipeline (calls the repository code) and the local web server
  index.html    the page
  Samples/      every run saves its sample and SEM images here (see below)
```

## What happens

| Step | What | Repository code |
|---|---|---|
| 1. Sample | A droplet (base diameter, contact angle), or an uploaded image | `PSF_From_Real_Image/sample.py` (`Droplet`), `sem_image.make_sample` |
| 2. Aberration vector | **Example**: `validation_analysis_vector` of the CNN script. **Random**: drawn exactly like the training data (uniform in `aberration_bounds`) | `CNN_iteration_6_Through_Focus.py`, `sem_image.random_aberrations` |
| 3. PSF + SEM images | PSF of the vector at C1 = +5 µm (overfocus) and −5 µm (underfocus); image = sample ⊛ PSF | `sem_image.image_of_sample` |
| 4. PSF = I / S | Each image divided by the sample in the Fourier domain, central 128 × 128 px | `Extract_PSF.extract_psf`, `sem_image.crop_psf` |
| 5. CNN | Both PSFs ÷ `images_std` of the training set → `CNN_iteration_6_v1_9` → coefficients in metres | `CNN`, `labels_to_meters` of `CNN_iteration_6_Through_Focus.py` |
| 6. Check | Predicted vs true coefficients; the PSFs of the predicted vector vs the extracted PSFs | `make_cnn_input` of the CNN script |

## The page

- **Left (Setup):** pick the sample (Droplet or Upload image) and the aberration vector (Example or Random, "Draw again" for a new
  random one), then **Run pipeline**.
- **Middle:** one step at a time; flip with the arrows, the ← → keys or the tabs: 1 Sample · 2 True PSF · 3 SEM images ·
  4 PSF = I / S · 5 CNN check. Over- and underfocus are shown side by side. All PSF steps share one colour scale per channel.
- **Right:** every coefficient on a bar that spans its training range, the true value (ring) and the prediction (dot), with the
  error as % of the training range (green < 2%, orange < 5%, red above). Plus the mean and largest error and the run time.

Everything fits on one screen, no scrolling.

## Saved samples (`Samples/`)

```
Samples/
  droplet_d=1000nm_angle=70deg/                     a droplet made on the page
    sample.tif, sample.png
    A1r=200nm_..._A3i=0um__over_C1=+5um.tif / .png  overfocus SEM image of that vector
    A1r=200nm_..._A3i=0um__under_C1=-5um.tif / .png underfocus SEM image
    A1r=200nm_..._A3i=0um.json                      exact true vector, the CNN prediction, the seed (random vectors), settings
  uploaded_<file name>/                             a sample you uploaded
```

- `.tif` is 32-bit float: the exact values, to load again (upload `sample.tif` as a sample and it goes back into its own folder).
- `.png` is 16-bit, to look at: one grey scale per sample, 0 → 0 and the brightest sample pixel → 65535.
- Row 0 of the array is the top row of the files; the page draws row 0 at the bottom (like the plots in the repository).
- The file names are rounded to 4 digits; the `.json` holds the exact values. Running the same sample and vector again overwrites them.

## Assumptions

- **Pixel size 2.7 nm**, the pixel of the CNN training PSFs. An uploaded sample is taken to have this pixel size; it must be a square
  greyscale image of at least 128 px (colour is averaged to grey). `.tif` or `.npy` keep full precision.
- **Noise-free, one convolution.** The SEM images are sample ⊛ PSF with no noise, so I / S gives the PSF back exactly (difference
  ~1e-11). The prediction therefore does not depend on the sample; the error you see is the CNN's own.
- **Microscope:** 30 kV, 20 mrad half opening angle, ±5 µm defocus, the same as the training data (`generate_psf_dataset_NEW.py`).
- **Training range:** the CNN only saw vectors inside `aberration_bounds`. Errors are largest near the edges of that range.

## The CNN script

`CNN_iteration_6_Through_Focus.py` trains or evaluates as soon as it runs, so `main.py` only loads the part of it above the line
`###Creation of the CNN object instance` (the class and helper functions). If that line is renamed, update `cnn_script_marker`
in `main.py`. The weights were saved on a GPU and are loaded with `map_location="cpu"`.

## Measured (droplet 1 µm, 70°)

| Vector | Mean error | Largest error |
|---|---|---|
| Example (`validation_analysis_vector`) | 0.67% | 1.17% (A3i) |
| Random, 4 draws | 0.98–1.31% | 1.3–10.5% |

Errors are % of the training range per coefficient.
