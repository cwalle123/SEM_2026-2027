# Pipeline V1

One web page that runs the whole pipeline: **sample → PSF → SEM images → PSF = I / S → CNN (iteration 6) → aberration vector**,
and compares the prediction with the true vector. Press **Tutorial** (top right of the page) for a walkthrough.

## What you need on your computer

The repository folder with at least these files (paths from the repository root):

```
Pipeline/V1/main.py                                                                             the pipeline + local server
Pipeline/V1/index.html                                                                          the page
PSF_From_Real_Image/sem_image.py                                                                sample, PSF and SEM images
PSF_From_Real_Image/sample.py                                                                   the droplet
PSF_From_Real_Image/Extract_PSF.py                                                              PSF = I / S
PSF_from_Image/generate_psf_dataset_NEW.py                                                      probe generator, labels, training bounds, defocus channels
ConvolutionalNeural_Net_Iter.6/CNN_iteration_6_Through_Focus.py                                 the CNN
ConvolutionalNeural_Net_Iter.6/Trained_Models/CNN_iteration_6_v1_9/CNN_iteration_6_v1_9.pth     the trained weights (131 MB)
ConvolutionalNeural_Net_Iter.6/Trained_Models/CNN_iteration_6_v1_9/model_data.npz               images_std and training bounds
```

The last two are **not in git** (too large for GitHub): get them from the project OneDrive folder and put them in that folder.
Everything else comes with `git clone`. `Samples/` is created by the first run (it is in `.gitignore`).

Python 3 (used with 3.12 and 3.13) with:

```
pip install numpy scipy matplotlib pillow torch tqdm
```

## Run

```
python Pipeline/V1/main.py
```

The page opens at `http://127.0.0.1:8765/` (this computer only). Stop it with Ctrl+C.

## Where every number comes from

`main.py` calculates nothing new for steps 1–6: it calls the repository code.

| Step                           | Calculated by                                                                                                                         |
|--------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| 1. Sample (droplet)            | `PSF_From_Real_Image/sample.py` (`Droplet`) + `sem_image.make_sample`                                                                 |
| 2. Example vector              | `validation_analysis_vector` in `CNN_iteration_6_Through_Focus.py`                                                                    |
| 2. Random vector               | `sem_image.random_aberrations`: uniform in `aberration_bounds` of `generate_psf_dataset_NEW.py`, like the training data               |
| 3. True PSF and SEM images     | `sem_image.image_of_sample`: probe from `generate_psf_dataset_NEW.PSFGenerator`, C1 = ±5 µm (`defocus_values`), image = sample ⊛ PSF |
| 4. PSF = I / S                 | `Extract_PSF.extract_psf`, central 128 × 128 px with `sem_image.crop_psf`                                                             |
| 5. CNN prediction              | `CNN` + `labels_to_meters` of `CNN_iteration_6_Through_Focus.py`; input = PSFs ÷ `images_std` (`model_data.npz`)                      |
| 6. PSF of the predicted vector | `make_cnn_input` of `CNN_iteration_6_Through_Focus.py`                                                                                |

Only the comparison numbers are computed in `main.py` / `index.html`:

- **Aberration vector chart**: each coefficient c [m] ÷ (high − low) of its `aberration_bounds`. This is the CNN's own label
  scale: the generator makes labels = c / (high − low), and `labels_to_meters` multiplies by (high − low) to go back. So the CNN
  bar is the raw network output and the true bar is the training label of the true vector.
- **Relative error chart and tiles**: (CNN − true) / true × 100 per coefficient, in metres, exactly as the CNN scripts do
  (`(out-ref)/ref*100` in `singleanalysis`). It is undefined where the true coefficient is 0: those show "n/a" and are left out
  of the mean and largest error. Colours: green < 5%, orange < 20%, red above.
- **PSF recovery** tile: ‖I/S PSF − true PSF‖ / ‖true PSF‖ (relative RMS difference, worst channel).
- **Difference maps**: pixel-by-pixel difference of two PSFs, in % of that channel's PSF peak.

## Uploading files

- **Sample**: square greyscale image, 2.7 nm per pixel. Use `.tif` (32-bit) or `.npy`; 16-bit PNGs lose too much precision for I / S.
- **Overfocus + underfocus pair**: always together with the sample they show (the droplet or an uploaded sample), because
  I / S divides by it. The true vector is read from the file names, as saved by the page:
  `A1r=200nm_A1i=0nm_B2r=2um_B2i=0um_A2r=3um_A2i=1um_C3=3mm_A3r=200um_A3i=0um__over_C1=+5um.tif` (and `__under_C1=-5um`).
  Saved TIFFs also hold the exact vector and their droplet inside.
- The files are checked: swapped, identical or mismatched files are refused; images that do not match the sample with their
  vector (more than 0.1% off), PNG rounding and values outside the training range give a warning. Images without a vector in
  their names still run, without a true vector to compare.

## Saved runs

```
Samples/<sample>/<vector>/      e.g. Samples/droplet_d=1000nm_angle=70deg/A1r=200nm_..._A3i=0um/
  sample.tif / .png
  <vector>__over_C1=+5um.tif / .png
  <vector>__under_C1=-5um.tif / .png
  vector.json                   exact true vector, CNN prediction, seed, settings
```

`.tif` = exact values (upload these again), `.png` = for viewing. `Samples/` folders are not uploaded to git (`.gitignore`).

## Good to know

- Pixel size is fixed at 2.7 nm, the pixel of the CNN training PSFs.
- The simulated images have no noise yet, so I / S recovers the PSF almost exactly (~1e-9 %); the PSF recovery tile and the
  I / S − True map will show the effect once noise is added.
- The CNN only saw vectors inside `aberration_bounds`; outside that range the page warns.
- `CNN_iteration_6_Through_Focus.py` trains/evaluates when run, so `main.py` loads only the part above the line
  `###Creation of the CNN object instance`. If that line is renamed, update `cnn_script_marker` in `main.py`.
