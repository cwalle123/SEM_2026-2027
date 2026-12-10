# Pipeline V1

The whole process in one place: SEM images → PSF → CNN (iteration 6) → aberration vector, shown in a web page.

```
python Pipeline/V1/main.py
```

This starts a small server on your own computer (`http://127.0.0.1:8765/`, nothing leaves the computer) and opens the page.
Stop it with Ctrl+C. Opening `index.html` directly does not work: the page needs the server to run the Python code.

## What the page does

| You upload | What happens |
|---|---|
| nothing | The droplet set on the page (default 1 µm, 70°) is imaged with the aberration vector set on the page, then analysed. |
| the sample | Your sample is imaged with the aberration vector set on the page, then analysed. |
| sample + overfocus + underfocus | Your two SEM images are analysed. There is no true vector to compare with. |

Overfocus and underfocus images without a sample are refused, because PSF = I / S divides by the sample.

The steps, all with the existing code of the repository:

1. **Sample**: uploaded, or the droplet of `PSF_From_Real_Image/sample.py` (`sem_image.make_sample`).
2. **SEM images**: uploaded, or `sem_image.image_of_sample`: image = sample ⊛ PSF for C1 = +5 µm and −5 µm.
3. **PSF = I / S** (`Extract_PSF.extract_psf`) for each image, then the central 128 × 128 pixels (`sem_image.crop_psf`), scaled to sum 1.
4. **CNN**: both PSFs, divided by `images_std` of the training set, go into `CNN_iteration_6_v1_9`. The output labels × (high − low) of the training bounds give the coefficients in metres.
5. **Check**: the PSFs that the *predicted* vector gives (on the training grid) are compared with the PSFs that went into the CNN. This works for measured images too, where the true vector is unknown.

Files: `main.py` is the server, `pipeline.py` is the computation (`run()` can also be called from Python without the page), and `index.html` is the page.

## Saved samples (`Samples/`)

Every simulated run (no SEM images uploaded) saves its sample and both SEM images in `Samples/`, one folder per sample. They can be uploaded again later as sample + overfocus + underfocus.

```
Samples/
  droplet_d=1000nm_angle=70deg/                       droplet made on the page (diameter, contact angle)
    sample.npy, sample.json                           the sample and where it came from
    A1r=200nm_A1i=-100nm_..._A3i=-30um__over_C1=+5um.npy
    A1r=200nm_A1i=-100nm_..._A3i=-30um__under_C1=-5um.npy
    A1r=200nm_A1i=-100nm_..._A3i=-30um.json           the exact vector [m]
    images/                                           the same sample and SEM images as 16-bit PNG
      sample.png
      A1r=200nm_A1i=-100nm_..._A3i=-30um__over_C1=+5um.png
      A1r=200nm_A1i=-100nm_..._A3i=-30um__under_C1=-5um.png
  uploaded_<file name>_<hash>/                        a sample you uploaded (hash of its pixels)
```

- The file names give each non-zero coefficient in nm (A1), µm (B2, A2, A3) or mm (C3), rounded to 4 significant digits. A vector of all zeros is called `no_aberrations`. The `.json` next to the images holds the exact values.
- Running the same sample and vector again overwrites the same files. A new vector adds two images to the sample's folder.
- The files are `.npy` (float64, about 8 MB per 1024 × 1024 image), because plain I / S needs the full precision (see below). `.gitignore` keeps them out of git.
- `images/` holds the same three as 16-bit greyscale PNG, to look at in any image viewer. All PNGs of one sample share one grey scale: 0 stays 0 and the brightest sample pixel is 65535 (`png_full_scale` in `sample.json`), so they can be compared with each other and uploaded with no offset between them. A sample uploaded as `images/sample.png` is recognised and keeps its folder.
- **To analyse them again, upload the `.npy` files, not the PNGs.** The 16-bit rounding is enough to break plain I / S (see "Bit depth" below). Tested on the 800 nm, 60° droplet with the example vector: the `.npy` files give at most 2.7% error (of the training range) per coefficient, the PNGs give 3% to 100%.
- Row 0 of the array is the top row of the PNG (how the page reads uploads back). The page draws row 0 at the bottom, so an image viewer shows the PNGs upside down compared with the page.

## Assumptions and things to consider

### The images
- **Pixel size is 2.7 nm.** This is the pixel of the CNN training PSFs (150 pm × 18 binning, read from `generate_psf_dataset_NEW.py`). The page cannot check it. With another pixel size, the PSF has the wrong scale and the CNN gives a wrong answer without warning. Real SEM images must be taken at this pixel size, or resampled to it first.
- **Square, all three the same size, at least 128 px.** The simulated images are 1024 × 1024, a typical SEM frame (2.76 µm wide).
- **The sample must be exactly what the SEM images show**: the same field of view, aligned to the pixel. Any shift or rotation between the sample and the images moves or smears the recovered PSF.
- **Bit depth and noise matter a lot.** Plain I / S divides by the spectrum of the sample. Where that spectrum is small, rounding and noise are blown up. Measured on the default droplet, with all three images on one shared grey scale: 16-bit gives 3.9% mean error (of the training range), 12-bit gives 30%, and 8-bit fails completely. Use `.npy` or 16-bit `.tif`/`.png`. Never use 8-bit or `.jpg`.
- **The same grey scale for all three images.** An offset (dark level) or a different gain between the sample and the images changes I / S. The PSF is scaled to sum 1 afterwards, so one overall gain drops out, but an offset does not.
- **Colour images are averaged to grey.**
- **Periodic edges.** The simulation and I / S both use FFTs, so the image wraps around at the edges. Real images do not wrap, so a bright feature at the edge of a real image adds artefacts. Keep the droplet away from the edges and the background even.

### The physics
- **One convolution.** The image is modelled as sample ⊛ PSF with one PSF for the whole field. This assumes no field-dependent aberrations, no charging, no drift during the scan, and that the SE signal is linear in the probe intensity.
- **The sample model** (`sample.py`, `sem_image.se_signal`) is a spherical-cap droplet seen from straight above. It uses the secant law for the SE yield and an in-lens detector by default. Edge effects, SE escape depth, backscatter and shadowing are not modelled.
- **Microscope:** 30 kV and a half opening angle of 20 mrad, the same as the training data. No chromatic aberration (Cc), no source size, and no noise in the simulated images.
- **Defocus is ±5 µm** (`defocus_values` in `generate_psf_dataset_NEW.py`). Channel 1 of the CNN is C1 = +5 µm (called overfocus here) and channel 2 is C1 = −5 µm. If the microscope uses the opposite sign convention, swap the two uploads.
- **The PSF window is 345.6 nm** (128 × 2.7 nm), the same as in training. Anything of the probe outside it is cut off. A warning appears if more than 2% falls outside.

### The CNN
- **Model:** `ConvolutionalNeural_Net_Iter.6/Trained_Models/CNN_iteration_6_v1_9` (best validation loss 4.2e-4 after 5400 epochs). The CNN scripts start training as soon as they are imported, so `pipeline.load_cnn` rebuilds the network from the saved weights with the layout every iteration uses. It takes the activation (LeakyReLU for iteration 6) from that iteration's script. To use another model, change `model_folder` in `pipeline.py`.
- **The weights are not in git.** `.gitignore` excludes `Trained_Models/**/*.pth`, and the file is 131 MB, which is over GitHub's 100 MB limit. Everyone who runs the pipeline needs the model folder locally.
- **Training range:** the CNN only saw vectors inside `aberration_bounds` (for example C3 between 0.5 and 5 mm, A1 within ±1 µm). Outside them the prediction means nothing, and the page warns when the vector you set is outside. For measured images there is no such check: a value predicted near a bound is suspect.
- **9 coefficients:** A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i. C1 is not predicted, because the defocus channels set it.
- **The PSF matches the training PSFs exactly, offset included.** At 2.7 nm the probe is made on the training grid itself, so the probe centre sits 0.47 px (1.3 nm) below and left of the centre of pixel 64, like in the training PSFs. `PSF_From_Real_Image/validate.py` checks that the 128 × 128 PSF is identical to the training PSF, and that I / S gives it back to 4e-11.

### Speed
- The first run after starting the server sets up the PSF generator (a 3072 × 3072 grid), which takes about 30 s. Later runs take a few seconds.
- One run at a time: the server handles requests one after the other.

## Ideas for V2
- Wiener or Tikhonov regularised deconvolution instead of plain I / S, so that noisy and 8 to 12-bit images work.
- Resample uploaded images from their own pixel size (read from the TIFF metadata) to 2.7 nm.
- Register the sample to the images (shift and rotation) before I / S.
- Simulate shot noise in the images, to test how robust the pipeline is.
