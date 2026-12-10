# Handoff brief for the next Claude chat

Hi Claude. I'm moving work over from a Claude Code session. Please read this whole brief first, then read my repository before you do anything.

## Repository

GitHub: https://github.com/cwalle123/SEM_2026-2027 (branch: main, latest commit "Add Pipeline V1: SEM images to PSF to CNN aberration vector, with a web page")

Please read the whole repository so you are up to date, especially:

- `Pipeline/V1/` (`main.py`, `pipeline.py`, `index.html`, `README.md`): the current focus
- `PSF_From_Real_Image/` (`sem_image.py`, `sample.py`, `Extract_PSF.py`, `validate.py`, `README.md`)
- `PSF_from_Image/generate_psf_dataset_NEW.py` (labels, bounds and defocus values of the training data)
- `ConvolutionalNeural_Net_Iter.6/` (the CNN the pipeline uses)
- The top-level `README.md` and the READMEs of the other CNN iterations, for context

## What the project does

It is a SEM aberration pipeline. SEM images go to a PSF (PSF = I / S, plain Fourier division of the image by the sample), and the PSF goes into a CNN (iteration 6, `CNN_iteration_6_v1_9`). The CNN outputs an aberration vector of 9 coefficients: A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i. C1 is not predicted, because the two CNN channels are fixed defocus values: C1 = +5 um ("overfocus") and C1 = -5 um ("underfocus"). The pixel size is 2.7 nm, the images are 1024 x 1024, and the PSF crop is 128 x 128.

`Pipeline/V1/main.py` runs a local server (127.0.0.1:8765) that serves `index.html`. On that page you either upload a sample plus overfocus and underfocus SEM images, or you upload nothing (or only a sample) and the images are simulated from a droplet or the sample with an aberration vector set on the page. The page shows the sample and images, the PSFs, the predicted versus true vector, and a check of the PSF that the prediction gives.

The trained weights (`.pth`, 131 MB) are not in git, so you cannot run the CNN yourself. The saved sample files (`Pipeline/V1/Samples/`) are not in git either.

## What was done in the last session

1. Saving simulated runs already existed. `Pipeline/V1/Samples/<sample folder>/` holds `sample.npy`, `sample.json`, `<vector>__over_C1=+5um.npy`, `<vector>__under_C1=-5um.npy` and `<vector>.json`. The `<vector>` name lists the non-zero coefficients, for example `A1r=200nm_A1i=-100nm_B2r=2um_..._A3i=-30um`, and the `.json` holds the exact values in metres.
2. New: every simulated run now also writes an `images/` subfolder in the sample folder. It holds `sample.png`, `<vector>__over_C1=+5um.png` and `<vector>__under_C1=-5um.png`, all 16-bit greyscale PNGs.
   - The code is `save_png()` and the updated `save_simulation()` in `Pipeline/V1/pipeline.py`. `images_subfolder = "images"` is a setting at the top of the file.
   - All PNGs of one sample share one grey scale: 0 maps to 0, and the brightest sample pixel maps to 65535. The scale is stored as `"png_full_scale"` in `sample.json`. There is no offset between the three images.
   - Row 0 of the array is the top row of the PNG, which is how `load_image()` reads it back. The page draws row 0 at the bottom, so a normal image viewer shows the PNGs upside down compared with the page.
   - `sample_folder_name()` now also recognises an uploaded `images/sample.png` and puts the run in that sample's existing folder.
   - The "Saved" box on the page lists the PNGs too, and `README.md` (section "Saved samples") documents all of this.
3. Test result, which is the important finding. I ran the 800 nm, 60 degree droplet with the example vector, then uploaded the saved files back:
   - The `.npy` files gave at most 2.7% error (of the training range) per coefficient.
   - The PNGs gave 3% to 100% error per coefficient, so they are effectively unusable for predictions.

   The cause is that the 16-bit rounding breaks plain I / S: dividing by the sample spectrum blows up the rounding error where that spectrum is small. The sample's background is about 1.0 and its maximum about 1.98, so using an offset to fill the full 16-bit range would only gain about 2x in precision, which is not enough. For now, the README and the page tell the user to re-upload the `.npy` files and to use the PNGs only for viewing.
4. Open item: `.gitignore` ignores `Pipeline/V1/Samples/**/*.npy`, but not the new PNGs and JSONs, which are not committed yet.

## Next tasks

A. Make the saved overfocus and underfocus PNGs usable for predictions, together with their aberration vector.
   - Let me pick or upload an overfocus/underfocus PNG pair, plus the sample. The true aberration vector should be read automatically from the file name or from the matching `<vector>.json`, and the page should show predicted versus true, as it does for simulated runs.
   - Make the predictions from the PNGs accurate. Options to weigh: Wiener or Tikhonov regularised deconvolution instead of plain I / S (already listed under "Ideas for V2" in the README), a better scaling or offset for the PNGs, or another lossless format (for example 32-bit float TIFF) next to the PNGs. Please measure the error before and after, the same way as in the test above.

B. Update the visuals of the UI (`Pipeline/V1/index.html`).

Before you start on A or B, ask me your questions, at most 3 for each task, about anything that changes what you build: for example which approach for A, and the layout, style and what to show for B. Propose a sensible default for each question so I can just say yes.
