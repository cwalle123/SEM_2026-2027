# figures

Images for `../replicate_noah.py` (Noah's method). Any of `.tif .tiff .png .jpg .bmp .npy`.

| Files                                                  | What `replicate_noah.py` does                                                                        |
|--------------------------------------------------------|------------------------------------------------------------------------------------------------------|
| `<name>_focus.tif` + `<name>_over.tif` + `<name>_under.tif` | Real through-focus series: the overfocus and underfocus PSFs are extracted from them (report Eq. 9) |
| `<name>_focus.tif` alone, or any image without a suffix | Focused image only: the overfocus and underfocus images are simulated from it with Noah's OTFs, no noise |
| `<name>.json` (optional)                                | `{"pixel_size_m": 2.7e-9, "defocus_m": 5e-6, "voltage_V": 30000, "alpha_rad": 0.02, "vector_m": [9 coefficients]}` |

`pixel_size_m` is the size of one image pixel (default 2.7 nm, the CNN pixel). `vector_m` is the true vector
`[A1r, A1i, B2r, B2i, A2r, A2i, C3, A3r, A3i]` in metres, if known (for a simulated set it is the vector that is simulated).

Run `python replicate_noah.py --figures` for the image sets here; results go to `output/`: `<name>_noah.npz` and `<name>_noah.png`.

Without options, `python replicate_noah.py` takes ONE random aberration vector, applies it to the droplet sample of
`PSF_From_Real_Image/sample.py` (focused, overfocus and underfocus images), computes the PSFs from those images like Noah does,
runs the CNN, and shows the true and predicted coefficients and the error per coefficient as in `Pipeline/V1/main.py`
(`output/vector_seed<n>.png` and `.npz`; repeat a vector with `--seed <n>`). `--evaluate N` does this for N vectors
(`output/evaluation.npz` and `.png`).

## TODO

- Tomorrow: run the image-based evaluation (`python replicate_noah.py --evaluate 50`): random aberration vectors are applied to
  a sample (focused, overfocus and underfocus images), the PSFs are computed from the images like Noah does (Eq. 9), and those
  PSFs go into the CNN. Look at how well it predicts; if C3 / A3 are poor, train the CNN on PSFs made this way.
- The real overfocus / underfocus images may not be at C1 = +5 / −5 µm, the only defocus the CNN was trained on. Other
  values will bias the prediction. Fix later (a CNN trained at the measured defocus, or the defocus as an input).
- Real images are noisy. Before using them: add noise to the simulation and turn Noah's noise protection back on
  (`clean = False` in `replicate_noah.py`, or tune the Wiener constant).
