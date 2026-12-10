# Welcome to the SEM Minor Project Github repo!

### Aim of the project

This project forms part of the final research project for the TUDelft Modern Physics minor and aims to improve characterisation of Scanning Electron Microscopes (SEM)
electron probes, allowing for quick diagonis and correction of possible beams aberrations.

In order to do so, a multi-layer Convolutional Neural Network is being developed to map the an extracted PSF to the corresponding coefficients that form it. This CNN is trained using an unsupervised
approach simulating PSFs with known coefficients and training from them.


### Structure
Along this repo, all relevamt code used along this project can be found, except model weight files and datasets used for training. For the latter please refer to [OneDrive Folder](https://tud365-my.sharepoint.com/:f:/g/personal/arullnomen_tudelft_nl/IgCeLh5jOxKuS4HSe7DwHuo6Abz4-paZ-FubhwkNigEaueM?e=GeKWTv).

### Quick start: the full pipeline

`Pipeline/V1` runs the whole chain (sample → PSF → SEM images → PSF = I / S → CNN iteration 6 → aberration vector) on one web page:

```
pip install numpy scipy matplotlib pillow torch tqdm
python Pipeline/V1/main.py
```

It needs the CNN weights in `ConvolutionalNeural_Net_Iter.6/Trained_Models/CNN_iteration_6_v1_9/` (from the OneDrive folder above). See `Pipeline/V1/README.md`.
