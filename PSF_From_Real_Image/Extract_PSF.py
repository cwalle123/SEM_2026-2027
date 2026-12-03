import numpy as np
from PIL import Image

s = np.array(Image.open("reference.tif"), dtype=float)
i = np.array(Image.open("measured_sem.tif"), dtype=float)

S = np.fft.fft2(s)
I = np.fft.fft2(i)

power = np.abs(S)**2
H = I * np.conj(S) / (power + 1e-4 * power.max())

psf = np.fft.fftshift(np.fft.ifft2(H).real)
psf /= psf.sum()

Image.fromarray(psf.astype("float32")).save("psf.tif")