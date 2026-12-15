
#%%
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import tqdm
from pathlib import Path
import os
import cv2

#In order t consider the PSF function packages:
Base_Directory=Path(__file__).resolve().parent.parent #gets the git root to access other folders
sys.path.insert(1, f'{Base_Directory}/PSF_from_Image')
import generate_psf_dataset_NEW as psf_gen #Same generator that made the dataset: channels C1 = +5 um and -5 um, labels = c / (high - low)



"""
The main purpose of this file is to generate functions for the CNN python files, making the code easier to read.
"""


def resize(psf,out_size):
    "This function is to take a PSF of a given size at a given pixel size and downsample it to the required size of the CNN"
    "Make sure that the input is a pytorch tensor and of size (1,2,in_size,in_size)"
    
    #Decouple the channels (undder and over focused)
    channel_0=psf[0,0].numpy()
    channel_1=psf[0,1].numpy()

    #Resizing the psf under and over to the right output size (out_size x out_size)
    
    channel_0=cv2.resize(channel_0,dsize=(out_size,out_size),interpolation=cv2.INTER_LINEAR)
    channel_1=cv2.resize(channel_1,dsize=(out_size,out_size),interpolation=cv2.INTER_LINEAR)


    return torch.Tensor([[channel_0,channel_1]])


#Misc definitions for generating PSF

def load_dataset(file_name):
    """Loads a dataset made by generate_psf_dataset_NEW.py and checks it has the 2 channels and the c / (high - low) labels this CNN expects."""
    dataset=np.load(f'{data_folder}/{file_name}')
    return dataset

def make_cnn_input(aber,image_size):
    """Aberration coefficients [A1r, ..., A3i] [m] -> unstandardised CNN input (1, n_in_channels, image_size, image_size) float32 tensor,
    made exactly like the dataset images (same generator, same defocus channels, same crop and binning)."""
    aber=np.asarray(aber,dtype=float)
    outside=(aber<psf_gen.aberration_bounds[:,0])|(aber>psf_gen.aberration_bounds[:,1])
    if outside.any():
        print(f"Warning: {[l for l,o in zip(psf_gen.aberration_labels,outside) if o]} outside the training bounds, the CNN never saw such PSFs")
    vectors=psf_gen.sets_from_shared(aber[None,:])[0] #(n_in_channels, 10): one full vector per defocus channel
    generator=psf_gen.PSFGenerator(psf_gen.V,20e-3,150e-12,3072,1152)
    images=np.stack([psf_gen.bin_image(generator(v),image_size) for v in vectors]).astype(np.float32)
    return torch.from_numpy(images[None])

def labels_to_meters(labels,ranges):
    """Network output / labels -> coefficients [m]: labels * (high - low), the inverse of the generator's labels = c / (high - low)."""
    return labels*(ranges[:,1]-ranges[:,0])




if __name__ == "__main__":

    a1r = 0e-6;      a1i = 0e-6;            # astigmatism            (e-8)
    b2r = 0e-6;      b2i = 0e-6;            # coma                   (e-6)
    a2r = 0e-6;  a2i = 0e-6;          # 3-fold astigmatism     (e-6)
    c3  = 0e-3                        # spherical aberration   (e-3)
    a3r = 0e-6;      a3i = 0e-6;      # 4-fold astigmatism     (e-4)

    validation_analysis_vector=np.array([a1r, a1i, b2r, b2i, a2r, a2i, c3, a3r, a3i]) #Same structure as the PSF analysis


    input=make_cnn_input(validation_analysis_vector,128)
    input=resize(input,128)
    plt.subplot(121)
    plt.imshow(input[0,0])
    plt.subplot(122)
    plt.imshow(input[0,1])
    plt.show()