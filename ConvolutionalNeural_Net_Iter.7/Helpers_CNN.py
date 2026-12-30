
#%%
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import tqdm
from pathlib import Path
import os
import cv2
import torchvision.transforms.functional as T
import random


#In order t consider the PSF function packages:
Base_Directory=Path(__file__).resolve().parent.parent #gets the git root to access other folders
sys.path.insert(1, f'{Base_Directory}/PSF_from_Image')
import generate_psf_dataset_NEW as psf_gen #Same generator that made the dataset: channels C1 = +5 um and -5 um, labels = c / (high - low)
from psf_viewer import make_unzoomed_psf


"""
The main purpose of this file is to generate functions for the CNN python files, making the code easier to read.
"""


def resize(psf,out_size):

    """Numpy array (in,in) --> (out_size,out_size) Tensor, aliasing is used
    Make sure that the input is a pytorch tensor and of size (2,in_size,in_size)"""
    
    #Decouple the channels (undder and over focused)
    channel_0=psf[0]
    channel_1=psf[1]

    #Transform to pytroch here
    w0=len(channel_0)
    w1=len(channel_1)

    channel_0=torch.from_numpy(channel_0).resize(1,w0,w0)
    channel_1=torch.from_numpy(channel_1).resize(1,w1,w1)

    #Resizing the psf under and over to the right output size (out_size x out_size)

    #channel_0=cv2.resize(channel_0,dsize=(out_size,out_size),interpolation=cv2.INTER_LINEAR)
    #channel_1=cv2.resize(channel_1,dsize=(out_size,out_size),interpolation=cv2.INTER_LINEAR)

    #Uses antialiasing... better for the model when downscaling, I used the torch.tensor here as they expect a shape (...,H,W)

    channel_0= T.resize(channel_0,size=(out_size,out_size),antialias=True)
    channel_1= T.resize(channel_1,size=(out_size,out_size),antialias=True) 
    
    out=torch.stack((channel_0[0],channel_1[0])).resize(1,2,out_size,out_size) #Manages so we get the right format

    return out


#Misc definitions for generating PSF

def load_dataset(file_name,data_folder):
    print(data_folder)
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



def make_cnn_input_constant_pixelres(aber,defocus,res):
    "Equivalent to the make_cnn_input but with an unfixed image size, keping pixel size constant, returns the corresponding tensor of (1,2,,), first image over and then under"
    
    psfs,unzoomed,sizes,frames = make_unzoomed_psf(aber,np.array([defocus,-defocus]),device="cuda")
    
    psfs=resize(psfs,res) #Torchvision employs antialiasing :D

    return  psfs #This yields a nice (batch,channel,width,height) ready to be input into CNN, pytroch

def labels_to_meters(labels,ranges):
    """Network output / labels -> coefficients [m]: labels * (high - low), the inverse of the generator's labels = c / (high - low)."""
    return labels*(ranges[:,1]-ranges[:,0])


def generate_dataset_mini_ver(qty):
    "Simple generation of dataset using antialiasing for downscaling"

    cdf_bounds= [4e-6,15e-6] #Cdf bounds used
    aberration_bounds = np.array([[  -1e-6,    1e-6],       # A1r   2-fold astigmatism: ~10-100 nm after stigmation [1], up to ~um before/with drift [3]
                                  [  -1e-6,    1e-6],       # A1i
                                  [ -10e-6,   10e-6],       # B2r   axial coma: ~0.1 um when aligned [1]; misalignment tilt tau gives B2 ~ Cs*tau ~ 2 mm * 5 mrad = 10 um
                                  [ -10e-6,   10e-6],       # B2i
                                  [ -20e-6,   20e-6],       # A2r   3-fold astigmatism: ~1-2 um measured [1]; 20 um = upper end tested in [1]-based benchmark
                                  [ -20e-6,   20e-6],       # A2i
                                  [ 0.5e-3,    5e-3],       # C3    spherical: 0.5 mm (well-designed pole piece) to 5 mm (longer WD) [2]; always > 0 (Scherzer)
                                  [-200e-6,  200e-6],       # A3r   4-fold astigmatism: parasitic, rarely measured on SEMs [4]; ~10x the pi/4 tolerance
                                  [-200e-6,  200e-6]])      # A3i
    
    
    ranges=aberration_bounds[:,1]-aberration_bounds[:,0]
    means=(aberration_bounds[:,1]+aberration_bounds[:,0])/2

    #To be filled along the generation loop
    images=np.zeros((qty,2,128,128))
    labels=np.zeros((qty,9))

    #Generation loop
    for i in tqdm.tqdm(range(qty)):

        #Generate random aberation vector based on the ranges and a Cdf
        random_array=np.random.random(9)
        cdf=random.uniform(cdf_bounds[0],cdf_bounds[1])

        aberration_vector=(random_array-0.5)*2*ranges+means #Generates vector of aberrations nice :D
        label=aberration_vector/ranges #Just as agreed...

        image=make_cnn_input_constant_pixelres(aberration_vector,cdf,128)[0].numpy()

        images[i]=image
        labels[i]=label

    np.savez_compressed(f"{Base_Directory}/PSF_from_Image/Data_V3_128_9coeff",images=images,labels=labels,ranges=ranges,means=means,aberration_bounds=aberration_bounds)

if __name__ == "__main__":

    """
    a1r = 0.02e-6;      a1i = 0.7e-6;            # astigmatism            (e-8)
    b2r = 2e-6;      b2i = 1e-6;            # coma                   (e-6)
    a2r = 2e-6;  a2i = 0e-6;          # 3-fold astigmatism     (e-6)
    c3  = 1e-3                        # spherical aberration   (e-3)
    a3r = 3e-6;      a3i = 2e-6;      # 4-fold astigmatism     (e-4)
    cdf=1e-6                          #Defocus                 (e-6)
    
    res=128
    validation_analysis_vector=np.array([a1r, a1i, b2r, b2i, a2r, a2i, c3, a3r, a3i]) #Same structure as the PSF analysis


    input=make_cnn_input_constant_pixelres(validation_analysis_vector,cdf,res)

    print(np.shape(input))
    plt.subplot(121)
    plt.imshow(input[0,0])
    plt.subplot(122)
    plt.imshow(input[0,1])
    plt.show()
    """
    generate_dataset_mini_ver(1500)