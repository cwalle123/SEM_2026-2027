# CNN iteration 7

This iteration keeps the same general structure that worked in iter.6 EXCEPT now we feed as training data any PSF with "arbitrary" Cdfs.



<details>
<summary>Genral structure of iter. 7</summary>

  

```ruby
tot_pool_reduction=max_pool_1**2 * max_pool_2**2

class CNN(torch.nn.Module):
   
    def __init__(self):

        super(CNN,self).__init__()

        
        self.conv_pass_1=torch.nn.Sequential(torch.nn.Conv2d(n_in_channels,n_indiv_channels_c1,kernel_c1,padding="same"),torch.nn.LeakyReLU(),torch.nn.Conv2d(n_indiv_channels_c1,n_indiv_channels_c2,kernel_c2,padding="same"),torch.nn.LeakyReLU(),torch.nn.MaxPool2d(max_pool_1))
        
        self.conv_pass_2=torch.nn.Sequential(torch.nn.Conv2d(n_indiv_channels_c2,n_indiv_channels_c3,kernel_c3,padding="same"),torch.nn.LeakyReLU(),torch.nn.Conv2d(n_indiv_channels_c3,n_indiv_channels_c4,kernel_c4,padding="same"),torch.nn.LeakyReLU(),torch.nn.MaxPool2d(max_pool_2))
        
        self.dense=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Dropout(p=p_dropout),torch.nn.Linear(int(n_indiv_channels_c4*((image_size*image_size)/(tot_pool_reduction))),n_neurons),torch.nn.LeakyReLU(),torch.nn.Linear(n_neurons,n_predicted_coeffs)) #All follows from max pooling reaulting size and number of channels
        

    def forward(self,x):

        #For forward pass
        
        
        x=self.conv_pass_1(x)
        x=self.conv_pass_2(x)
        x=self.dense(x)
        return x
    
    def partial_output(self,x):#this function is only defined to check feature maps extracted from the CNN once trained, avoinds undoing other shennanigans

        temp=self.conv_pass_1[0](x) #For first layer 
        temp=self.conv_pass_1[1](temp) #The relu part
        #temp=self.conv_pass_1[2](temp) 
        #temp=self.conv_pass_1[3](temp) #Second feature map 

        return temp #This is what we want
    
```
</details>

## Iter. 6 V1

(range fom 4-15 microns) re-scaled to be 128x128 with torchvision's antialiasing. Much worse generalisation performance is seen with training results on a set of 1500 PSFs:

```
Current epoch: 9990
Training_loss=0.0005280238692648709
Validation_loss=0.04209287837147713
100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████| 10000/10000 [8:16:48<00:00,  2.98s/it]
```


```ruby

image_size=128 #square images considered (imagesize x imageize)
n_in_channels=2 #Images taken as input onto the CNN


#Below the channels per layer

#Pass 1
n_indiv_channels_c1=32 ; n_indiv_channels_c2=32 
kernel_c1= 4           ; kernel_c2= 8
max_pool_1=2

#Pass 2
n_indiv_channels_c3=32 ; n_indiv_channels_c4=32
kernel_c3= 4           ; kernel_c4= 4 
max_pool_2=2



#Dense layers
p_dropout=0.2
n_neurons=1000

#Dataset generation related

n_batch=400 #Determines minibatch size (number of samples the CNN runs over in one epoch), neeeds to be smaller than the traininig set.
training_set_fraction=0.8
validation_set_fraction=0.2
learning_rate=0.0001


#####Other###########################################################################################

n_datapoints_plotting = 100 #Number of datapoints used for plotting in total
n_display=10#epochs between prints of losses display
n_lowpass=15000000 #Window used for early validation stop whether the general tendency is to increase or decrease despite noise
n_save=100 #Epochs per save made
n_epochs=10000

```
