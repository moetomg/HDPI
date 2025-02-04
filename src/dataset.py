"""
File contains how to construct the dataset for HDPI model training and testing.

Source: https://github.com/moetomg/HDPI
"""

import os
import torch
import random
import numpy as np               
from torch.utils.data import Dataset
from scipy.signal import argrelextrema

# Define the directory path 
base_path  = os.path.dirname(__file__)

# Reproducibility
myseed = 1
random.seed(myseed)                         # Random seed
np.random.seed(myseed)
torch.manual_seed(myseed)                   # Data Loading
torch.backends.cudnn.deterministic = True   # Deterministic operations
torch.backends.cudnn.benchmark = False

class CustomDataset(Dataset):
    """
    Custom Dataset for model training and model testing.
    
    Attributes:
        norm (np.array): The normalization data for B and H.
        loader1 (torch.utils.data.DataLoader): The custom train or test dataloader.
        loader2 (torch.utils.data.DataLoader): The custom valid dataloader.
        init (int): The number of points used for inital point computation.
    """
    
    def __init__(self, name, operator_size, type, batch_size=128, norm=None, dr = 0.1, nr = 0.5, ar = 2):
        """
        Initialize the dataset with given material data.

        Args:
            name (string): The name of target material.
            operator_size (int): The number of operators for initilization.
            type (string): 'train' or 'test' dataset
            batch_size(int): The number of samples used in one forward and backward pass through the network.
            norm (np.array): The normalization data. 
            dr (float): The sampling ratio from the raw data (0~100%).
            nr (float): The additional data ratio to predict the initial point. 
            ar (float): The data augumnentation ratio. 
        """
        # Define data path 
        B_path = base_path.replace('src', 'data\\' + type + '\\' + name + '\\B_Field.csv')
        H_path = base_path.replace('src', 'data\\' + type + '\\' + name + '\\H_Field.csv')
        Pv_path = base_path.replace('src', 'data\\' + type + '\\' + name + '\\Volumetric_Loss.csv')    

        # Extract input data from files
        self.n_init, normB, B, r_point = read_sequence_data(B_path, dr, nr, ar, True)
        
        # Extract output data from files
        n_init, normH, H = read_sequence_data(H_path, dr, nr, ar)
        
        # Extract label data from files
        Pv = np.genfromtxt(Pv_path, delimiter=',')
        Pv = np.hstack([Pv] * round(1 / dr) * ar) 
        Pv = torch.from_numpy(Pv).view(-1, 1).float()

        # Define normalization data
        if type == 'train':
            self.norm = np.array(normB + normH)
        elif type == 'test':
            # Read the training dataset for normalization data if norm=None
            if norm is None:
                # Read input traing data
                B_path = base_path.replace('src', 'data\\train\\' + name + '\\B_Field.csv')
                Data = np.genfromtxt(B_path, delimiter=',')
                normB = [np.max(abs(Data))]
                
                # Read output traing data
                H_path = base_path.replace('src', 'data\\train\\' + name + '\\H_Field.csv')
                Data = np.genfromtxt(H_path, delimiter=',')
                normH = [np.max(abs(Data))]
                
                # Determine the normalization data
                self.norm = np.array(normB + normH)             
            else:
                self.norm = np.array(norm)
                
        # Normalization 
        in_B = B / self.norm[0]
        in_dB = torch.diff(in_B, dim=1)
        in_dB = torch.cat((in_dB[:, 0:1, :], in_dB), dim=1)
        out_H = H / self.norm[1]
        norm_H,_ = torch.max(abs(out_H), dim=1)
        
        # Find the local extrema value of the input 
        max_B, max_index = torch.max(in_B[:, n_init:, :], dim=1)
        min_B, min_index = torch.min(in_B[:, n_init:, :], dim=1) 
        
        # Correct the local extrema index of the input
        max_index = max_index.squeeze(1) + n_init
        min_index = min_index.squeeze(1) + n_init

        # Define the dataset 
        if type == 'train':
            Sr = get_operator_init(in_B[:, 0, 0]-in_dB[:, 0, 0], in_dB, operator_size, max_B, min_B)    # Initialize classical stop operators  
            dataset = torch.utils.data.TensorDataset(torch.cat((in_B, in_dB, r_point), dim=2), Sr, Pv, out_H, norm_H, max_index, min_index)
        elif type == 'test':
            Sr = get_operator_init(in_B[:, 0, 0]-in_dB[:, 0, 0], in_dB, operator_size)
            dataset = torch.utils.data.TensorDataset(torch.cat((in_B, in_dB, r_point), dim=2), Sr, Pv, out_H, norm_H)

        # Define the dataloader parameters
        kwargs = {'num_workers': 8, 'batch_size':batch_size, 
                  'pin_memory': True, 'pin_memory_device': "cuda" if torch.cuda.is_available() else "cpu",
                  'drop_last': False}                    
        
        # Define the dataloader 
        if type == 'train':
            # Split the data into two sets 
            train_dataset,valid_dataset = torch.utils.data.random_split(dataset,
                                                        [0.8,0.2],
                                                        generator=torch.Generator().manual_seed(myseed))
            self.loader1 = torch.utils.data.DataLoader(train_dataset, **kwargs)
            self.loader2 = torch.utils.data.DataLoader(valid_dataset, **kwargs)
        elif type == 'test':
            self.loader1 = torch.utils.data.DataLoader(dataset, shuffle=False, **kwargs)

def get_operator_init(B0, dB, operator_size, Bmax=None, Bmin=None):
    """
    Compute the initial state of hysteresis operators.

    Args:
        B0 (torch.Tensor): Stop operator excitation (flux density B) at t0.
        dB (torch.Tensor): Stop operator excitation changes at t0.
        operator_size (int): The number of operators 
        Bmax (torch.Tensor): The maximum value of excitation.
        Bmin (torch.Tensor): The minimum value of excitation.
    """
    # 1. Parameter setting
    Hmax = 1    
    batch = dB.shape[0]
    state = torch.zeros((batch, operator_size))
    operator_thre = torch.pow(torch.arange(1, operator_size+1, dtype=torch.float)/operator_size, torch.tensor(3.0)).view(1, -1)*Hmax
    
    # 1.1. Set threshold limit for the testing purpose (unknown waveform)
    if Bmax is None or Bmin is None:
        Bmax = torch.ones((batch))/(operator_size**3)
        Bmin = torch.ones((batch))/-(operator_size**3)

    # 2. Iterate each excitation for the operator inital state computation
    for i in range(B0.__len__()):
        for j in range(operator_size):
            # Define the threshold of i-th operator
            r = operator_thre[0, j]
            
            # Linear piecewise function 
            if (Bmax[i] >= r) or (Bmin[i] <= -r):
                if dB[i, 0] >= 0:
                    if B0[i] > Bmin[i]+2*r:
                        state[i, j] = r
                    else:
                        state[i, j] = B0[i]-(r+Bmin[i])
                else:
                    if B0[i] < Bmax[i]-2*r:
                        state[i, j] = -r
                    else:
                        state[i, j] = B0[i]+(r-Bmax[i])
                        
    return state

def read_sequence_data(filename, dr, nr, ar, reversal=False):
        """
        Read data from file and do feature engineering.

        Args:
            filename (string): The data file address.
            dr (float): The sampling ratio from the raw data (0~100%).
            nr (float): The additional data ratio to predict the initial point. 
            ar (float): The data augumnentation ratio. 
            reversal (torch.Tensor): The maximum value of excitation.
        """
        # Extract data from the file 
        Data = np.genfromtxt(filename, delimiter=',')
        
        # Data information 
        Data_length = Data.shape[1]
        data_length = round(dr*Data_length)
        seq_length = round(data_length *  (1 + nr))
        n_init = round(data_length * nr)
        
        # Normalization data 
        norm = [np.max(abs(Data))]
        
        # Downsampling 
        cols = np.array(range(0,Data_length-1, int(np.floor(1/dr))))
        
        # Pre-process data 
        sample = Data[:,cols]
        for i in range(int(np.floor(1/dr))-1):
            sample = np.vstack((sample, Data[:, ((cols+i+1) % Data_length)]))
        
        # Data augumentation
        step_size = round(data_length / ar)
        sample_aug = []
        for shift in range(0, data_length-1, step_size):
            sample_aug.append(np.roll(sample, shift=-shift, axis=1))
        sample = np.concatenate(sample_aug, axis=0)
        
        # Add extra points for inital point computation 
        if nr > 1:
            sample = np.tile(sample, (1,int(nr)+1))
        data = np.hstack((sample[:,-round(data_length * (nr-int(nr))):],sample))        
        
        # Find the extrema points and store into a memory stack 
        if reversal == True:
            r_point = get_extrema(data) 

        # Convert data into torch and measure norms 
        data_torch = torch.from_numpy(data).view(-1,seq_length,1).float()    

        # Return outputs
        if reversal == True:
            return n_init, norm, data_torch, r_point
        return n_init, norm, data_torch

def get_extrema(series):
    """
    Compute the local extrema and store into a memory stack.

    Args:
        series (np.array): The data series. 
    """
    # Find the extrema indices
    maxima_indices = argrelextrema(series, np.greater, order=2, axis=1)
    minima_indices = argrelextrema(series, np.less, order=2, axis=1)
    
    # Store the extrema points into a torch 
    extrema = np.zeros_like(series)
    extrema[maxima_indices] = 1
    extrema[minima_indices] = -1
    extrema = torch.from_numpy(extrema).view(-1,series.shape[1],1).float()
    
    return extrema