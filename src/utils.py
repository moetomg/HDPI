"""
File contains some useful customized functions.

Source: https://github.com/moetomg/HDPI
"""

import torch 
import numpy as np
import scienceplots
import matplotlib.pyplot as plt 

def count_parameters(model):
    """
    Define a function to count model parameters.
    
    Args:
        model (torch.nn): The model pytorch architecture.
    """
    return sum(p.data.ne(0).sum().item() for p in model.parameters())

def relative_error(meas, pred):
    """
    Define relative error calculation.
    
    Args:
        meas (torch.Tensor): The measurment data.
        pred (torch.Tensor): The prediction data.
    """
    return (meas - pred) / meas 

# Plot B-H curve 
def show_data(x, y1, y2=None):
    """
    Define the plotting function.
    
    Args:
        x (torch.Tensor / np.array): The x-axis data.
        y1 (torch.Tensor / np.array): The left-y-axis data.
        y2 (torch.Tensor / np.array): The right-y-axis data.
    """
    # Convert tensor to numpy array 
    if isinstance(x,torch.Tensor):
        x = x.numpy()
    if isinstance(y1,torch.Tensor):
        y1 = y1.numpy()
    if isinstance(y2,torch.Tensor): 
        y2 = y2.numpy()

    # Create a figure
    plt.figure()
    
    # Determine whether one curve plot or many plots
    if x.shape[0] == 1:
        # Define the plot style
        plt.style.use(['science','ieee'])
        
        # Plot y1 verus x as lines/markers (only take numpy type)
        plt.plot(np.append(y1.squeeze(), y1.squeeze()[0]), np.append(x.squeeze(), x.squeeze()[0]), label='measurement')
        
        # Plot y2 verus x as lines/markers (only take numpy type)
        if y2 is not None:
            plt.plot(np.append(y2.squeeze(), y2.squeeze()[0]), np.append(x.squeeze(), x.squeeze()[0]), label='prediction')         
    else:
        # Iterate through data  
        for i in range(x.shape[0]): 
              
            # Define plot colors    
            color = plt.cm.viridis(i/x.shape[0])
            
            # Plot the curve
            plt.plot(x[i,:],y1[i,:],color=color,marker='o',alpha=0.5,label='DC-'+str((i+4)/10))          
    
    # Show legend 
    plt.legend(loc='lower right')
    
    # x-axis label
    plt.xlabel("H (A/m)")              
    
    # y-axis label
    plt.ylabel("B (T)")              
    
    # Display all open figure
    plt.show()                   
