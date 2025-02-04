"""
File contains the HDPI model prediction and testing function.

Source: https://github.com/moetomg/HDPI
"""

import torch 
import time 
import numpy as np
import matplotlib.pyplot as plt 

from model import HDPI
from dataset import CustomDataset
from utils import count_parameters, relative_error, show_data
from dataset import get_operator_init, get_extrema

def predict(model, params, Bseries, Hseries=None):
    """
    Predict the BH curve and magnetic losses of a sequence.
    
    Args:
        model (torch.nn): The trained HDPI model. 
        params (dictionary): The parameters related to model architecture and model prediction. 
        Bseries (np.array): The input data (quasi-static excitation).
        Hseries (np.array): The measured output data.
    """    
    # Select GPU as default device if possible
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Append extra points for initial point estimation 
    B = np.append(Bseries[:,-params["n_init"]:],Bseries,axis=1)   
    
    # Find the extrema points 
    r_point = get_extrema(B)   
    
    # Convert np.array to torch.Tensor
    B_tensor = torch.from_numpy(B).view(B.shape[0],-1,1).float()
    
    # Normalization
    in_B = B_tensor/params["norm"][0]
    
    # Define the extra inputs
    in_dB = torch.diff(in_B, dim=1)
    in_dB = torch.cat((in_dB[:,0:1,:], in_dB), dim=1)

    # Additional parameter 
    max_B,_ = torch.max(in_B, dim=1)
    min_B,_ = torch.min(in_B, dim=1)
    
    # Initalize the operators' state
    s0 = get_operator_init(in_B[:, 0, 0]-in_dB[:,0,0], in_dB, operator_size = 30) # Operator inital state 

    # Predict the H curve 
    outputs = model(torch.cat((in_B, in_dB, r_point), dim=2).to(device), s0.to(device))
    H = (outputs[:, params["n_init"]:, :] * params["norm"][1])
    
    # Predict the core loss density (5Hz)
    Pv = torch.trapz(H, B_tensor[:, params["n_init"]:, :].to(device), axis=1) * params["frequency"]
    
    # Convert H to numpy.array for visualization
    H = H.squeeze(2).detach().to("cpu").numpy()

    # Show a comparitive plot
    if Hseries is not None:
        # Compute the goodness of fit (R2 metric)
        rss = np.sum(np.square(H.squeeze()-Hseries))
        tss = np.sum(np.square(Hseries-np.mean(Hseries)))
        R1_fit = 1-rss/tss
        print(f"Goodness of fit: {R1_fit:.5f}")
        
        # Plot the measured and predicted B-H loop
        show_data(Bseries,Hseries,H)
        
    # Show predicted B-H loop
    else:    
        # Plot the predicted B-H loop
        show_data(Bseries,H)
    
    # Return predicted magnetic field strength and core loss density in numpy.array
    return H, Pv.squeeze().detach().to("cpu").numpy()
        
def test_model(model, params, model_path):
    """
    Evaluate the trained model on the testing dataset.
    
    Args:
        model (torch.nn): The model pytorch architecture.
        params (dictionary): The parameters related to dataloader creation and model testing. 
        model_path (string): The model file path.
        norm (np.array): The normalization data.
    """        
    # Select GPU as default device if possible
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load the trained model 
    model = model.to(device)
    state_dict = torch.load(model_path)
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)

    # Indicate progress
    print("Model is loaded")
    print("Number of parameters: ",count_parameters(model))

    # Define the test dataset and dataloader 
    dataset = CustomDataset(params["name"], params["operator_size"], 'test', params["batch_size"])
    test_loader = dataset.loader1
    
    # Define the number of points used for initialization
    n_init = dataset.n_init
    
    # Define the nomralization data 
    if params["norm"] is None:
        params["norm"] = dataset.norm
    
    # Initialize computing time 
    total_time = 0

    # Test the network
    with torch.no_grad():
        # Intialize evalutation metric indicators 
        epoch_test_loss = 0
        epoch_test_R1 = 0
        epoch_valid_loss_H = 0
        epoch_test_loss_abs = 0
        
        # Initialize two cache areas store prediction data.
        loss = torch.Tensor([]).to(device)
        Pv = torch.Tensor([]).to(device)
        
        # Start model evaluation explicitly
        model.eval()
        for inputs, s0, Pv_meas, labels, normH in test_loader: 
            # Start the timer 
            start_time = time.time()
            
            # Foward pass
            outputs = model(inputs.to(device), s0.to(device))

            # Restore the prediction values   
            pred_H = (outputs[:, n_init:, :] * params["norm"][1])
            
            # Compute core loss density
            B = (inputs[:, n_init:, 0:1] * params["norm"][0]).to(device)
            Pv_pred = torch.trapz(pred_H, B, axis=1) * params["frequency"]
            
            # End the timer 
            end_time = time.time()

            # Determine the goodness of fit (R2 metric)
            rss = torch.sum(torch.square(labels[:, n_init:, :].to(device) - outputs[:, n_init:, :]) ,dim=1)
            tss = torch.sum(torch.square(labels[:, n_init:, :].to(device) - torch.mean(labels[:, n_init:, :].to(device) ,dim=1, keepdim=True)) ,dim=1)
            R1_fit = 1 - torch.mean(rss / tss).item()

            # Compute relative error of Pv
            averages_meas = torch.mean(Pv_meas.reshape(-1, 20), dim=1).to(device)  # 1 set is divided into 20 samples 
            averages_pred = torch.mean(Pv_pred.reshape(-1, 20), dim=1)
            error = relative_error(averages_meas, averages_pred)
            error_abs = averages_meas - averages_pred
            
            # Compute normalized relative error of H
            loss_H = torch.sqrt(torch.mean(torch.square(labels[:, n_init:, 0].to(device) - outputs[:, n_init:, 0]) / normH.to(device), 1))
            
            # Store predicted relative error and core loss density into cache
            loss = torch.cat((loss, torch.flatten(error)), dim=0)
            Pv = torch.cat((Pv,torch.flatten(Pv_pred)),dim=0)

            # Update loss and time statistics
            epoch_test_loss += torch.mean(torch.abs(error)).item()
            epoch_valid_loss_H += torch.mean(loss_H).item()
            epoch_test_R1 += R1_fit
            epoch_test_loss_abs += torch.mean(torch.abs(error_abs)).item()
            total_time += (end_time-start_time)/Pv.shape[0]
            
            # Visualize results - for development 
            ''' 
            meas_H = (labels[:,n_init:,:]*norm[1]).to(device)
            show_data((B[3:4,:,0]).cpu(),
                     (meas_H[3:4,:,0]).cpu(),
                     (pred_H[3:4,:,0]).cpu())
            '''
            averages_meas = torch.mean(Pv_meas.reshape(-1, 20), dim=1).cpu().numpy()
            averages_pred = torch.mean(Pv_pred.reshape(-1, 20), dim=1).cpu().numpy()
            
    # Print loss statstics 
    print(f"Test Loss: {torch.mean(abs(loss)):.5f}")
    print(f"Absolute test Loss: {epoch_test_loss_abs / len(test_loader):.5f}")
    print(f"Normalized MSE of H: {epoch_valid_loss_H / len(test_loader):.5f}")
    print(f"Goodness of fit: {epoch_test_R1 / len(test_loader):.5f}")
    print(f"Prediction time per loop: {total_time / len(test_loader):.5f}")

    # Print loss histogram 
    x = abs(loss.cpu().numpy() * 100)
    
    # create a new figure W=6，H=6 inches
    plt.figure(figsize = (6, 3)) 
    _, _, _ = plt.hist(x, 100, color='#0070C0', edgecolor='black', weights=[100./len(x)]*len(x), alpha=0.5)
    
    # Compute confidence intervals (95% and 99%)
    confidence_interval = np.percentile(x,[95,99])
    print(confidence_interval)
    
    # Draw the 95% line 
    plt.ylim(0,8)
    plt.axvline(x=confidence_interval[0], color='red', linestyle='--', alpha=0.8, ymax=0.7)
    plt.text(confidence_interval[0], 0.7 * plt.ylim()[1], '95-Prec={:4.3f}%'.format(confidence_interval[0]), color='red', ha='left', va='baseline', fontsize=11)
   
    # Draw the mean value line 
    plt.axvline(x=np.mean(x), color='red', linestyle='--', alpha=0.8, ymax=0.9)
    plt.text(np.mean(x), 0.9 * plt.ylim()[1], 'Avg={:4.3f}%'.format(np.mean(x)), color='red', ha='left', va='baseline', fontsize=11)

    # Draw the max value line 
    plt.axvline(x=np.max(x), color='red', linestyle='--', alpha=0.8, ymax=0.2)
    plt.text(np.max(x), 0.2*plt.ylim()[1], 'Max={:4.3f}%'.format(np.max(x)), color='red', ha='right', va='baseline', fontsize=11)
   
    # Plot setting
    plt.title("Avg={:4.3f}%, 95-Prct={:4.2f}%, 99-Prct={:4.2f}%, Max={:4.2f}%"
              .format(np.mean(x), confidence_interval[0], confidence_interval[1], max(x)), fontsize=10.5)
    plt.xticks(fontweight='bold', fontsize=9, rotation=45)
    plt.yticks(fontweight='bold', fontsize=9)
    plt.grid(linestyle = '--', alpha = 0.5) 
    plt.ylabel("Ratio of Data Points [%]", fontsize=10.5)
    plt.show()
    
    # Return predicted loss 
    return epoch_test_loss / len(test_loader)
