"""
File contains the History-Dependent Prandtl-Ishlinskii Quasi-Static Hysteresis Model.

Source: https://github.com/moetomg/HDPI
"""

import torch
import numpy as np      
from dataset import CustomDataset

def train_model(model, params, model_path):
    """
    Define the model training function.
    
    Args: 
        model (torch.nn): The model pytorch architecture.
        params (dictionary): The parameters related to dataloader creation and model training. 
        model_path (string): The model file path.
    """
    # Select GPU as default device if possible
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Detemine if two cuda are avaliable 
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    model = model.to(device)
    
    # Define optimizer and learning rate scheduler 
    optimizer = torch.optim.Adam(model.parameters(),lr=params["lr"])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer,params["gama"])
    
    # Define loss function
    criterion = torch.nn.MSELoss(reduction='none').to(device)
    
    # Get the dataloaders for model training 
    dataset = CustomDataset(params["name"], params["operator_size"], 'train', params["batch_size"])
    train_loader = dataset.loader1
    valid_loader = dataset.loader2
    print(dataset.norm)
    
    # Define the number of points used for initialization
    n_init = dataset.n_init
    
    # Define the maximum values for data normalization
    norm = dataset.norm
    
    # Initialize the training parameters 
    best_loss = np.inf  
    early_stopping_counter = 0
    scheduler_counter = 0

    # Setting the Dynamic Average Technique
    K = 3
    T = 3
    prev_loss = [[1,1,1],[1,1,1]]           # Allocate previous task loss terms
                                            # [[L1(t-1),L2(t-1),L3(t-1)],
                                            #   L1(t-2),L2(t-2),L3(t-2)]]
    task_weight = [1,1,1]                   # Task weight 
                                            # [W1,W2,W3]

    # Iterate through each epoch (all training data)
    for epoch in range(params["num_epochs"]):
        # Clear the training loss of each epoch 
        epoch_train_loss = 0
    
        if epoch > 1:
            # Compute the DAW parameters
            r = np.array(prev_loss[0])/np.array(prev_loss[1])
            
            # Avoid overflow
            r = np.minimum(r,10) 
            
            # Update the task weights    
            task_weight= (K*np.exp(r/T) / np.sum(np.exp(r/T))).tolist()

        # Update the DAW parameters
        prev_loss[1] = prev_loss[0]
        prev_loss[0] = [0,0,0]

        # Start model training explicitly
        model.train()

        for inputs, Sr, Pv_meas, labels, normH, max_index, min_index in train_loader:
            # 1. Set the gradients to zero before backpragation
            optimizer.zero_grad()

            # 2. Foward pass
            outputs = model(inputs.to(device),Sr.to(device))
            B = (inputs[:,n_init:,0:1]*norm[0]).to(device)  
            H = (outputs[:,n_init:,:]*norm[1])
            Pv_pred = torch.trapz(H,B,axis=1) * params["frequency"]
            
            # 3. Compute the batch loss 
            loss1 = torch.mean(criterion(outputs[:,round(0.95 * n_init):, :], labels[:, round(0.95*n_init):, :].to(device)), dim=1) / normH.to(device) / normH.to(device)
            loss2 = criterion(torch.ones_like(Pv_pred), Pv_pred / Pv_meas.to(device))
            loss3 = (criterion(outputs[:,n_init,:], labels[:,n_init,:].to(device)) + criterion(outputs[:, -1, :], labels[:,-1,:].to(device))) / 3
            loss3 = loss3 + torch.mean(criterion(outputs[:, max_index, :], labels[:, max_index, :].to(device)), dim=1) / 6
            loss3 = loss3 + torch.mean(criterion(outputs[:, min_index, :], labels[:, min_index, :].to(device)), dim=1) / 6
            loss3 = loss3 / normH.to(device) / normH.to(device) * 0.75
            
            loss = torch.mean(task_weight[0] * loss1 + task_weight[1] * loss2 + task_weight[2] * loss3)
            
            # 4.Backpropogate
            loss.backward(retain_graph = True)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)

            # 5.Update weights
            optimizer.step()

            # 6.Update epoch loss and DWA parameters
            epoch_train_loss += loss.item()
            prev_loss[0][0] += (torch.mean(task_weight[0] * loss1) / len(train_loader)).item()
            prev_loss[0][1] += (torch.mean(task_weight[1] * loss2) / len(train_loader)).item()
            prev_loss[0][2] += (torch.mean(task_weight[2] * loss3) / len(train_loader)).item()
            
            # 7. Error detection
            if np.isnan(epoch_train_loss):
                print(prev_loss)
                print(task_weight)
                return best_loss

        # Learning rate decay every 5th epoch 
        if scheduler_counter % 5 == 4:
            scheduler_counter = 0
            scheduler.step()
        else:
            scheduler_counter += 1

        # Compute validation loss for early stop - no gradient computation
        with torch.no_grad():
            epoch_valid_loss = 0
            epoch_valid_loss_H = 0
            
            # Start model evaluation explicitly
            model.eval()

            for inputs, Sr, Pv_meas, labels, normH, _, _ in valid_loader:
                # Foward pass
                outputs = model(inputs.to(device), Sr.to(device))
                B = (inputs[:, n_init:, 0:1] * norm[0]).to(device)  
                H = (outputs[:, n_init:, :] * norm[1])
                Pv_pred = torch.trapz(H, B, axis=1) * params["frequency"]
                
                # Loss estimation
                loss_H = torch.mean(torch.abs(labels[:, n_init:, 0].to(device) - outputs[:, n_init:, 0]) / normH.to(device))
                loss = torch.mean(torch.abs((Pv_meas.to(device) - Pv_pred) / Pv_meas.to(device)))
                
                # Update batch loss
                epoch_valid_loss += loss.item()
                epoch_valid_loss_H += loss_H.item()

        # Update the averaged epoch loss
        epoch_train_loss = epoch_train_loss/len(train_loader)
        epoch_valid_loss = epoch_valid_loss/len(valid_loader)
        epoch_valid_loss_H = epoch_valid_loss_H/len(valid_loader)

        # Early stopping method implementation
        if epoch_valid_loss_H < best_loss:
            # Once update, clear counter
            early_stopping_counter = 0  
            best_loss = epoch_valid_loss_H 
            
            # Save the latest best model
            if params["save_flag"]:
                torch.save(model.state_dict(), model_path)
        else:
            early_stopping_counter += 1

        # Print loss statstics and indicate training progress
        if epoch % 5 == 0: 
            print(f"Epoch {epoch}: Training Loss: {epoch_train_loss:.5f}\
                Validation Loss Pv: {epoch_valid_loss:.5f}, H: {epoch_valid_loss_H:.5f}")

        # If validation loss did not decrease within 500 epochs, terminate training
        if early_stopping_counter >= 500:
            print("Early stopping")
            break

    # Indicate progress
    print("Training finished!")
    return model