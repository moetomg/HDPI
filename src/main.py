"""
File contains how to train and test the HDPI model.

Source: https://github.com/moetomg/HDPI
"""

import os
from model import HDPI
from dataset import CustomDataset
from train import train_model
from test import test_model

# Define the material 
name = 'N87'

# Create model path 
base_path  = os.path.dirname(__file__)
model_train_path = base_path.replace('src', 'models\\checkpoints\\' + name + '.pt')
model_test_path = base_path.replace('src', 'models\\final\\' + name + '.pt')
    
if __name__ == "__main__":

    # Dataset related parameters
    params = {
            "name": name,
            "frequency": 1,  # 1 for ferrite N87, 5 for steel B35A270
            "operator_size": 30,
            "batch_size": 1000,
            "lr": 0.005, 
            "gama": 0.99,    
            "num_epochs": 2000,
            "norm": None,
            "save_flag": True, 
        }
    
    # Create model instance
    model = HDPI(operator_size=params["operator_size"])
    
    # Train or Test the model
    #model = train_model(model, params, model_train_path)
    loss = test_model(model, params, model_test_path)