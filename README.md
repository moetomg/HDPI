# HDPI: History-Dependent Prandtl-Ishlinskii Quasi-Static Hysteresis Model 

HDPI is a hybrid deep learning model designed to predict the hysteresis behavior and core loss of magnetic components with high accuracy. By incorporating magnetization history dependence into the classical Prandtl-Ishlinskii (PI) model and leveraging neural networks to optimize model parameters, HDPI achieves improved adaptability across different materials and operating conditions.

To evaluate the generality and robustness of our model, we have currently collected and tested two types of magnetic materials: **silicon steel B35A270** and **ferrite N87**. The HDPI-NN model can be expanded to predict core losses in different soft magnetic materials. Despite variations in magnetization processes due to microstructure (e.g. crystal structure and domain distribution), the scalar magnetization properties of all soft magnetic materials only attribute to the changes in magnetic domain patterns in response to external electromagnetic fields.

## Training Dataset
- Training dataset includes 212 common waveform with/without harmonics, providing symmetrical BH curves.
  
| Material     | Frequency   | Sine        | Tri.        | Trap.       | Harmonics   | Three-level | Total       |
|--------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|
| B35A270      | 5Hz         | 28          | 8           | 56          | 120         | 0           | 212         |
| N87          | 1kHz        | 12          | 9           | 45          | 162         | 24          | 252         |  

## Testing Dataset
- Testing dataset for **silicon steel B35A270** includes 85 sets of dc-biased data (17 sets for Hdc = 20-40-60-80-100A/m).
- Testing dataset for **ferrite N87** includes 6 sets of dc-biased data (Hdc = 40A/m) and 72 sets of 7th harmonic sinusoidal data.
- The dataset for **silicon steel B35A270** was collected using the Brockhaus Single Sheet Tester (commercial product), ensuring high accuracy and consistency in the measurements. For **ferrite N87**, the data was obtained using a DC-bias injection circuit and the two-winding method. Since the measurement setup for ferrite was custom-built, it introduced challenges in maintaining high repeatability, especially when collecting bias-dependent data. Due to these limitations, we did not collect a large amount of bias-dependent data for testing.

## Results 
- Model performance for **silicon steel B35A270**. 
<img src="figs/core_loss_performance_B35A270.png" width="500">

- Model performance for **ferrite N87**. 
<img src="figs/core_loss_performance_N87.png" width="500">


## Usage
```r
# Dataset related parameters
params = {
        "name": name,
        "frequency": 5,  # 1 for ferrite N87, 5 for steel B35A270
        "operator_size": 30,
        "batch_size": 128,
        "lr": 0.005, 
        "gama": 0.99,    
        "num_epochs": 2000,
        "norm": None,
        "save_flag": True, 
    }

# Create model instance
model = HDPI(operator_size=params["operator_size"])

# Model training
model = train_model(model, params, model_train_path)

# Model testing
loss = test_model(model, params, model_test_path)

```

## License
This project is licensed under the MIT License. See the 'LICENSE' file for details.

## Contact 
For questions or feedback, please open an issue or contact us at qiujie.huang@sydney.edu.au.

Thank you for using HDPI!

