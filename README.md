# HDPI: History-Dependent Prandtl-Ishlinskii Quasi-Static Hysteresis Model 

Welcome to the repository of HDPI, a hybrid deep learning model designed to predict hysteresis and core loss of magnetic component. This model incorporates magnetiza-tion history-dependence into the Prandtl-Ishlinskii (PI) model and integrates neural networks to fit model parameters.

## Usage
```r
# Dataset related parameters
  params = {
          "name": name,
          "operator_size": 30,
          "batch_size": 128,
          "lr": 0.005, 
          "gama": 0.99,    
          "num_epochs": 2000,
          "save_flag": True 
      }

# Create model instance
model = HDPI(operator_size=params["operator_size"])

# Model training
model = train_model(model, params, model_train_path)

# Model testing
loss = test_model(model, params, model_test_path)

```

## Training Dataset
- Training dataset includes 212 common waveform with/without harmonics, providing symmetrical BH curves.
| Type         | Sine     | Tri.     | Trap.    | Harmonics| Total    |
|--------------|----------|----------|----------|----------|----------|
| # Number     | 28       | 8        | 56       | 120      | 212      |

## Testing Dataset
- Testing dataset includes 85 sets if dc-biased data.
| Type         | 20A/m DC bias     | 40A/m DC bias      | 60A/m DC bias     | 80A/m DC bias   | 100A/m DC bias  | Total    |
|--------------|-------------------|--------------------|-------------------|-----------------|-----------------|----------|
| # Number     | 17                | 17                 | 17                | 17              | 17              | 85       |

## Results 
- Model performance on the biased data. 
<img src="figs/core_loss_performance.png" width="500">

## License
This project is licensed under the MIT License. See the 'LICENSE' file for details.

## Contact 
For questions or feedback, please open an issue or contact us at qiujie.huang@sydney.edu.au.

Thank you for using HDPI!

