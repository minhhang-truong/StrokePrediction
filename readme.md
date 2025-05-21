# Group 16: Stroke Prediction Project


## Project Structure

The project is organized into three main folders:

- **data**:  
  Contains the dataset file `data.csv` and the notebook `data_mining.ipynb` which is used for initial data exploration and preprocessing.

- **experiment**:  
  Contains scripts and notebooks related to experimenting with different sampling methods and hyperparameter tuning to optimize the model’s performance.

- **src**:  
  Contains two main Python files:  
  - `dt_main.py`  
  - `svm_main.py`  

  These files implement two different models to test the performance of our stroke prediction solution.

## How to Run

To run the models in the `srv` folder, you need to update the file path for the dataset (`dataset.csv`) inside both `dt_main.py` and `svm_main.py` to point to the correct location of the data file located in the `data` folder.