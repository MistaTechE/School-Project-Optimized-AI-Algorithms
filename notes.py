import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from datetime import timedelta
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

#TODO did the import work?

#Data Preparation: Cleaning and preparing the data for modeling,
#including handling missing values, encoding categorical variables,
#and scaling numeric features.

#Data Splitting: Splitting the dataset into training and testing sets
# to evaluate the model's generalization performance.

#Model Training: Training the Random Forest model on the training data.

#Model Prediction: Using the trained model to make predictions on the test data.

#Model Evaluation: Evaluating the model's performance on the test data using appropriate metrics.

#TODO maybe use in next iteration
#mean squared error, any large jumps?
#rmse = np.sqrt(mean_squared_error(y_test, y_pred))
#    print(f"Root Mean Squared Error (RMSE): {rmse:.3f}")
#from sklearn.metrics import mean_squared_error
