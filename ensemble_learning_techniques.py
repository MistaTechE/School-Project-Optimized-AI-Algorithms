#ensemble_learning_techniques.py
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pandas as pd
from whole_main import whole_main

def use_multiple(new_filepath, stuff):
    print("***** Welcome to the Urban Air Quality and Health Risk Prediction Program *****")
    print("***** Starting ensemble methods *****")
    new_dataframe = whole_main(new_filepath, stuff)
