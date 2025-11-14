#ensemble_learning_techniques.py
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, import mean_squared_error
import pandas as pd
from whole_main import whole_main
import numpy as np


def use_multiple(new_filepath, stuff):
    print("***** Welcome to the Urban Air Quality and Health Risk Prediction Program *****")
    print("***** Starting ensemble methods *****")
    new_dataframe = whole_main(new_filepath, stuff)



def residual_ensemble_rfr(X_train, y_train, X_test):
    #first random forest
    model1 = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=4,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
    model1.fit(X_train, y_train)
    preds1 = model1.predict(X_train)

    # Compute residuals
    residuals = y_train - preds1

    #second random forest with residuals
    model2 = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=4,
        max_features='sqrt',
        random_state=43,  #different seed
        n_jobs=-1
    )
    model2.fit(X_train, residuals)
    residual_preds = model2.predict(X_test)

    #prediction = first model prediction on test + residual prediction
    final_preds = model1.predict(X_test) + residual_preds

    return final_preds, model1, model2



def bagging_different_seeds(X_train, y_train, X_test, seeds=[64, 10, 2025, 7, 123]):
    #set up to take predictions
    predictions = []
    #use 5 different seeds to train 5 different models of rfr
    for seed in seeds:
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=4,
            max_features='sqrt',
            random_state=seed,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        predictions.append(preds)

    #aerage predictions across all models
    averaged_preds = np.mean(predictions, axis=0)
    return averaged_preds

