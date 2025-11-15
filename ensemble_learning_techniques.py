#ensemble_learning_techniques.py
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import pandas as pd
from whole_main import whole_main
import numpy as np

#setting up test of different models with newer dataframe
def use_multiple(new_filepath, stuff):
    print("***** Welcome to the Urban Air Quality and Health Risk Prediction Program *****")
    print("***** Starting ensemble methods *****")
    new_dataframe = whole_main(new_filepath, stuff)



def residual_ensemble_rfr(dataframe):
    #train, test, split
    X = dataframe.drop(columns=["healthRiskScore"])
    y = dataframe["healthRiskScore"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    #first random forest - model 1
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

    #model 1 residuals
    residuals = y_train - model1.predict(X_train)

    #second random forest with residuals - model 2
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

    #prediction = first model prediction on test + residual prediction
    final_preds = model1.predict(X_test) + model2.predict(X_test)

    #metrics
    r2 = r2_score(y_test, final_preds)
    mae = mean_absolute_error(y_test, final_preds)

    metrics_df = pd.DataFrame({
        "Model": ["Residual Ensemble"],
        "R2": [r2],
        "MAE": [mae]
    })
    metrics_df.to_csv("residual_ensemble_metrics.csv", index=False)

    fi_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model1.feature_importances_
    }).sort_values("Importance", ascending=False)
    fi_df.to_csv("residual_ensemble_feature_importance.csv", index=False)

    #return final_preds, model1, model2


def bagging_different_seeds(dataframe):
    #different randome seeds
    seeds = [64, 10, 2025, 7, 123]

    #train, test, split
    X = df.drop(columns=["healthRiskScore"])
    y = df["healthRiskScore"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    #set up to take predictions
    predictions = []
    fi_list = []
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
        predictions.append(model.predict(X_test))
        fi_list.append(model.feature_importances_)

    #average predictions across all models
    final_preds = np.mean(predictions, axis=0)

    #metrics
    r2 = r2_score(y_test, final_preds)
    mae = mean_absolute_error(y_test, final_preds)

    metrics_df = pd.DataFrame({
        "Model": ["Bagging (Different Seeds)"],
        "R2": [r2],
        "MAE": [mae]
    })
    metrics_df.to_csv("bagging_metrics.csv", index=False)

    #feature importance averaged across models
    mean_fi = np.mean(fi_list, axis=0)

    fi_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": mean_fi
    }).sort_values("Importance", ascending=False)
    fi_df.to_csv("bagging_feature_importance.csv", index=False)

    #return final_preds

