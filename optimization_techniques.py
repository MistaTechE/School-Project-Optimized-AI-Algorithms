#optimization_techniques.py
#will remove correlated features and
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold, RandomizedSearchCV
from scipy.stats import randint

def remove_correlated_features(dataframe, stuff='', threshold=0.9):

    #correlation matrix with absolute values
    corr_matrix = dataframe.corr().abs()

    #if stuff not null
    suffix = f"_{stuff}" if stuff else ""

    plt.figure(figsize=(12,8))
    sns.heatmap(corr_matrix, cmap='coolwarm', fmt=".2f")
    plt.title("Smaller Feature Correlation Heatmap", fontsize=12)
    plt.savefig(f"data/smaller_correlation_heatmap{suffix}.png", bbox_inches='tight')
    print(f"Correlation heatmap saved to data/smaller_correlation_heatmap{suffix}.png")
    #Intelij kept crashing so I am closing, hopefully that helps
    #didn't help, so I am making the figure smaller
    #still crashing so I am going to get rid of annotations
    plt.close()

    #select top of the correlation matrix
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    # Find columns with correlation higher than threshold
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]

    print(f"Removing {len(to_drop)} highly correlated features: {to_drop}")
    dataframe = dataframe.drop(columns=to_drop)
    return dataframe





#
# def cross_val_rfr(dataframe, stuff=''):
#     #call the rfr model from sklearn
#     model = RandomForestRegressor(
#         n_estimators=200,
#         max_depth=None,
#         random_state=42,
#         n_jobs=-1
#     )
#
#     # Create k-fold cross-validator
#     kf = KFold(n_splits=5, shuffle=True, random_state=42)
#
#     # Compute R² scores across folds
#     X = dataframe.drop(columns=['healthRiskScore'])
#     y = dataframe['healthRiskScore']
#     scores = cross_val_score(model, X, y, cv=kf, scoring='r2')
#
#     print(f"Cross-validation R² scores: {scores}")
#     print(f"Mean R²: {np.mean(scores):.3f} | Std Dev: {np.std(scores):.3f}")
#
#     mae_scores = -cross_val_score(model, X, y, cv=kf, scoring='neg_mean_absolute_error')
#     print(f"Cross-validation MAE scores: {mae_scores}")
#     print(f"Mean MAE: {mae_scores.mean():.3f} | Std Dev: {mae_scores.std():.3f}")
#
#     #cross-validation info
#     cross_validation_info = pd.DataFrame({
#         "Mean R²": [np.mean(scores)],
#         "Std Dev:": [np.std(scores)],
#         "MAE:": [np.mean(mae_scores)],
#         "MAE Std Dev:": [np.std(mae_scores)]
#     })
#
#     #if stuff not null
#     suffix = f"_{stuff}" if stuff else ""
#     #save cross_validation_info to csv
#     cross_validation_info.to_csv(f"data/cross_validation_info{suffix}.csv", index=False)

def cross_val_rfr(dataframe, stuff=''):

    # --------------------------
    # Prepare data
    # --------------------------
    X = dataframe.drop(columns=['healthRiskScore'])
    y = dataframe['healthRiskScore']

    # --------------------------
    # Original model (kept for reference)
    # --------------------------
    # model = RandomForestRegressor(
    #     n_estimators=200,
    #     max_depth=None,
    #     random_state=42,
    #     n_jobs=-1
    # )

    # --------------------------
    # New: Hyperparameter optimization setup
    # --------------------------
    param_dist = {
        'n_estimators': randint(100, 500),
        'max_depth': randint(3, 15),
        'min_samples_split': randint(2, 10),
        'min_samples_leaf': randint(1, 5),
        'max_features': ['sqrt', 'log2', None]
    }

    base_model = RandomForestRegressor(random_state=42, n_jobs=-1)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # --------------------------
    # RandomizedSearchCV for hyperparameter optimization
    # --------------------------
    rand_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_dist,
        n_iter=10,               # number of random combinations to try
        cv=kf,                   # 5-fold cross-validation
        scoring='r2',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )

    # Fit on the data
    rand_search.fit(X, y)

    # --------------------------
    # Extract best model and predictions
    # --------------------------
    best_model = rand_search.best_estimator_
    best_params = rand_search.best_params_
    best_score = rand_search.best_score_

    # Evaluate MAE using cross_val_score
    mae_scores = -cross_val_score(
        best_model, X, y, cv=kf, scoring='neg_mean_absolute_error', n_jobs=-1
    )

    # --------------------------
    # Save cross-validation info to CSV
    # --------------------------
    cross_validation_info = pd.DataFrame({
        "Best Params": [best_params],
        "Best CV R²": [best_score],
        "Mean MAE": [mae_scores.mean()],
        "MAE Std Dev": [mae_scores.std()]
    })

    suffix = f"_{stuff}" if stuff else ""
    cross_validation_info.to_csv(f"data/cross_validation_info{suffix}.csv", index=False)

    # --------------------------
    # Print metrics
    # --------------------------
    print("Best Hyperparameters found:", best_params)
    print(f"Best CV R²: {best_score:.3f}")
    print(f"Mean MAE: {mae_scores.mean():.3f} | Std Dev: {mae_scores.std():.3f}")

    # --------------------------
    # Return best model for later use
    # --------------------------
    return best_model

