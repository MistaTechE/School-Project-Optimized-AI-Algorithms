#regularization_methods.py
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold
import numpy as np
from sklearn.inspection import permutation_importance


def cross_val_rfr(dataframe):
    #call the rfr model from sklearn
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )

    # Create k-fold cross-validator
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # Compute R² scores across folds
    X = dataframe.drop(columns=['healthRiskScore'])
    y = dataframe['healthRiskScore']
    scores = cross_val_score(model, X, y, cv=kf, scoring='r2')

    print(f"Cross-validation R² scores: {scores}")
    print(f"Mean R²: {np.mean(scores):.3f} | Std Dev: {np.std(scores):.3f}")

    mae_scores = -cross_val_score(model, X, y, cv=kf, scoring='neg_mean_absolute_error')
    print(f"Cross-validation MAE scores: {mae_scores}")
    print(f"Mean MAE: {mae_scores.mean():.3f} | Std Dev: {mae_scores.std():.3f}")

    #cross-validation info
    cross_validation_info = pd.DataFrame({
        "Mean R²": [np.mean(scores)],
        "Std Dev:": [np.std(scores)],
        "MAE:": [np.mean(mae_scores)],
        "MAE Std Dev:": [np.std(mae_scores)]
    })
    #save cross_validation_info to csv
    cross_validation_info.to_csv("data/cross_validation_info.csv", index=False)


def regularized_random_forest_CV(dataframe):
    #regularized random forest
    model = RandomForestRegressor(
        n_estimators=200,          # Number of trees in the forest
        max_depth=10,              # Limit tree depth to prevent overfitting
        min_samples_split=10,      # Require at least 10 samples to split a node
        min_samples_leaf=4,        # Require at least 4 samples in each leaf node
        max_features='sqrt',       # Each tree sees only a random subset of features
        random_state=42,
        n_jobs=-1
    )

    # Create k-fold cross-validator
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # Compute R² scores across folds
    X = dataframe.drop(columns=['healthRiskScore'])
    y = dataframe['healthRiskScore']
    scores = cross_val_score(model, X, y, cv=kf, scoring='r2')

    print(f"Regularized Cross-validation R² scores: {scores}")
    print(f"Mean R²: {np.mean(scores):.3f} | Std Dev: {np.std(scores):.3f}")

    mae_scores = -cross_val_score(model, X, y, cv=kf, scoring='neg_mean_absolute_error')
    print(f"Regularized Cross-validation MAE scores: {mae_scores}")
    print(f"Mean MAE: {mae_scores.mean():.3f} | Std Dev: {mae_scores.std():.3f}")

    #cross-validation info
    regularized_cross_validation_info = pd.DataFrame({
        "Mean R²": [np.mean(scores)],
        "Std Dev:": [np.std(scores)],
        "MAE:": [np.mean(mae_scores)],
        "MAE Std Dev:": [np.std(mae_scores)]
    })
    #save cross_validation_info to csv
    regularized_cross_validation_info.to_csv("data/regularized_cross_validation_info.csv", index=False)


    importances_list = []

    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Fit model on current fold
        model.fit(X_train, y_train)

        #importances per fold
        perm_importance = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
        importances_list.append(perm_importance.importances_mean)

    # Average importances across folds
    mean_importances = np.mean(importances_list, axis=0)
    feature_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": mean_importances
    }).sort_values(by="Importance", ascending=False)

    feature_importance.to_csv("data/regularized_feature_importance_CV.csv", index=False)
    print("Feature importances saved to 'data/regularized_feature_importance_CV.csv'.")

#Really slow and not worth it because the metrics don't really change
# def regularized_random_forest_CV_more_trees(dataframe):
#     #regularized random forest
#     model = RandomForestRegressor(
#         n_estimators=1000,         # Number of trees in the forest
#         max_depth=10,              # Limit tree depth to prevent overfitting
#         min_samples_split=10,      # Require at least 10 samples to split a node
#         min_samples_leaf=4,        # Require at least 4 samples in each leaf node
#         max_features='sqrt',       # Each tree sees only a random subset of features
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
#     print("More Trees:")
#     print(f"Regularized Cross-validation R² scores: {scores}")
#     print(f"Mean R²: {np.mean(scores):.3f} | Std Dev: {np.std(scores):.3f}")
#
#     mae_scores = -cross_val_score(model, X, y, cv=kf, scoring='neg_mean_absolute_error')
#     print(f"Regularized Cross-validation MAE scores: {mae_scores}")
#     print(f"Mean MAE: {mae_scores.mean():.3f} | Std Dev: {mae_scores.std():.3f}")
#
#     #cross-validation info
#     regularized_cross_validation_info = pd.DataFrame({
#         "Mean R²": [np.mean(scores)],
#         "Std Dev:": [np.std(scores)],
#         "MAE:": [np.mean(mae_scores)],
#         "MAE Std Dev:": [np.std(mae_scores)]
#     })
#     #save cross_validation_info to csv
#     regularized_cross_validation_info.to_csv("data/regularized_cross_validation_info_more_trees.csv", index=False)
#
#
#     importances_list = []
#
#     for train_idx, test_idx in kf.split(X):
#         X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
#         y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
#
#         # Fit model on current fold
#         model.fit(X_train, y_train)
#
#         #importances per fold
#         perm_importance = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
#         importances_list.append(perm_importance.importances_mean)
#
#     # Average importances across folds
#     mean_importances = np.mean(importances_list, axis=0)
#     feature_importance = pd.DataFrame({
#         "Feature": X.columns,
#         "Importance": mean_importances
#     }).sort_values(by="Importance", ascending=False)
#
#     feature_importance.to_csv("data/regularized_feature_importance_CV_more_trees.csv", index=False)
#     print("Feature importances saved to 'data/regularized_feature_importance_CV_more_trees.csv'.")


#lowered the r2 score raised the MAE
# def regularized_random_forest_CV_larger_leaf_node(dataframe):
#     #regularized random forest
#     model = RandomForestRegressor(
#         n_estimators=200,         # Number of trees in the forest
#         max_depth=10,              # Limit tree depth to prevent overfitting
#         min_samples_split=10,      # Require at least 10 samples to split a node
#         min_samples_leaf=10,        # Require at least 10 samples in each leaf node
#         max_features='sqrt',       # Each tree sees only a random subset of features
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
#     print("Larger leaf nodes:")
#     print(f"Regularized Cross-validation R² scores: {scores}")
#     print(f"Mean R²: {np.mean(scores):.3f} | Std Dev: {np.std(scores):.3f}")
#
#     mae_scores = -cross_val_score(model, X, y, cv=kf, scoring='neg_mean_absolute_error')
#     print(f"Regularized Cross-validation MAE scores: {mae_scores}")
#     print(f"Mean MAE: {mae_scores.mean():.3f} | Std Dev: {mae_scores.std():.3f}")
#
#     #cross-validation info
#     regularized_cross_validation_info = pd.DataFrame({
#         "Mean R²": [np.mean(scores)],
#         "Std Dev:": [np.std(scores)],
#         "MAE:": [np.mean(mae_scores)],
#         "MAE Std Dev:": [np.std(mae_scores)]
#     })
#     #save cross_validation_info to csv
#     regularized_cross_validation_info.to_csv("data/regularized_cross_validation_info_larger_leaf.csv", index=False)
#
#
#     importances_list = []
#
#     for train_idx, test_idx in kf.split(X):
#         X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
#         y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
#
#         # Fit model on current fold
#         model.fit(X_train, y_train)
#
#         #importances per fold
#         perm_importance = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
#         importances_list.append(perm_importance.importances_mean)
#
#     # Average importances across folds
#     mean_importances = np.mean(importances_list, axis=0)
#     feature_importance = pd.DataFrame({
#         "Feature": X.columns,
#         "Importance": mean_importances
#     }).sort_values(by="Importance", ascending=False)
#
#     feature_importance.to_csv("data/regularized_feature_importance_CV_larger_leaf.csv", index=False)
#     print("Feature importances saved to 'data/regularized_feature_importance_CV_larger_leaf.csv'.")
