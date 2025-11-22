#regularization_methods.py
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold
import numpy as np
from sklearn.inspection import permutation_importance


def regularized_rfr_CV_features_removed(dataframe):
    #regularized random forest
    model = RandomForestRegressor(
        n_estimators=413,          # Number of trees in the forest
        max_depth=14,              # Limit tree depth to prevent overfitting
        min_samples_split=5,      # Require at least 10 samples to split a node
        min_samples_leaf=1,        # Require at least 4 samples in each leaf node
        max_features='sqrt',       # Each tree sees only a random subset of features
        random_state=42,
        n_jobs=-1
    )

    #create k-fold cross-validator
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    #R² scores across folds
    X = dataframe.drop(columns=['healthRiskScore'])
    y = dataframe['healthRiskScore']

    importances_list = []

    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        #fit model on current fold
        model.fit(X_train, y_train)

        #importances per fold
        perm_importance = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
        importances_list.append(perm_importance.importances_mean)

    #average importances across folds
    mean_importances = np.mean(importances_list, axis=0)
    feature_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": mean_importances
    }).sort_values(by="Importance", ascending=False)

    #set threshold based on number of features if that results in lower threshold than 0.01
    if 1 / (len(X.columns) * 2) <= 0.01:
        threshold = 1 / (len(X.columns) * 2)
    else:
        threshold = 0.01
    print(f"\nUsing importance threshold: {threshold:.4f}")

    low_importance = feature_importance[feature_importance["Importance"] < threshold]

    print(f"Removing {len(low_importance)} low-importance features: {list(low_importance['Feature'])}")

    #drop low importance features
    reduced_dataframe = dataframe.drop(columns=low_importance["Feature"].values)

    #save removed features
    reduced_dataframe.to_csv("data/reduced_dataframe.csv", index=False)
    #print("Reduced dataframe saved to 'data/reduced_dataframe.csv'.")
    new_filepath = "data/reduced_dataframe.csv"

    #return new dataframe and file name annotation
    stuff = "features_removed"
    return new_filepath, reduced_dataframe




#
# def regularized_random_forest_CV(dataframe, stuff=''):
#     #regularized random forest
#     model = RandomForestRegressor(
#         n_estimators=200,          # Number of trees in the forest
#         max_depth=10,              # Limit tree depth to prevent overfitting
#         min_samples_split=10,      # Require at least 10 samples to split a node
#         min_samples_leaf=4,        # Require at least 4 samples in each leaf node
#         max_features='sqrt',       # Each tree sees only a random subset of features
#         random_state=42,
#         n_jobs=-1
#     )
#
#     #k-fold cross-validator
#     kf = KFold(n_splits=5, shuffle=True, random_state=42)
#
#     #R² scores across folds
#     X = dataframe.drop(columns=['healthRiskScore'])
#     y = dataframe['healthRiskScore']
#     scores = cross_val_score(model, X, y, cv=kf, scoring='r2')
#
#     print(f"Regularized Cross-validation R² scores: {scores}")
#     print(f"Mean R²: {np.mean(scores):.3f} | Std Dev: {np.std(scores):.3f}")
#
#     mae_scores = -cross_val_score(model, X, y, cv=kf, scoring='neg_mean_absolute_error')
#     print(f"Regularized Cross-validation MAE scores: {mae_scores}")
#     print(f"Mean MAE: {mae_scores.mean():.3f} | Std Dev: {mae_scores.std():.3f}")
#
#     #cross-validation info
#     regularized_cross_validation_info = pd.DataFrame({
#         "Model": ["Regularized random forest with CV"],
#         "R² Score/Mean R²": [np.mean(scores)],
#         "Std Dev:": [np.std(scores)],
#         "MAE:": [np.mean(mae_scores)],
#         "MAE Std Dev:": [np.std(mae_scores)]
#     })
#     #if stuff not null
#     suffix = f"_{stuff}" if stuff else ""
#     #save cross_validation_info to csv
#     regularized_cross_validation_info.to_csv(f"data/regularized_cross_validation_info{suffix}.csv", index=False)
#
#
#     importances_list = []
#
#     for train_idx, test_idx in kf.split(X):
#         X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
#         y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
#
#         #fit model on current fold
#         model.fit(X_train, y_train)
#
#         #importances per fold
#         perm_importance = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
#         importances_list.append(perm_importance.importances_mean)
#
#     #average importances across folds
#     mean_importances = np.mean(importances_list, axis=0)
#     feature_importance = pd.DataFrame({
#         "Feature": X.columns,
#         "Importance": mean_importances
#     }).sort_values(by="Importance", ascending=False)
#     #if stuff not null
#     suffix = f"_{stuff}" if stuff else ""
#     feature_importance.to_csv(f"data/regularized_feature_importance_CV{suffix}.csv", index=False)
#     #print(f"Feature importances saved to 'data/regularized_feature_importance_CV{suffix}.csv'.")
#
#
# def regularized_random_forest_CV_recs(dataframe, stuff=''):
#     #regularized random forest
#     model = RandomForestRegressor(
#         n_estimators=413,          # Number of trees in the forest
#         max_depth=14,              # Limit tree depth to prevent overfitting
#         min_samples_split=5,      # Require at least 10 samples to split a node
#         min_samples_leaf=1,        # Require at least 4 samples in each leaf node
#         max_features='sqrt',       # Each tree sees only a random subset of features
#         random_state=42,
#         n_jobs=-1
#     )
#
#     #k-fold cross-validator
#     kf = KFold(n_splits=5, shuffle=True, random_state=42)
#
#     #R² scores across folds
#     X = dataframe.drop(columns=['healthRiskScore'])
#     y = dataframe['healthRiskScore']
#     scores = cross_val_score(model, X, y, cv=kf, scoring='r2')
#
#     print(f"Regularized Cross-validation recs R² scores: {scores}")
#     print(f"Mean R²: {np.mean(scores):.3f} | Std Dev: {np.std(scores):.3f}")
#
#     mae_scores = -cross_val_score(model, X, y, cv=kf, scoring='neg_mean_absolute_error')
#     print(f"Regularized Cross-validation recs MAE scores: {mae_scores}")
#     print(f"Mean MAE: {mae_scores.mean():.3f} | Std Dev: {mae_scores.std():.3f}")
#
#     #cross-validation info
#     regularized_cross_validation_info = pd.DataFrame({
#         "Model": ["Regularized random forest with CV after using RandomizedSearchCV recs"],
#         "R² Score/Mean R²": [np.mean(scores)],
#         "Std Dev:": [np.std(scores)],
#         "MAE:": [np.mean(mae_scores)],
#         "MAE Std Dev:": [np.std(mae_scores)]
#     })
#     #if stuff not null
#     suffix = f"_{stuff}" if stuff else ""
#     #save cross_validation_info to csv
#     #regularized_cross_validation_info.to_csv(f"data/regularized_cross_validation_recs_info{suffix}.csv", index=False)
#
#
#     importances_list = []
#
#     for train_idx, test_idx in kf.split(X):
#         X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
#         y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
#
#         #fit model on current fold
#         model.fit(X_train, y_train)
#
#         #importances per fold
#         perm_importance = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
#         importances_list.append(perm_importance.importances_mean)
#
#     #average importances across folds
#     mean_importances = np.mean(importances_list, axis=0)
#     feature_importance = pd.DataFrame({
#         "Feature": X.columns,
#         "Importance": mean_importances
#     }).sort_values(by="Importance", ascending=False)
#     #if stuff not null
#     suffix = f"_{stuff}" if stuff else ""
#     feature_importance.to_csv(f"data/regularized_feature_importance_CV_recs{suffix}.csv", index=False)
#     #print(f"Feature importances saved to 'data/regularized_feature_importance_CV_recs{suffix}.csv'.")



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
