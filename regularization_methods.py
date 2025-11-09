#regularization_methods.py
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import pandas as pd
def regularized_random_forest(X_train, y_train, X_test, y_test, features, dataframe):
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

    # Fit model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Evaluate results
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nRegularized Random Forest Results:")
    print(f"Mean Absolute Error (MAE): {mae:.3f}")
    print(f"R² Score: {r2:.3f}")

    # Save feature importance
    X = dataframe.drop(columns=['healthRiskScore'])
    feature_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    feature_importance.to_csv("data/regularized_feature_importance.csv", index=False)
    print("Feature importances saved to 'data/regularized_feature_importance.csv'.")
