#optimization_techniques.py
#will remove correlated features and
import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor

def remove_correlated_features(dataframe, threshold=0.9):

    #correlation matrix with absolute values
    corr_matrix = dataframe.corr().abs()

    #TODO look into this code more, decide if seaborn would be better
    #select top of the correlation matrix
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    # Find columns with correlation higher than threshold
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]

    print(f"Removing {len(to_drop)} highly correlated features: {to_drop}")
    dataframe = dataframe.drop(columns=to_drop)
    return dataframe



