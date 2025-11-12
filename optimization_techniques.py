#optimization_techniques.py
#will remove correlated features and
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import seaborn as sns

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



