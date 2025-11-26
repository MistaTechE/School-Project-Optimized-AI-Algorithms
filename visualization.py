#visualization.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from scipy.stats import zscore
from sklearn.cluster import KMeans

def visualization(dataframe):
    df = dataframe

    vars = ["dew", "severityScore", "healthRiskScore"]

    #summary statistics
    summary = df[vars].describe().T
    summary["skew"] = df[vars].skew()
    summary["kurtosis"] = df[vars].kurtosis()
    print(summary)
    summary.to_csv("data/summary_statistics.csv")

    #count of missing values
    print("\nMissing values:")
    print(df[vars].isna().sum())

    #histograms + KDE
    for v in vars:
        plt.figure(figsize=(6,3))
        sns.histplot(df[v].dropna(), kde=True)
        plt.title(f"{v} distribution")
        plt.tight_layout()
        plt.savefig(f"data/{v}_hist.png", bbox_inches='tight')
        plt.close()

    #boxplots to show outliers
    plt.figure(figsize=(8,3))
    sns.boxplot(data=df[vars])
    plt.title("Boxplots: dew, severityScore, healthRiskScore")
    plt.tight_layout()
    plt.savefig("data/boxplots_dew_severity_healthRiskScore.png")
    plt.close()

    #correlations with target
    target = "healthRiskScore"
    corrs = df[vars].corr()[target].drop(target)
    print("\nCorrelation with target (healthRiskScore):")
    print(corrs)

    #quick event analysis: high severity vs dew
    high_sev = df[df["severityScore"] >= df["severityScore"].quantile(0.90)]
    print("\nHigh-severity (top 10%) mean values:")
    print(high_sev[["dew","severityScore","healthRiskScore"]].mean())

    #time trend (if you have a datetime column)
    if "datetimeEpoch" in df.columns or "datetime" in df.columns:
        #convert epoch if present
        if "datetimeEpoch" in df.columns:
            df["datetime"] = pd.to_datetime(df["datetimeEpoch"], unit='s')
        else:
            df["datetime"] = pd.to_datetime(df["datetime"])
        #rolling mean example for trend
        df.set_index("datetime", inplace=True)
        df[["dew","severityScore","windgust"]].rolling("7D").mean().plot(figsize=(10,4))
        plt.title("7-day rolling mean of dew, severityScore, windgust")
        plt.tight_layout()
        plt.savefig("data/rolling_trends.png")
        plt.close()

    #pairwise relationships
    sns.pairplot(df[["dew","severityScore","healthRiskScore"]])
    plt.savefig("data/pairplot.png")
    plt.close()

    #correlation heatmap
    sns.heatmap(df[["dew","severityScore","healthRiskScore"]].corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.savefig("data/correlation_heatmap.png")
    plt.close()

    #violin plot
    sns.violinplot(data=df[["dew"]])
    plt.title("Violin Plot: Dew")
    plt.savefig("data/dew_violin_plot.png")
    plt.close()
    sns.violinplot(data=df[["severityScore","healthRiskScore"]])
    plt.title("SeverityScore, HealthRiskScore")
    plt.savefig("data/ss_hrs_violin_plot.png")
    plt.close()



    stats.probplot(df["healthRiskScore"].dropna(), dist="norm", plot=plt)
    plt.title("QQ-Plot HealthRiskScore")
    plt.savefig("data/qq_healthRiskScore.png")
    plt.close()

    #two predictors affecting the target:
    sns.scatterplot(data=df, x="dew", y="severityScore", hue="healthRiskScore", palette="coolwarm")
    plt.title("Dew vs SeverityScore colored by HealthRiskScore")
    plt.savefig("data/dew_severity_healthRisk.png")
    plt.close()

    #outlier detection
    df['dew_z'] = zscore(df['dew'].dropna())
    sns.scatterplot(data=df, x="dew", y="healthRiskScore", hue=(df['dew_z'].abs() > 3))
    plt.title("Outlier detection in Dew vs HealthRiskScore")
    plt.savefig("data/outliers_dew_healthRisk.png")
    plt.close()

    #kmeans clustering to identify patterns
    kmeans = KMeans(n_clusters=3, random_state=0).fit(df[["dew","severityScore"]].dropna())
    df['cluster'] = kmeans.labels_
    sns.scatterplot(data=df, x='dew', y='severityScore', hue='cluster')
    plt.title("Clustering Dew vs SeverityScore")
    plt.savefig("data/clusters.png")
    plt.close()













