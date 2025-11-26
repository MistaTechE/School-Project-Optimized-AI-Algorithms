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


    #top 10% severityScore bar chart
    high_sev = df[df["severityScore"] >= df["severityScore"].quantile(0.90)]
    high_sev_mean_health = high_sev["healthRiskScore"].mean()
    overall_mean_health = df["healthRiskScore"].mean()
    print("Mean healthRiskScore (Top 10% severityScore):", high_sev_mean_health)
    print("Overall mean healthRiskScore:", overall_mean_health)
    means = [overall_mean_health, high_sev_mean_health]
    labels = ['Overall', 'Top 10% severityScore']
    plt.figure(figsize=(6,4))
    plt.bar(labels, means, color=['skyblue', 'salmon'])
    plt.ylabel('Mean healthRiskScore')
    plt.title('Comparison of Mean healthRiskScore')
    plt.ylim(df["healthRiskScore"].min()-0.5, df["healthRiskScore"].max()+0.5)
    plt.tight_layout()
    plt.savefig("data/mean_healthriskscore_comparison.png", bbox_inches='tight')


    #top 10% dew bar chart
    high_dew = df[df["dew"] >= df["dew"].quantile(0.90)]
    high_dew_mean_health = high_dew["healthRiskScore"].mean()
    overall_mean_health = df["healthRiskScore"].mean()
    print("Mean healthRiskScore (Top 10% dew):", high_dew_mean_health)
    print("Overall mean healthRiskScore:", overall_mean_health)
    means = [overall_mean_health, high_dew_mean_health]
    labels = ['Overall', 'Top 10% dew']
    plt.figure(figsize=(6,4))
    plt.bar(labels, means, color=['skyblue', 'salmon'])
    plt.ylabel('Mean healthRiskScore')
    plt.title('Comparison of Mean healthRiskScore')
    plt.ylim(df["healthRiskScore"].min() - 0.5, df["healthRiskScore"].max() + 0.5)
    plt.tight_layout()
    plt.savefig("data/mean_healthriskscore_top10_dew.png", bbox_inches='tight')


    #75th percentile for dew with severityScore boxplot
    dew_75 = df["dew"].quantile(0.75)
    high_dew = df[df["dew"] >= dew_75]
    mean_severity_high_dew = high_dew["severityScore"].mean()
    mean_severity_overall = df["severityScore"].mean()
    print(f"Mean severityScore for dew > 75th percentile: {mean_severity_high_dew:.2f}")
    print(f"Overall mean severityScore: {mean_severity_overall:.2f}")
    boxplot_data = [df["severityScore"], high_dew["severityScore"]]
    labels = ['Overall', 'High Dew (>75th percentile)']
    plt.figure(figsize=(8,5))
    plt.boxplot(boxplot_data, labels=labels, patch_artist=True,
            boxprops=dict(facecolor='lightgreen', color='black'),
            showfliers=True,
            medianprops=dict(color='red'),
            whiskerprops=dict(color='black'),
            capprops=dict(color='black'))
    plt.ylabel('severityScore')
    plt.title('Distribution of severityScore: Overall vs High Dew')
    plt.tight_layout()
    means = [mean_severity_overall, mean_severity_high_dew]
    plt.plot([1, 2], means, color='blue', marker='D', markersize=8, linestyle='-', label='Mean')
    plt.legend()
    plt.savefig("data/boxplot_severity_high_dew.png", bbox_inches='tight')




