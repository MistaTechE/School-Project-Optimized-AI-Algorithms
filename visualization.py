#visualization.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def visualization(dataframe):
    df = dataframe

    vars = ["dew", "severityScore", "windgust"]

    #summary statistics
    summary = df[vars].describe().T
    summary["skew"] = df[vars].skew()
    summary["kurtosis"] = df[vars].kurtosis()
    print(summary)

    #count of missing values
    print("\nMissing values:")
    print(df[vars].isna().sum())

    #histograms + KDE
    for v in vars:
        plt.figure(figsize=(6,3))
        sns.histplot(df[v].dropna(), kde=True)
        plt.title(f"{v} distribution")
        plt.tight_layout()
        plt.savefig(f"figures/{v}_hist.png", bbox_inches='tight')
        plt.close()

    #boxplots to show outliers
    plt.figure(figsize=(8,3))
    sns.boxplot(data=df[vars])
    plt.title("Boxplots: dew, severityScore, windgust")
    plt.tight_layout()
    plt.savefig("figures/boxplots_dew_severity_wind.png")
    plt.close()

    #correlations with target
    target = "healthRiskScore"  # adjust if different
    corrs = df[[*vars, target]].corr()[target].loc[vars]
    print("\nCorrelation with target (healthRiskScore):")
    print(corrs)

    #quick event analysis: high severity vs dew/windgust
    high_sev = df[df["severityScore"] >= df["severityScore"].quantile(0.90)]
    print("\nHigh-severity (top 10%) mean values:")
    print(high_sev[["dew","windgust","severityScore","healthRiskScore"]].mean())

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
        plt.savefig("figures/rolling_trends.png")
        plt.close()

