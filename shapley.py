#shapley.py
import shap
import matplotlib.pyplot as plt
import os

def shapley (best_model, dataframe):
    print("Starting shapley")
    #so it will work in the virtual machine
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"
    os.environ["JOBLIB_START_METHOD"] = "forkserver" if os.name != "nt" else "spawn"
    os.environ["PYTHONWARNINGS"] = "ignore"
    os.environ["JOBLIB_TEMP_FOLDER"] = "C:/TempJoblib"
    os.makedirs("C:/TempJoblib", exist_ok=True)


    #X_test = dataframe[['dew', 'severityScore']]

    #select all columns except the target
    X_test = dataframe.drop(columns=["healthRiskScore"])

    #KernelExplainer background distribution
    sample_X = X_test.sample(50, random_state=42)

    #explainer = shap.TreeExplainer(best_model)

    #KernelExplainer works with ANY model
    explainer = shap.KernelExplainer(best_model.predict, sample_X)

    #SHAP values
    shap_values = explainer.shap_values(X_test)

    print("starting feature importance")
    #feature importance + effect plot
    plt.figure(figsize=(8,6))
    shap.summary_plot(shap_values, X_test)
    plt.savefig("data/shap_summary_plot.png", bbox_inches="tight")

    #importance bar chart
    plt.figure(figsize=(8,6))
    shap.summary_plot(shap_values, X_test, plot_type="bar")
    plt.savefig("data/shap_bar_chart.png", bbox_inches="tight")


    print("starting force plot")
    #prediction force plot
    shap.initjs()
    force_plot = shap.force_plot(
        explainer.expected_value,
        shap_values[0, :],
        X_test.iloc[0, :]
    )

    shap.save_html("data/shap_force_plot_first_prediction.html", force_plot)

    print("SHAP analysis complete. Plots saved to data/shap_force_plot_first_prediction.html")






