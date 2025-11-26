#shapley.py
import shap
import matplotlib.pyplot as plt

def shapley (best_model, dataframe):
    X_test = dataframe[['dew', 'severityScore']]
    explainer = shap.TreeExplainer(best_model)
    #SHAP values
    shap_values = explainer.shap_values(X_test)

    #feature importance + effect
    plt.figure(figsize=(8,6))
    shap.summary_plot(shap_values, X_test)
    plt.savefig("data/shap_summary_plot.png", bbox_inches="tight")

    #importance
    plt.figure(figsize=(8,6))
    shap.summary_plot(shap_values, X_test, plot_type="bar")
    plt.savefig("data/shap_bar_plot.png", bbox_inches="tight")

    #prediction force plot
    shap.initjs()
    force_plot = shap.force_plot(
        explainer.expected_value,
        shap_values[0, :],
        X_test.iloc[0, :]
    )

    shap.save_html("data/shap_force_plot_first_prediction.html", force_plot)

    print("SHAP analysis complete. Plots saved to /data/")