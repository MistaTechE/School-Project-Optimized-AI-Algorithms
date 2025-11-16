#main.py
from whole_main import whole_main
from regularization_methods import regularized_rfr_CV_features_removed
from pop_up import popup

#entry point for program to run
def main():
    filepath = "data\Data-Table_1.csv"
    print("***** Welcome to the Urban Air Quality and Health Risk Prediction Program *****")
    # Example usage:
    popup()
    dataframe = whole_main(filepath)
    print("### Removing Low Importance Features ###")
    new_filepath, stuff = regularized_rfr_CV_features_removed(dataframe)
    print("***###*** Running RFR models again after removing lower importance features ***###***")
    print("")
    print("***** Welcome to the Urban Air Quality and Health Risk Prediction Program *****")
    new_dataframe = whole_main(new_filepath, stuff)


if __name__ == "__main__":
    main()
