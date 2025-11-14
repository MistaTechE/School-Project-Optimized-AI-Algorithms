#main.py
from whole_main import whole_main
from regularization_methods import regularized_rfr_CV_features_removed
from ensemble_learning_techniques import use_multiple
# Entry Point for program to run
def main():
    filepath = "data\Data-Table_1.csv"
    print("***** Welcome to the Urban Air Quality and Health Risk Prediction Program *****")
    dataframe = whole_main(filepath)
    new_filepath, stuff = regularized_rfr_CV_features_removed(dataframe)
    print("***###*** Running RFR models again after removing lower importance features ***###***")
    #TODO comment out when calling from ensemble
    new_dataframe = whole_main(new_filepath, stuff)
    #new_dataframe = use_multiple(new_filepath, stuff)


if __name__ == "__main__":
    main()
