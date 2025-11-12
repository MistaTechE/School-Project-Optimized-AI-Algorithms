#main.py
from whole_main import whole_main
from regularization_methods import regularized_rfr_CV_features_removed
# Entry Point for program to run
def main():
    filepath = "data\Data-Table_1.csv"
    print("***** Welcome to the Urban Air Quality and Health Risk Prediction Program *****")
    dataframe = whole_main(filepath)
    new_filepath, stuff = regularized_rfr_CV_features_removed(dataframe)
    print("***###*** Running RFR models again after removing lower importance features ***###***")
    #TODO need to add stuff to the path so that each iteration doesn't erase the previous models data
    new_dataframe = whole_main(new_filepath, stuff)


if __name__ == "__main__":
    main()
