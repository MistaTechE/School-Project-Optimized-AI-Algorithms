#main.py
from combine_data import combine_csvs_to_dataframe
from whole_main import whole_main
from regularization_methods import regularized_rfr_CV_features_removed
from pop_up import popup
from datetime import datetime


#entry point for program to run
def main():
    #start time
    start_time = datetime.now()
    print("Program started at:", start_time)

    filepath = "data\Data-Table_1.csv"
    print("***** Welcome to the Urban Air Quality and Health Risk Prediction Program *****")
    popup()
    dataframe = whole_main(filepath)
    print()
    #print("***###*** Restarting program, using new datafame with less features ***###***")
    print("### Removing Low Importance Features ###")
    new_filepath = regularized_rfr_CV_features_removed(dataframe)
    print("***** Starting ensemble methods *****")
    print("###Residual Ensemble Random Forest")
    new_dataframe = whole_main(new_filepath)
    residual_ensemble_rfr(dataframe)
    #print("***###*** Running RFR models again after removing lower importance features ***###***")
    print("")
    #print("***** Welcome to the Urban Air Quality and Health Risk Prediction Program *****")
    #new_dataframe = whole_main(new_filepath, stuff)
    print()
    print("Mahalo Nui Loa for using the Urban Air Quality and Health Risk Prediction Program")
    print()
    print("Program Pau :)")

    #end time
    end_time = datetime.now()
    print()
    print()
    print("Program finished at:", end_time)

    #print elapsed time
    elapsed = end_time - start_time
    print("Elapsed time:", elapsed)

    #combining csv data so it’s easier to compare R2 and MAE
    folder_path = "data"
    combined_df = combine_csvs_to_dataframe(folder_path)
    #print(combined_df.head())
    #print(combined_df.tail())
    combined_df.to_csv(f"_ALL_csv_data_combined.csv", index=False)


if __name__ == "__main__":
    main()
