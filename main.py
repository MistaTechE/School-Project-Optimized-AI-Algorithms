#main.py
from random_forest import rfr
from csv_loading import load_data, data_inspection
from define_target_features import define_model
from regularization_methods import regularized_random_forest

# Entry Point for program to run
def main():
    #TODO need to fix path because this only works on this machine
    #load csv
    df = load_data("data\Data-Table_1.csv")
    #check out and fix data
    dataframe = data_inspection(df)
    #train model
    X_train, y_train, X_test, y_test, features = define_model(dataframe)
    #run and test model
    scores = rfr(X_train, y_train, X_test, y_test, features, dataframe)
    regularized_random_forest(X_train, y_train, X_test, y_test, features, dataframe)

if __name__ == "__main__":
    main()
