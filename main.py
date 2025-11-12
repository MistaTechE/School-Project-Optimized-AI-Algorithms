#main.py
from random_forest import rfr
from csv_loading import load_data, data_inspection
from define_target_features import define_model
from regularization_methods import regularized_random_forest_CV, cross_val_rfr #, regularized_random_forest_CV_larger_leaf_node, regularized_random_forest_CV_more_trees

# Entry Point for program to run
def main():
    #TODO need to fix path because this only works on this machine
    #load csv
    print("###Loading Data:")
    df = load_data("data\Data-Table_1.csv")
    #check out and fix data
    print("###Data Inspection:")
    dataframe = data_inspection(df)
    #train model
    print("###Training Model:")
    X_train, y_train, X_test, y_test, features = define_model(dataframe)
    #run and test model
    print("###Random Forest Regression")
    rfr(X_train, y_train, X_test, y_test, features)
    print("###Cross-validated RFR")
    cross_val_rfr(dataframe)
    print("###Regularized Random Forest with CV")
    regularized_random_forest_CV(dataframe)
    #print("### More Trees RRF with CV")
    #regularized_random_forest_CV_more_trees(dataframe)
    #print("### Larger leaf nodes")
    #regularized_random_forest_CV_larger_leaf_node(dataframe)
    print("Program Pau")

if __name__ == "__main__":
    main()
