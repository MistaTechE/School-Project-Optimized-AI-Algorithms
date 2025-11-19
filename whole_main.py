#whole_main.py
from random_forest import rfr
from csv_loading import load_data, data_inspection
from define_target_features import define_model
from optimization_techniques import cross_val_rfr
from regularization_methods import regularized_random_forest_CV, regularized_random_forest_CV_recs  #, regularized_random_forest_CV_larger_leaf_node, regularized_random_forest_CV_more_trees
from ensemble_learning_techniques import residual_ensemble_rfr, bagging_different_seeds

def whole_main(filepath, stuff=''):
    #TODO need to fix path because this only works on this machine
    #load csv
    print("###Loading Data:")
    df = load_data(filepath)
    #check out and fix data
    print("###Data Inspection:")
    dataframe = data_inspection(df, stuff)
    #train model
    print("###Training Model:")
    X_train, y_train, X_test, y_test, features = define_model(dataframe)
    #run and test model
    print("###Random Forest Regression")
    rfr(X_train, y_train, X_test, y_test, features, stuff)
    print("***** Starting optimization methods *****")
    print("###Cross-validated RFR")
    cross_val_rfr(dataframe, stuff)
    print("***** Starting Regularization methods *****")
    print("###Regularized Random Forest with CV")
    regularized_random_forest_CV(dataframe, stuff)
    print("###Optimizaing Random Forest using recs from prior CV")
    regularized_random_forest_CV_recs(dataframe, stuff)
    #print("### More Trees RRF with CV")
    #regularized_random_forest_CV_more_trees(dataframe)
    #print("### Larger leaf nodes")
    #regularized_random_forest_CV_larger_leaf_node(dataframe)
    print("***** Starting ensemble methods *****")
    print("###Residual Ensemble Random Forest")
    #TODO ADD STUFF INSIDE RESIDUAL
    residual_ensemble_rfr(dataframe, stuff)
    print("###Random Forest using different seeds for five models")
    bagging_different_seeds(dataframe, stuff)
    print()
    print("Mahalo Nui Loa for using the Urban Air Quality and Health Risk Prediction Program")
    print()
    print("Program Pau :)")
    return dataframe