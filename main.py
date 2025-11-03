#main program
#from ai_algo.py import ai_algo
from csv_loading import load_data, data_inspection

# Entry Point for program to run
def main():
    #TODO need to fix path because this only works on this machine
    df = load_data("data\Data-Table_1.csv")
    data_inspection(df)

if __name__ == "__main__":
    main()
