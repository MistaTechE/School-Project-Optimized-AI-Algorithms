#main program
#from ai_algo.py import ai_algo
from csv_loading import load_data

# Entry Point for program to run
def main():
    #TODO need to fix path because this only works on this machine
    df = load_data("data\Data-Table_1.csv")
    print(df.head())

if __name__ == "__main__":
    main()
