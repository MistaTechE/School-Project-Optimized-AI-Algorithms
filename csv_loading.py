#csv_loading.py
import pandas as pd

def load_data(path):
    #load csv
    df = pd.read_csv(path)
    return df