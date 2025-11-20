#combine_data.py

import pandas as pd
import glob
import os
from datetime import datetime

def combine_csvs_to_dataframe(folder_path, file_pattern="*.csv"):
    #use glob to join data
    csv_files = glob.glob(os.path.join(folder_path, file_pattern))

    combined_dict = {}

    for file in csv_files:
        #CSV into DataFrame
        df = pd.read_csv(file)
        #flatten the DataFrame into a single row
        row_values = df.iloc[0].to_dict()
        #filename to row
        file_name = os.path.splitext(os.path.basename(file))[0]

        #last modified time so we can see them in the order the program runs
        last_modified_timestamp = os.path.getmtime(file)
        last_modified_dt = datetime.fromtimestamp(last_modified_timestamp)
        row_values["last_modified"] = last_modified_dt
        combined_dict[file_name] = row_values

    #convert into DataFrame
    combined_df = pd.DataFrame.from_dict(combined_dict, orient="index")
    combined_df.index.name = "CSV_File_NAME"
    combined_df.reset_index(inplace=True)

    #drop rows without R2 or MAE and sort by last_modified
    #combined_df = combined_df[combined_df["Mean Absolute Error (MAE)"].notna() | combined_df["Mean R²"].notna() | combined_df["Mean MAE"].notna() | combined_df["R² Score"].notna() | combined_df["Best CV R²"].notna() | combined_df["R² Score/Mean R²"].notna()] #combined_df["R2"].notna() |
    #combined_df.sort_values("last_modified", ascending=False, inplace=True)

    columns_to_check = [
        "Mean Absolute Error (MAE)",
        "Mean R²",
        "Mean MAE",
        "R² Score",
        "Best CV R²",
        "R² Score/Mean R²"
    ]

    existing_cols = [c for c in columns_to_check if c in combined_df.columns]

    combined_df = combined_df[combined_df[existing_cols].notna().any(axis=1)]
    combined_df.sort_values("last_modified", ascending=False, inplace=True)

    #drop columns that are empty in every row
    combined_df.dropna(axis=1, how="all", inplace=True)

    return combined_df
