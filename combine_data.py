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
        # Read the CSV into a DataFrame
        df = pd.read_csv(file)

        # Flatten the DataFrame if it has multiple rows/columns into a single row
        # You can sum, average, or just take the first row depending on your data
        # Here we flatten by taking the first row
        row_values = df.iloc[0].to_dict()  # convert first row to dict

        # Use the filename (without folder and extension) as the row index
        file_name = os.path.splitext(os.path.basename(file))[0]

        # Get last modified time
        last_modified_timestamp = os.path.getmtime(file)
        last_modified_dt = datetime.fromtimestamp(last_modified_timestamp)

        # Add last modified datetime as a column
        row_values["last_modified"] = last_modified_dt

        # Store in dict with filename as key
        combined_dict[file_name] = row_values


    # Convert the dict of dicts into a DataFrame
    combined_df = pd.DataFrame.from_dict(combined_dict, orient="index")

    combined_df.index.name = "CSV_File_NAME"
    combined_df.reset_index(inplace=True)

    # #drop rows without R2 or MAE and sort by last_modified
    # combined_df = combined_df.dropna(subset=["R2"])
    # combined_df.sort_values("last_modified", ascending=False, inplace=True)

    #drop rows without R2 or MAE and sort by last_modified
    combined_df = combined_df[combined_df["R2"].notna() | combined_df["Mean Absolute Error (MAE)"].notna()]
    combined_df.sort_values("last_modified", ascending=False, inplace=True)

    #drop columns that are empty in every row
    combined_df.dropna(axis=1, how="all", inplace=True)

    return combined_df
