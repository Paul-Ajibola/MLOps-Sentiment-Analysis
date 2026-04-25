import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
import yaml
import logging

# logging configure

logger = logging.getLogger('data_ingestion')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)


def load_data(data_url: str) -> pd.DataFrame:
    """Loads a CSV file from a URL and returns a pandas DataFrame."""
    try:
        df = pd.read_csv(data_url)
        return df
    except pd.errors.ParserError as e:
        print(f"Error: Failed to parse the CSV file from {data_url}.")
        print(e)
        raise
    except Exception as e:
        print(f"Error: An unexpected error occurred while loading the data.")
        print(e)
        raise

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Initial cleaning: drops IDs, filters specific sentiments, and encodes them."""
    try:
        # Drop unnecessary column
        df.drop(columns=['tweet_id'], inplace=True)
        
        # Filter for only happiness and sadness sentiments
        final_df = df[df['sentiment'].isin(['happiness', 'sadness'])]
        
        # Binary encoding: happiness = 1, sadness = 0
        final_df['sentiment'].replace({'happiness': 1, 'sadness': 0}, inplace=True)
        
        return final_df
    except KeyError as e:
        print(f"Error: Missing column {e} in the dataframe.")
        raise
    except Exception as e:
        print(f"Error: An unexpected error occurred during preprocessing.")
        print(e)
        raise

def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, data_path: str) -> None:
    """Creates a 'raw' folder and saves the train/test splits as CSVs."""
    try:
        # Create the path for the 'raw' data folder
        data_path = os.path.join(data_path, 'raw')
        
        # Build the directory if it doesn't exist
        os.makedirs(data_path, exist_ok=True)
        
        # Save the dataframes to CSV
        train_data.to_csv(os.path.join(data_path, "train.csv"), index=False)
        test_data.to_csv(os.path.join(data_path, "test.csv"), index=False)
        
    except Exception as e:
        print(f"Error: An unexpected error occurred while saving the data.")
        print(e)
        raise

def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, data_path: str) -> None:
    """Creates a 'raw' folder and saves the train/test splits as CSVs."""
    try:
        # Create the path for the 'raw' data folder
        data_path = os.path.join(data_path, 'raw')
        
        # Build the directory if it doesn't exist
        os.makedirs(data_path, exist_ok=True)
        
        # Save the dataframes to CSV
        train_data.to_csv(os.path.join(data_path, "train.csv"), index=False)
        test_data.to_csv(os.path.join(data_path, "test.csv"), index=False)
        
    except Exception as e:
        print(f"Error: An unexpected error occurred while saving the data.")
        print(e)
        raise

def main():
    try:
        # Use the URL we found earlier
        data_url = 'https://raw.githubusercontent.com/entbappy/Branching-tutorial/refs/heads/master/tweet_emotions.csv'
        
        # 1. Load
        df = load_data(data_url)
        
        # 2. Clean/Filter
        final_df = preprocess_data(df)
        
        # 3. Split (80% Training, 20% Testing)
        train_data, test_data = train_test_split(final_df, test_size=0.2, random_state=42)
        
        # 4. Save to 'data/raw'
        save_data(train_data, test_data, data_path='data')
        
    except Exception as e:
        print(f"Error: {e}")
        print("Failed to complete the data ingestion process.")

if __name__ == '__main__':
    main()

