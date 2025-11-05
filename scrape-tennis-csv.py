"""
Script to download ATP tennis CSV files from the last decade
from Jeff Sackmann's tennis_atp GitHub repository.

Run this script on your local machine with internet access.
"""

import requests
import os
from datetime import datetime
import pandas as pd

def download_atp_data(output_dir="tennis_atp_data", start_year=None, end_year=None):
    """
    Download ATP tennis data from GitHub repository.
    
    Parameters:
    -----------
    output_dir : str
        Directory to save the downloaded CSV files
    start_year : int
        Starting year (default: current_year - 10)
    end_year : int
        Ending year (default: current_year)
    """
    
    # Get the current year
    current_year = datetime.now().year
    
    # Set default year range if not provided
    if start_year is None:
        start_year = current_year - 20
    if end_year is None:
        end_year = current_year
    
    # Base URL for the raw files on GitHub
    base_url = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # File patterns to download
    file_patterns = [
        "atp_matches_{year}.csv",
        
        # "atp_matches_amateur.csv",
        # "atp_players.csv",
        # "atp_rankings_00s.csv",
        # "atp_rankings_10s.csv",
        # "atp_rankings_20s.csv",
        # "atp_rankings_70s.csv",
        # "atp_rankings_80s.csv",
        # "atp_rankings_90s.csv",
        # "atp_rankings_current.csv"
    ]
    
    print(f"Downloading ATP tennis data from {start_year} to {end_year}...")
    print(f"Output directory: {output_dir}\n")
    
    downloaded_files = []
    
    # Download files for each year
    for year in range(start_year, end_year + 1):
        for pattern in file_patterns:
            filename = pattern.format(year=year)
            url = base_url + filename
            
            try:
                response = requests.get(url, timeout=30)
                
                if response.status_code == 200:
                    filepath = os.path.join(output_dir, filename)
                    with open(filepath, 'wb') as f:
                        f.write(response.content)
                    downloaded_files.append(filepath)
                    print(f"✓ Downloaded: {filename} ({len(response.content):,} bytes)")
                else:
                    print(f"✗ Not found: {filename} (Status: {response.status_code})")
                    
            except Exception as e:
                print(f"✗ Error downloading {filename}: {str(e)}")
    
    print(f"\n{'='*60}")
    print(f"Download complete! {len(downloaded_files)} files downloaded.")
    print(f"Files saved to: {os.path.abspath(output_dir)}")
    print(f"{'='*60}\n")
    
    return downloaded_files


def load_matches_data(output_dir="tennis_atp_data", start_year=None, end_year=None):
    """
    Load all matches data into a single pandas DataFrame.
    """
    current_year = datetime.now().year
    if start_year is None:
        start_year = current_year - 10
    if end_year is None:
        end_year = current_year
    
    all_matches = []
    
    for year in range(start_year, end_year + 1):
        filename = f"atp_matches_{year}.csv"
        filepath = os.path.join(output_dir, filename)
        
        if os.path.exists(filepath):
            try:
                df = pd.read_csv(filepath)
                all_matches.append(df)
                print(f"Loaded {len(df):,} matches from {year}")
            except Exception as e:
                print(f"Error loading {filename}: {e}")
    
    if all_matches:
        combined_df = pd.concat(all_matches, ignore_index=True)
        print(f"\nTotal matches loaded: {len(combined_df):,}")
        return combined_df
    else:
        print("No match data loaded.")
        return None


def load_rankings_data(output_dir="tennis_atp_data", start_year=None, end_year=None):
    """
    Load all rankings data into a single pandas DataFrame.
    """
    current_year = datetime.now().year
    if start_year is None:
        start_year = current_year - 10
    if end_year is None:
        end_year = current_year
    
    all_rankings = []
    
    for year in range(start_year, end_year + 1):
        filename = f"atp_rankings_{year}s.csv"
        filepath = os.path.join(output_dir, filename)
        
        if os.path.exists(filepath):
            try:
                df = pd.read_csv(filepath)
                all_rankings.append(df)
                print(f"Loaded {len(df):,} ranking entries from {year}")
            except Exception as e:
                print(f"Error loading {filename}: {e}")
    
    if all_rankings:
        combined_df = pd.concat(all_rankings, ignore_index=True)
        print(f"\nTotal ranking entries loaded: {len(combined_df):,}")
        return combined_df
    else:
        print("No ranking data loaded.")
        return None


if __name__ == "__main__":
    # Download the data
    downloaded_files = download_atp_data()
    
    # Optional: Load the data into pandas DataFrames
    if downloaded_files:
        print("\nExample: Loading matches data into pandas DataFrame...")
        matches_df = load_matches_data()
        
        if matches_df is not None:
            print("\nMatches DataFrame info:")
            print(matches_df.info())
            print("\nFirst few rows:")
            print(matches_df.head())