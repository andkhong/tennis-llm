"""
Simple script to get ATP tennis data using git clone
This is the most reliable method.
"""

import subprocess
import os
import pandas as pd
from glob import glob

def clone_and_extract_data(target_dir="tennis_atp_data"):
    """
    Clone the repository and extract last decade's CSV files.
    """
    repo_url = "https://github.com/JeffSackmann/tennis_atp.git"
    repo_dir = "tennis_atp_repo"
    
    print("Step 1: Cloning repository...")
    try:
        # Remove existing directory if it exists
        if os.path.exists(repo_dir):
            subprocess.run(["rm", "-rf", repo_dir], check=True)
        
        # Clone the repository
        subprocess.run(["git", "clone", repo_url, repo_dir], check=True)
        print("✓ Repository cloned successfully\n")
        
    except subprocess.CalledProcessError as e:
        print(f"✗ Error cloning repository: {e}")
        return None
    
    print("Step 2: Extracting CSV files from last decade...")
    
    # Create target directory
    os.makedirs(target_dir, exist_ok=True)
    
    # Get current year and calculate range
    from datetime import datetime
    current_year = datetime.now().year
    start_year = current_year - 10
    
    # Find and copy relevant CSV files
    csv_files = glob(f"{repo_dir}/*.csv")
    copied_files = []
    
    for csv_file in csv_files:
        filename = os.path.basename(csv_file)
        
        # Check if file is from last decade
        if "matches" in filename or "rankings" in filename:
            # Extract year from filename
            try:
                if "matches" in filename:
                    year = int(filename.split("_")[2].split(".")[0])
                elif "rankings" in filename:
                    year = int(filename.split("_")[2].replace("s.csv", ""))
                
                if start_year <= year <= current_year:
                    target_path = os.path.join(target_dir, filename)
                    subprocess.run(["cp", csv_file, target_path], check=True)
                    copied_files.append(filename)
                    print(f"✓ Copied: {filename}")
            except:
                pass
    
    print(f"\n✓ Extracted {len(copied_files)} files to {target_dir}/")
    
    # Clean up cloned repo
    subprocess.run(["rm", "-rf", repo_dir], check=True)
    
    return copied_files


if __name__ == "__main__":
    print("ATP Tennis Data Downloader")
    print("="*50 + "\n")
    
    files = clone_and_extract_data()
    
    if files:
        print("\n" + "="*50)
        print("SUCCESS! You can now load the data with pandas:")
        print("\nimport pandas as pd")
        print("df = pd.read_csv('tennis_atp_data/atp_matches_2024.csv')")