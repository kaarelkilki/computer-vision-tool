"""
Script to read and display basic information about CSV files:
- fps_results.csv
- fps_tensorrt.csv
- servo_movement_times.csv
"""
import pandas as pd

for name in ['fps_results.csv', 'fps_tensorrt.csv', 'servo_movement_times.csv']:
    print(f"=== {name} ===")
    df = pd.read_csv(name)
    print(df.head())
    print(df.info())
    print(df.describe())
    print()
