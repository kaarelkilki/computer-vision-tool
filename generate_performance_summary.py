"""
Script to analyze and summarize performance metrics from CSV files:
- fps_results.csv
- fps_tensorrt.csv
- servo_movement_times.csv
"""
import pandas as pd
import numpy as np

df_pt = pd.read_csv('fps_results.csv')
df_trt = pd.read_csv('fps_tensorrt.csv')
df_servo = pd.read_csv('servo_movement_times.csv')

print("--- PyTorch (all 100 vs warm 99) ---")
for label, df in [("All 100", df_pt), ("Warm (frames 2-100)", df_pt.iloc[1:])]:
    print(label)
    for col in ['time_capture_ms', 'time_safety_yolo_ms', 'time_plant_yolo_ms', 'time_weed_detection_ms', 'time_total_ms', 'fps']:
        print(
            f"  {col}: mean={df[col].mean():.2f}, median={df[col].median():.2f}, sd={df[col].std():.2f}, min={df[col].min():.2f}, max={df[col].max():.2f}")

print("\n--- TensorRT (all 100 vs warm 99) ---")
for label, df in [("All 100", df_trt), ("Warm (frames 2-100)", df_trt.iloc[1:])]:
    print(label)
    for col in ['time_capture_ms', 'time_safety_yolo_ms', 'time_plant_yolo_ms', 'time_weed_detection_ms', 'time_total_ms', 'fps']:
        print(
            f"  {col}: mean={df[col].mean():.2f}, median={df[col].median():.2f}, sd={df[col].std():.2f}, min={df[col].min():.2f}, max={df[col].max():.2f}")

print("\n--- Servo movement times by distance_degrees ---")
print(df_servo.groupby('distance_degrees')['movement_time_ms'].agg(
    ['count', 'mean', 'std', 'min', 'max']))
print(df_servo[['distance_degrees', 'movement_time_ms']].corr())
# linear fit
slope, intercept = np.polyfit(
    df_servo['distance_degrees'], df_servo['movement_time_ms'], 1)
print(f"Servo linear fit: time_ms = {intercept:.2f} + {slope:.2f} * deg")
