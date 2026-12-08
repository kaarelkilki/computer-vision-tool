""" Module to convert YOLOv8 model to TensorRT engine for Jetson devices. """
import torch
from ultralytics import YOLO

# 1. Load model (on computer .pt, on Jetson later .engine)
model = YOLO('potato_plant_v1.pt')

# 2. Choose device for conversion: 0 for GPU (CUDA), 'cpu' for CPU
device_to_use = 0 if torch.cuda.is_available() else 'cpu'
print(f"Kasutan konverteerimiseks seadet: {device_to_use}")

# 3. Export the model to TensorRT (.engine) format
if device_to_use == 0:
    print("Konverteerin TensorRT (.engine) formaati...")
    model.export(format='engine', dynamic=True, device=device_to_use)
else:
    print("CUDA pole saadaval. Windowsis testimiseks pole .engine faili vaja.")
    print("Jetsoni jaoks konverteerimiseks jooksuta seda faili otse Jetsoni peal!")
