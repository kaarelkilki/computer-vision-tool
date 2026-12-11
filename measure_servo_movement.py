"""
Measure servo movement time under different load conditions.

This script measures the time it takes for the servo to move from one angle to another.
The servo movement time depends on:
1. Travel distance (degrees)
2. Load (laser module mass)
3. Supply voltage

Outputs a CSV with timing for each movement.

Usage with AR0234 camera at 30 FPS (33.3 ms per frame):
  python measure_servo_movement.py --laser-port /dev/ttyACM0 --csv servo_movement_times.csv

Then review the video frame-by-frame using slow-motion (240 FPS) to verify physical timing.

Expected: 85-125 degrees should move in ~300-500 ms (9-15 frames at 30 FPS, 72-120 frames at 240 FPS)
"""

import argparse
import csv
import time
from datetime import datetime, timezone
from measurement import LaserController


def positive_float(value):
    number = float(value)
    if number <= 0:
        raise ValueError("must be positive")
    return number


parser = argparse.ArgumentParser(
    description="Measure servo movement time."
)
parser.add_argument("--laser-port", required=True, help="Serial port of servo/laser Arduino")
parser.add_argument("--csv", default="servo_movement_times.csv", help="CSV file to store results")
parser.add_argument("--iterations", type=int, default=10, help="Number of movements per angle pair")
parser.add_argument("--angle", type=int, choices=[angle for angle in range(85, 126) if angle != 100],
                    help="Test only this end angle (85-125, except 100); start angle is 100")
parser.add_argument("--settle-base", type=positive_float, default=0.3, help="Settle time base (s)")
parser.add_argument("--settle-per-degree", type=positive_float, default=0.01, help="Settle time per degree (s)")
args = parser.parse_args()

try:
    laser = LaserController(args.laser_port, 
                          settle_base_s=args.settle_base,
                          settle_per_degree_s=args.settle_per_degree)
except Exception as e:
    raise SystemExit(f"Error: Could not connect to laser controller: {e}")

print("Servo Movement Time Measurement")
print("=" * 60)
print(f"Port: {args.laser_port}")
print(f"Settle time: {args.settle_base} + {args.settle_per_degree} * degrees")
print(f"Iterations per angle pair: {args.iterations}")
print("\nMeasuring servo movement times...")

results = []

# Test typical servo movements: short, medium, long
angle_pairs = [
    (100, 105),  # 5 degrees
    (100, 110),  # 10 degrees
    (100, 120),  # 20 degrees
    (100, 125),  # 25 degrees
]
if args.angle is not None:
    angle_pairs = [(100, args.angle)]

for start_angle, end_angle in angle_pairs:
    distance = abs(end_angle - start_angle)
    print(f"\nTesting {distance}° movement ({start_angle}° → {end_angle}°)")
    
    for iteration in range(args.iterations):
        try:
            # Move to start position
            laser.aim(start_angle, False)
            time.sleep(0.5)
            
            # Measure movement time
            t_start = time.perf_counter()
            laser.aim(end_angle, False)
            t_end = time.perf_counter()
            movement_time_s = t_end - t_start
            movement_time_ms = movement_time_s * 1000
            
            results.append({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "start_angle": start_angle,
                "end_angle": end_angle,
                "distance_degrees": distance,
                "movement_time_ms": f"{movement_time_ms:.2f}",
                "iteration": iteration + 1
            })
            
            print(f"  Iteration {iteration + 1}: {movement_time_ms:.1f} ms")
            
        except RuntimeError as e:
            print(f"  Error: {e}")

try:
    laser.laser_off()
    laser.close()
except:
    pass

# Write results
with open(args.csv, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=[
        "timestamp_utc", "start_angle", "end_angle", "distance_degrees", 
        "movement_time_ms", "iteration"
    ])
    writer.writeheader()
    writer.writerows(results)

# Calculate statistics
if results:
    print("\n" + "=" * 60)
    print("SERVO MOVEMENT STATISTICS")
    print("=" * 60)
    
    for distance in sorted({abs(end - start) for start, end in angle_pairs}):
        times = [float(r["movement_time_ms"]) for r in results 
                 if int(r["distance_degrees"]) == distance]
        if times:
            print(f"\n{distance}° movement:")
            print(f"  Average: {sum(times) / len(times):.1f} ms")
            print(f"  Min:     {min(times):.1f} ms")
            print(f"  Max:     {max(times):.1f} ms")
            print(f"  Frames (30 FPS): {sum(times) / len(times) / 33.3:.1f}")
            print(f"  Frames (240 FPS): {sum(times) / len(times) / 4.17:.1f}")

print(f"\nResults saved to: {args.csv}")
print("=" * 60)
