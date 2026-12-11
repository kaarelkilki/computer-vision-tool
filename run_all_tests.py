"""
Automated testing runner: Execute all three test categories and generate reports.

This script orchestrates the full testing workflow:
1. FPS/latency measurement
2. Detection quality under three lighting conditions
3. Safety mechanism verification

Usage:
  python run_all_tests.py --video-uniform test_uniform.mp4 \
                          --video-harsh test_harsh.mp4 \
                          --video-dim test_dim.mp4 \
                          --video-safety test_hand.mp4 \
                          --laser-port /dev/ttyACM0
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path


def run_command(cmd, description):
    """Run a command and report status."""
    print(f"\n{'=' * 70}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'=' * 70}")
    
    try:
        result = subprocess.run(cmd, check=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed with exit code {e.returncode}")
        return False
    except Exception as e:
        print(f"✗ Error running {description}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Run all tests and generate reports."
    )
    parser.add_argument("--video-uniform", required=True, 
                       help="Video file for uniform lighting test")
    parser.add_argument("--video-harsh", required=True,
                       help="Video file for harsh lighting test")
    parser.add_argument("--video-dim", required=True,
                       help="Video file for dim lighting test")
    parser.add_argument("--video-safety", required=True,
                       help="Video file for safety mechanism test")
    parser.add_argument("--laser-port",
                       help="Serial port of laser/servo Arduino")
    parser.add_argument("--use-tensorrt", action="store_true",
                       help="Use TensorRT models for FPS test")
    parser.add_argument("--fps-frames", type=int, default=100,
                       help="Number of frames for FPS test")
    parser.add_argument("--output-dir", default="test_results",
                       help="Directory to save results")
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    os.chdir(output_dir)

    print("=" * 70)
    print("AUTOMATED TESTING SUITE")
    print("=" * 70)
    print(f"Output directory: {output_dir.absolute()}")

    results = {}

    # 1. FPS and latency test
    print("\n\n### PHASE 1: FPS AND LATENCY MEASUREMENT ###")
    fps_csv = "fps_and_latency.csv"
    fps_cmd = [
        "python", "../measure_fps_and_latency.py",
        "--source", args.video_uniform,
        "--frames", str(args.fps_frames),
        "--csv", fps_csv
    ]
    if args.use_tensorrt:
        fps_cmd.append("--use-tensorrt")
    results["fps"] = run_command(fps_cmd, "FPS/Latency measurement")

    # 2. Detection quality tests
    print("\n\n### PHASE 2: DETECTION QUALITY TESTS ###")
    quality_csv = "detection_quality.csv"
    
    for video, condition in [
        (args.video_uniform, "uniform"),
        (args.video_harsh, "harsh"),
        (args.video_dim, "dim")
    ]:
        cmd = [
            "python", "../measure_detection_quality.py",
            "--video", video,
            "--condition", condition,
            "--csv", quality_csv
        ]
        results[f"quality_{condition}"] = run_command(
            cmd, 
            f"Detection quality ({condition} lighting)"
        )

    # 3. Servo movement measurement
    if args.laser_port:
        print("\n\n### PHASE 3: SERVO MOVEMENT MEASUREMENT ###")
        servo_csv = "servo_movement_times.csv"
        cmd = [
            "python", "../measure_servo_movement.py",
            "--laser-port", args.laser_port,
            "--csv", servo_csv
        ]
        results["servo"] = run_command(cmd, "Servo movement timing")

        # 4. Safety mechanism verification
        print("\n\n### PHASE 4: SAFETY MECHANISM VERIFICATION ###")
        safety_csv = "safety_verification.csv"
        cmd = [
            "python", "../verify_safety_mechanism.py",
            "--laser-port", args.laser_port,
            "--video", args.video_safety,
            "--csv", safety_csv
        ]
        results["safety"] = run_command(cmd, "Safety mechanism verification")

    # 5. Generate Table 4.1
    print("\n\n### PHASE 5: REPORT GENERATION ###")
    cmd = [
        "python", "../generate_table_4_1.py",
        "--quality-csv", quality_csv,
        "--fps-csv", fps_csv,
        "--output-csv", "table_4_1.csv",
        "--output-md", "table_4_1.md"
    ]
    results["report"] = run_command(cmd, "Table 4.1 generation")

    # Print summary
    print("\n\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    for test, success in results.items():
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{status}: {test}")

    total = len(results)
    passed = sum(1 for v in results.values() if v)
    print(f"\nTotal: {passed}/{total} tests passed")
    print("=" * 70)

    if passed == total:
        print("\n✓ All tests completed successfully!")
        print(f"\nResults saved to: {output_dir.absolute()}")
        print("\nGenerated files:")
        for f in output_dir.glob("*.csv"):
            print(f"  - {f.name}")
        for f in output_dir.glob("*.md"):
            print(f"  - {f.name}")
        return 0
    else:
        print(f"\n✗ {total - passed} tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
