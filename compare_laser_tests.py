"""Create descriptive comparisons of the two laser measurement logs."""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REQUIRED = {
    "timestamp_utc", "calibration_points_px", "calibration_width_mm",
    "calibration_height_mm", "target_x_mm", "target_y_mm", "laser_x_mm",
    "laser_y_mm", "error_x_mm", "error_y_mm", "distance_mm", "servo_angle",
}
NUMERIC = REQUIRED - {"timestamp_utc", "calibration_points_px"}
SUMMARY_FIELDS = [
    "lahendus", "mootmisi", "keskmine_mm", "mediaan_mm", "standardhalve_mm",
    "min_mm", "p95_mm", "max_mm", "kuni_2mm_arv", "kuni_2mm_protsent",
    "keskmine_x_viga_mm", "keskmine_y_viga_mm", "valjaspool_kalibreerimisala",
]
CALIBRATION_FIELDS = [
    "lahendus", "kalibreerimispunktid_px", "laius_mm", "korgus_mm",
    "esimene_aeg_utc", "viimane_aeg_utc", "mootmisi", "keskmine_mm",
    "mediaan_mm", "nurga_min", "nurga_max", "valjaspool_kalibreerimisala",
]


def load_measurements(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not REQUIRED.issubset(reader.fieldnames):
            missing = REQUIRED - set(reader.fieldnames or [])
            raise ValueError(f"{path}: missing required columns: {', '.join(sorted(missing))}")
        rows = []
        for line, row in enumerate(reader, 2):
            if None in row or not row["timestamp_utc"] or not row["calibration_points_px"]:
                raise ValueError(f"{path}:{line}: incomplete or malformed row")
            try:
                values = {key: float(row[key]) for key in NUMERIC}
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line}: invalid or missing numeric value") from error
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"{path}:{line}: numeric values must be finite")
            if values["calibration_width_mm"] <= 0 or values["calibration_height_mm"] <= 0:
                raise ValueError(f"{path}:{line}: calibration dimensions must be positive")
            dx = values["laser_x_mm"] - values["target_x_mm"]
            dy = values["laser_y_mm"] - values["target_y_mm"]
            if not (math.isclose(dx, values["error_x_mm"], abs_tol=1e-6)
                    and math.isclose(dy, values["error_y_mm"], abs_tol=1e-6)
                    and math.isclose(math.hypot(dx, dy), values["distance_mm"], abs_tol=1e-6)):
                raise ValueError(f"{path}:{line}: coordinates and recorded errors disagree")
            width, height = values["calibration_width_mm"], values["calibration_height_mm"]
            outside = any(
                not (0 <= values[f"{point}_x_mm"] <= width
                     and 0 <= values[f"{point}_y_mm"] <= height)
                for point in ("target", "laser")
            )
            rows.append({**values, "timestamp_utc": row["timestamp_utc"],
                         "calibration_points_px": row["calibration_points_px"],
                         "outside": outside})
    if not rows:
        raise ValueError(f"{path}: no measurements")
    return rows


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def fmt(value):
    return f"{value:.3f}"


def summary(label, rows):
    distances = [row["distance_mm"] for row in rows]
    count = sum(value <= 2 for value in distances)
    return {
        "lahendus": label, "mootmisi": len(rows),
        "keskmine_mm": fmt(statistics.mean(distances)),
        "mediaan_mm": fmt(statistics.median(distances)),
        "standardhalve_mm": fmt(statistics.stdev(distances)) if len(rows) > 1 else "",
        "min_mm": fmt(min(distances)), "p95_mm": fmt(percentile(distances, 0.95)),
        "max_mm": fmt(max(distances)), "kuni_2mm_arv": count,
        "kuni_2mm_protsent": fmt(100 * count / len(rows)),
        "keskmine_x_viga_mm": fmt(statistics.mean(row["error_x_mm"] for row in rows)),
        "keskmine_y_viga_mm": fmt(statistics.mean(row["error_y_mm"] for row in rows)),
        "valjaspool_kalibreerimisala": sum(row["outside"] for row in rows),
    }


def calibration_summaries(label, rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["calibration_points_px"], row["calibration_width_mm"],
               row["calibration_height_mm"])
        groups[key].append(row)
    result = []
    for (points, width, height), group in groups.items():
        distances = [row["distance_mm"] for row in group]
        result.append({
            "lahendus": label, "kalibreerimispunktid_px": points,
            "laius_mm": fmt(width), "korgus_mm": fmt(height),
            "esimene_aeg_utc": min(row["timestamp_utc"] for row in group),
            "viimane_aeg_utc": max(row["timestamp_utc"] for row in group),
            "mootmisi": len(group), "keskmine_mm": fmt(statistics.mean(distances)),
            "mediaan_mm": fmt(statistics.median(distances)),
            "nurga_min": fmt(min(row["servo_angle"] for row in group)),
            "nurga_max": fmt(max(row["servo_angle"] for row in group)),
            "valjaspool_kalibreerimisala": sum(row["outside"] for row in group),
        })
    return result


def write_table(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, default=ROOT / "laser_fixed_tests.csv")
    parser.add_argument("--servo", type=Path, default=ROOT / "laser_tests.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "laser_comparison")
    args = parser.parse_args()
    output_paths = [args.output_dir / "laser_comparison.csv",
                    args.output_dir / "calibration_groups.csv"]
    if {path.resolve() for path in output_paths} & {args.fixed.resolve(), args.servo.resolve()}:
        parser.error("Output files must not overwrite input files.")
    if args.fixed.resolve() == args.servo.resolve():
        parser.error("Fixed and servo inputs must be different files.")
    try:
        groups = [("fikseeritud", load_measurements(args.fixed)),
                  ("servo", load_measurements(args.servo))]
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_table(output_paths[0], SUMMARY_FIELDS, [summary(label, rows) for label, rows in groups])
        write_table(output_paths[1], CALIBRATION_FIELDS,
                    [item for label, rows in groups for item in calibration_summaries(label, rows)])
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Error: {error}\n")
    for path in output_paths:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
