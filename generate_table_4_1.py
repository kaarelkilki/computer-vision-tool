"""
Generate Table 4.1: Detection Quality Summary by Lighting Condition

This script reads results from the three detection quality tests
(uniform, harsh, dim) and creates a summary table suitable for the thesis.

Outputs a formatted CSV and markdown table with:
- Lighting condition
- Average FPS
- False positives
- False negatives  
- Critical errors (potato hits)
"""

import argparse
import csv
import os
from pathlib import Path


parser = argparse.ArgumentParser(
    description="Generate Table 4.1: Detection Quality Summary"
)
parser.add_argument("--quality-csv", default="detection_quality.csv",
                    help="CSV file from measure_detection_quality.py")
parser.add_argument("--fps-csv", default="fps_and_latency.csv",
                    help="CSV file from measure_fps_and_latency.py")
parser.add_argument("--output-csv", default="table_4_1_detection_quality.csv",
                    help="Output CSV for Table 4.1")
parser.add_argument("--output-md", default="table_4_1_detection_quality.md",
                    help="Output Markdown table for thesis")
args = parser.parse_args()

# Read quality results
quality_data = {}
if os.path.exists(args.quality_csv):
    with open(args.quality_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            condition = row.get('condition', 'unknown')
            if condition not in quality_data:
                quality_data[condition] = {
                    'false_positives': 0,
                    'false_negatives': 0,
                    'hits': 0,
                    'tests': 0
                }
            quality_data[condition]['false_positives'] += int(row.get('false_positives', 0))
            quality_data[condition]['false_negatives'] += int(row.get('false_negatives', 0))
            quality_data[condition]['hits'] += int(row.get('hits', 0))
            quality_data[condition]['tests'] += 1

# Read FPS results
fps_data = {}
if os.path.exists(args.fps_csv):
    with open(args.fps_csv, 'r') as f:
        reader = csv.DictReader(f)
        fps_values = []
        for row in reader:
            fps_values.append(float(row.get('fps', 0)))
        if fps_values:
            import statistics
            fps_data['average'] = statistics.mean(fps_values)
            fps_data['min'] = min(fps_values)
            fps_data['max'] = max(fps_values)

# Generate table rows
conditions = ['uniform', 'harsh', 'dim']
table_rows = []

for condition in conditions:
    row = {
        'Valgustingimus': {
            'uniform': 'Ühtlane valgus',
            'harsh': 'Teravad varjud',
            'dim': 'Hämar / lisavalgus'
        }.get(condition, condition),
        'Keskmine FPS': f"{fps_data.get('average', 0):.1f}",
        'Vale-positiivsed': quality_data.get(condition, {}).get('false_positives', 0),
        'Vale-negatiivsed': quality_data.get(condition, {}).get('false_negatives', 0),
        'Kartuli tabamused': quality_data.get(condition, {}).get('hits', 0)
    }
    table_rows.append(row)

# Write CSV output
with open(args.output_csv, 'w', newline='', encoding='utf-8') as f:
    fieldnames = ['Valgustingimus', 'Keskmine FPS', 'Vale-positiivsed', 
                  'Vale-negatiivsed', 'Kartuli tabamused']
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in table_rows:
        writer.writerow(row)

# Write Markdown table
with open(args.output_md, 'w', encoding='utf-8') as f:
    f.write("# Tabel 4.1: Tuvastamise kvaliteet eri valgustingimustes\n\n")
    f.write("| Valgustingimus | Keskmine FPS | Vale-positiivsed | Vale-negatiivsed | Kartuli tabamused |\n")
    f.write("|---|---|---|---|---|\n")
    for row in table_rows:
        f.write(f"| {row['Valgustingimus']} | {row['Keskmine FPS']} | {row['Vale-positiivsed']} | "
                f"{row['Vale-negatiivsed']} | {row['Kartuli tabamused']} |\n")

print("=" * 70)
print("TABLE 4.1: DETECTION QUALITY SUMMARY")
print("=" * 70)
print("\n| Valgustingimus | Keskmine FPS | Vale-positiivsed | Vale-negatiivsed | Kartuli tabamused |")
print("|---|---|---|---|---|")
for row in table_rows:
    print(f"| {row['Valgustingimus']} | {row['Keskmine FPS']} | {row['Vale-positiivsed']} | "
          f"{row['Vale-negatiivsed']} | {row['Kartuli tabamused']} |")

print(f"\nResults saved to:")
print(f"  CSV: {args.output_csv}")
print(f"  Markdown: {args.output_md}")
print("=" * 70)
