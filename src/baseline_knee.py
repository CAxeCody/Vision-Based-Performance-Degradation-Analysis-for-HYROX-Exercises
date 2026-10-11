"""Baseline: detect local knee-angle minima without smoothing or peak filtering.
Run after analyze_knee.py, which creates results/knee_angles.csv.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
INPUT = OUT / 'knee_angles.csv'

with INPUT.open(newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
if not rows:
    raise ValueError('knee_angles.csv is empty')

frames = np.array([int(r['frame']) for r in rows])
times = np.array([float(r['time_s']) for r in rows])
raw = np.array([float(r['selected_raw_deg']) for r in rows])
valid = np.isfinite(raw)
if valid.sum() < 3:
    raise ValueError('Not enough valid knee-angle samples')

# Match the existing script's handling of missing pose detections.
# This fills gaps but does not smooth or filter the measured signal.
angles = np.interp(frames, frames[valid], raw[valid])

# Baseline: ALL local minima. No distance, prominence, or smoothing.
bottoms, _ = find_peaks(-angles)

with (OUT / 'baseline_detected_bottoms.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['candidate_index', 'bottom_frame', 'bottom_time_s', 'knee_angle_deg'])
    for j, idx in enumerate(bottoms, 1):
        writer.writerow([j, int(frames[idx]), round(float(times[idx]), 4), round(float(angles[idx]), 2)])

plt.figure(figsize=(11, 5))
plt.plot(times, angles, label='Raw knee angle (interpolated gaps)', color='steelblue', linewidth=1.6)
plt.scatter(times[bottoms], angles[bottoms], color='crimson', s=25,
            label=f'Unfiltered local minima: {len(bottoms)}', zorder=3)
plt.xlabel('Time (seconds)')
plt.ylabel('Knee angle (degrees)')
plt.title('Baseline — Raw Knee Angle and Unfiltered Local Minima')
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()
plt.savefig(OUT / 'baseline_knee_analysis.png', dpi=180)
plt.close()

print(f'Baseline found {len(bottoms)} local minima (candidate events, NOT confirmed repetitions).')
print(f'Saved {OUT / "baseline_knee_analysis.png"}')
print(f'Saved {OUT / "baseline_detected_bottoms.csv"}')
