from pathlib import Path
import csv
import cv2
import mediapipe as mp
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / 'data' / 'wall_ball1.mp4'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True, parents=True)

# Adjust after inspecting the plot.
SMOOTH_SECONDS = 0.33
MIN_REP_SECONDS = 0.65
MIN_PROMINENCE_DEG = 18
MIN_VISIBILITY = 0.5


def angle_deg(a, b, c):
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    u, v = a - b, c - b
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    if denom < 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / denom, -1, 1))))


def knee_angle(landmarks, side, pose_enum):
    names = [f'{side}_HIP', f'{side}_KNEE', f'{side}_ANKLE']
    pts = [landmarks[pose_enum[name].value] for name in names]
    if any(p.visibility < MIN_VISIBILITY for p in pts):
        return np.nan
    return angle_deg((pts[0].x, pts[0].y), (pts[1].x, pts[1].y), (pts[2].x, pts[2].y))


def main():
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(f'Cannot open video: {VIDEO}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError('Video FPS unavailable')
    pose_api = mp.solutions.pose
    rows = []
    with pose_api.Pose(static_image_mode=False, model_complexity=1,
                       smooth_landmarks=True, min_detection_confidence=0.5,
                       min_tracking_confidence=0.5) as pose:
        frame_id = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)
            left = right = np.nan
            if result.pose_landmarks:
                lm = result.pose_landmarks.landmark
                left = knee_angle(lm, 'LEFT', pose_api.PoseLandmark)
                right = knee_angle(lm, 'RIGHT', pose_api.PoseLandmark)
            rows.append([frame_id, frame_id / fps, left, right])
            frame_id += 1
    cap.release()
    if len(rows) < 7:
        raise ValueError('Video too short for analysis')

    data = np.asarray(rows, dtype=float)
    frames = data[:, 0].astype(int)
    times = data[:, 1]
    left, right = data[:, 2], data[:, 3]
    # Pick the side with more reliable detected frames (do not alternate per frame).
    side = 'LEFT' if np.isfinite(left).sum() >= np.isfinite(right).sum() else 'RIGHT'
    raw = left if side == 'LEFT' else right
    valid = np.isfinite(raw)
    if valid.sum() < 7:
        raise ValueError('Too few visible knee landmarks. Try another video/view.')
    # Interpolate missing points only for plotting/detection; raw CSV keeps NaNs.
    interpolated = np.interp(frames, frames[valid], raw[valid])
    window = max(5, int(round(SMOOTH_SECONDS * fps)))
    if window % 2 == 0:
        window += 1
    if window >= len(interpolated):
        window = len(interpolated) if len(interpolated) % 2 else len(interpolated) - 1
    smooth = savgol_filter(interpolated, window_length=window, polyorder=2)
    peaks, props = find_peaks(-smooth,
                              distance=max(1, int(MIN_REP_SECONDS * fps)),
                              prominence=MIN_PROMINENCE_DEG)
    # Exclude minima too close to video start/end to avoid counting partial reps.
    edge = max(1, int(0.15 * fps))
    keep = (peaks >= edge) & (peaks < len(frames) - edge)
    peaks = peaks[keep]
    prominences = props['prominences'][keep]

    with (OUT / 'knee_angles.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'time_s', 'left_knee_deg', 'right_knee_deg',
                         'selected_raw_deg', 'smoothed_deg'])
        for i in range(len(frames)):
            writer.writerow([int(frames[i]), round(float(times[i]), 4),
                             left[i], right[i], raw[i], smooth[i]])

    with (OUT / 'detected_reps.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['rep_index', 'bottom_frame', 'bottom_time_s',
                         'knee_angle_deg', 'prominence_deg'])
        for j, (idx, prom) in enumerate(zip(peaks, prominences), 1):
            writer.writerow([j, int(frames[idx]), round(float(times[idx]), 3),
                             round(float(smooth[idx]), 2), round(float(prom), 2)])

    plt.figure(figsize=(11, 5))
    plt.plot(times, raw, label=f'Raw knee angle ({side.lower()})', alpha=0.45)
    plt.plot(times, smooth, label='Savitzky-Golay smoothed', linewidth=2)
    plt.scatter(times[peaks], smooth[peaks], color='crimson', zorder=5,
                label=f'Detected squat bottoms: {len(peaks)}')
    for j, idx in enumerate(peaks, 1):
        plt.annotate(str(j), (times[idx], smooth[idx]), xytext=(0, -15),
                     textcoords='offset points', ha='center', color='crimson')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Knee angle (degrees)')
    plt.title('Wall Ball — Knee Angle and Squat Bottom Detection')
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / 'knee_angle_analysis.png', dpi=180)
    plt.close()
    print(f'Processed {len(frames)} frames at {fps:.2f} FPS')
    print(f'Selected {side.lower()} knee; valid frames: {valid.sum()}/{len(frames)}')
    print(f'Detected {len(peaks)} candidate squat bottoms (not yet full rep boundaries)')
    print(f'Outputs saved to: {OUT}')


if __name__ == '__main__':
    main()
