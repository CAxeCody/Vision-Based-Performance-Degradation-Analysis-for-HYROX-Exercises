
import cv2
import mediapipe as mp
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "wall_ball1.mp4"
OUTPUT = ROOT / "results" / "wall_ball1_pose.mp4"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(str(INPUT))

if not cap.isOpened():
    raise FileNotFoundError(f"Cannot open video: {INPUT}")

fps = cap.get(cv2.CAP_PROP_FPS) or 30
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = cv2.VideoWriter(
    str(OUTPUT),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

with mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    while True:
        success, frame = cap.read()
        if not success:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        result = pose.process(rgb)

        if result.pose_landmarks:
            mp_draw.draw_landmarks(
                frame,
                result.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )

        writer.write(frame)

cap.release()
writer.release()

print(f"Saved pose video to: {OUTPUT}")
