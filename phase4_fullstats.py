import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from ultralytics import YOLO

# -----------------------------
# Setup
# -----------------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)

PIXEL_TO_METER = 18 / 1280  # court calibration (18m court width → 1280px)

# Load YOLO for ball detection (COCO pretrained: class 32 = sports ball)
ball_model = YOLO("yolov8n.pt")  # small model for efficiency

# -----------------------------
# Process Video
# -----------------------------
def process_video(video_path, output_folder="extracted_features"):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Prepare filename for output
    base_name = os.path.basename(video_path)       # e.g. pro1.mp4
    name_no_ext = os.path.splitext(base_name)[0]   # e.g. pro1
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    csv_path = os.path.join(output_folder, f"{name_no_ext}.csv")

    stats = []
    frame_idx = 0

    heights, jumps, ball_positions = [], [], []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        time_sec = frame_idx / fps

        frame = cv2.resize(frame, (1280, 720))
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results_pose = pose.process(rgb_frame)

        cm_height, jump_px, x, y = None, None, None, None

        # Player detection
        if results_pose.pose_landmarks:
            lm = results_pose.pose_landmarks.landmark
            hip_y = lm[mp_pose.PoseLandmark.LEFT_HIP].y * frame.shape[0]
            foot_y = lm[mp_pose.PoseLandmark.LEFT_ANKLE].y * frame.shape[0]
            shoulder_y = lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y * frame.shape[0]

            # Height estimate
            pixel_height = foot_y - shoulder_y
            cm_height = (pixel_height * PIXEL_TO_METER) * 100
            heights.append(cm_height)

            # Jump estimate
            jump_px = foot_y - hip_y
            jumps.append(jump_px)

        # Ball detection
        results_ball = ball_model(frame, verbose=False)
        for r in results_ball:
            for box in r.boxes:
                cls = int(box.cls[0])
                if cls == 32:  # sports ball
                    x, y, w, h = box.xywh[0].cpu().numpy()
                    ball_positions.append((frame_idx, time_sec, x, y))

        stats.append({
            "frame": frame_idx,
            "time_sec": round(time_sec, 2),
            "height_cm": round(cm_height, 2) if cm_height else None,
            "jump_px": round(jump_px, 2) if jump_px else None,
            "jump_cm": round(jump_px * PIXEL_TO_METER * 100, 2) if jump_px else None,
            "ball_x": x if x is not None else None,
            "ball_y": y if y is not None else None
        })

    cap.release()

    # -----------------------------
    # Final Stats (all 5 parameters)
    # -----------------------------
    avg_height = np.mean(heights) if heights else None
    max_jump = (np.max(jumps) - np.min(jumps)) * PIXEL_TO_METER * 100 if jumps else None

    # Spike power (ball velocity approximation)
    spike_power = None
    if len(ball_positions) > 2:
        (f1, t1, x1, y1), (f2, t2, x2, y2) = ball_positions[0], ball_positions[-1]
        dist_px = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        dist_m = dist_px * PIXEL_TO_METER
        spike_power = dist_m / (t2 - t1)

    # Reaction time (placeholder for now)
    reaction_time = 0.4

    # Weight estimation (rough BMI proxy)
    est_weight = (avg_height / 100) ** 2 * 22 if avg_height else None

    # Append summary row to CSV
    # Append summary row to CSV
    summary_row = {
        "frame": "SUMMARY",
        "time_sec": None,
        "height_cm": round(avg_height, 1) if avg_height else None,
        "jump_px": None,
        "jump_cm": round(max_jump, 1) if max_jump else None,
        "ball_x": None,
        "ball_y": None,
        "weight_kg": round(est_weight, 1) if est_weight else None,
        "spike_power_mps": round(spike_power, 2) if spike_power else None,
        "reaction_time_sec": reaction_time
    }

    df = pd.DataFrame(stats)

    # FIX: pandas >= 2.0 doesn’t support df.append(), use concat instead
    df = pd.concat([df, pd.DataFrame([summary_row])], ignore_index=True)

    df.to_csv(csv_path, index=False)

    return {
        "video": base_name,
        "csv_saved": csv_path,
        "height_cm": summary_row["height_cm"],
        "weight_kg": summary_row["weight_kg"],
        "vertical_jump_cm": summary_row["jump_cm"],
        "spike_power_mps": summary_row["spike_power_mps"],
        "reaction_time_sec": summary_row["reaction_time_sec"]
    }

# -----------------------------
# Run from CLI
# -----------------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python phase4_fullstats.py <video_file>")
        sys.exit(1)

    video_file = sys.argv[1]
    stats = process_video(video_file)
    print("\n=== Final Stats ===")
    print(stats)
