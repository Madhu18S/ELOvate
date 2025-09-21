import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

# Initialize MediaPipe pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False,
                    model_complexity=1,
                    enable_segmentation=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)

# Pixel-to-meter conversion (assume 18m court = 1280px width)
PIXEL_TO_METER = 18 / 1280

def process_and_log(video_path, csv_path="frame_stats.csv"):
    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_stats = []

    standing_heights = []
    jump_heights = []

    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        timestamp = frame_idx / fps

        frame = cv2.resize(frame, (1280, 720))
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark

            # Extract keypoints
            hip_y = landmarks[mp_pose.PoseLandmark.LEFT_HIP].y * frame.shape[0]
            foot_y = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].y * frame.shape[0]
            shoulder_y = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y * frame.shape[0]

            # Height estimation
            pixel_height = foot_y - shoulder_y
            cm_height = (pixel_height * PIXEL_TO_METER) * 100
            standing_heights.append(cm_height)

            # Jump estimation
            jump_height_px = foot_y - hip_y
            jump_heights.append(jump_height_px)

            # Log frame data
            frame_stats.append({
                "frame": frame_idx,
                "time_sec": round(timestamp, 2),
                "height_cm": round(cm_height, 2),
                "jump_px": round(jump_height_px, 2),
                "jump_cm": round(jump_height_px * PIXEL_TO_METER * 100, 2)
            })

    cap.release()

    # Save CSV
    df = pd.DataFrame(frame_stats)
    df.to_csv(csv_path, index=False)

    # Final stats
    avg_height = np.mean(standing_heights)
    max_jump = np.max(jump_heights) - np.min(jump_heights)

    return {
        "estimated_height_cm": round(avg_height, 1),
        "vertical_jump_cm": round(max_jump * PIXEL_TO_METER * 100, 1),
        "csv_saved": csv_path
    }

# Run script
if __name__ == "__main__":
    stats = process_and_log("volleyball_short.mp4")
    print("Final Stats:", stats)
    print(f"Frame-by-frame log saved as {stats['csv_saved']}")
