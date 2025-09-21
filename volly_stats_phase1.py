import os
import cv2
import mediapipe as mp
import numpy as np
import sys
import subprocess

# -----------------------------
# Download video if link given
# -----------------------------
def get_video_file(input_path):
    if input_path.startswith("http"):
        print("[INFO] Downloading video from YouTube...")
        output_file = "volleyball_short.mp4"
        # Use yt-dlp to download
        subprocess.run([
            "yt-dlp", "-f", "mp4", "-o", output_file, input_path
        ])
        return output_file
    else:
        return input_path


# -----------------------------
# Initialize MediaPipe Pose
# -----------------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Assume 18m court length = frame width (rough)
PIXEL_TO_METER = 18 / 1280  


# -----------------------------
# Process Video
# -----------------------------
def process_video(video_path):
    cap = cv2.VideoCapture(video_path)

    standing_heights = []
    jump_heights = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Resize for consistency
        frame = cv2.resize(frame, (1280, 720))
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark

            hip_y = landmarks[mp_pose.PoseLandmark.LEFT_HIP].y * frame.shape[0]
            foot_y = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].y * frame.shape[0]
            shoulder_y = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y * frame.shape[0]

            # Standing height (shoulder to ankle in pixels)
            pixel_height = foot_y - shoulder_y
            cm_height = (pixel_height * PIXEL_TO_METER) * 100  # meters → cm
            standing_heights.append(cm_height)

            # Jump metric (ankle-to-hip distance)
            jump_height = foot_y - hip_y
            jump_heights.append(jump_height)
    cap.release()

    if len(standing_heights) == 0 or len(jump_heights) == 0:
        return {"error": "No pose detected in video."}

    avg_height = np.mean(standing_heights)
    max_jump = np.max(jump_heights) - np.min(jump_heights)

    return {
        "estimated_height_cm": round(avg_height, 1),
        "vertical_jump_cm": round(max_jump * PIXEL_TO_METER * 100, 1)
    }


# -----------------------------
# Run Script
# -----------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python phase1_analyze.py <video_path_or_youtube_url>")
        sys.exit(1)

    input_path = sys.argv[1]
    video_file = get_video_file(input_path)
    print(f"[INFO] Processing video: {video_file}")

    stats = process_video(video_file)
    print("\n=== Player Stats ===")
    print(stats)
