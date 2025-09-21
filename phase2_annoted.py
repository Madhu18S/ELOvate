import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe pose
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False,
                    model_complexity=1,
                    enable_segmentation=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)

PIXEL_TO_METER = 18 / 1280  # assume 18m court = 1280px


def process_and_annotate(video_path, output_path="annotated_output.mp4"):
    cap = cv2.VideoCapture(video_path)

    # ✅ Get original video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = 30.0  # fallback

    # ✅ Create writer with SAME width, height, fps
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    standing_heights = []
    jump_heights = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark

            hip_y = landmarks[mp_pose.PoseLandmark.LEFT_HIP].y * height
            foot_y = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].y * height
            shoulder_y = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y * height

            # Height estimation
            pixel_height = foot_y - shoulder_y
            cm_height = (pixel_height * PIXEL_TO_METER) * 100
            standing_heights.append(cm_height)

            # Jump estimation
            jump_height = foot_y - hip_y
            jump_heights.append(jump_height)

            # Draw skeleton
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            # Add overlay safely
            if standing_heights:
                cv2.putText(frame, f"Est. Height: {round(np.mean(standing_heights),1)} cm",
                            (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            if jump_heights:
                cv2.putText(frame, f"Jump Height: {round((np.max(jump_heights)-np.min(jump_heights))*PIXEL_TO_METER*100,1)} cm",
                            (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # ✅ Write each frame at correct size
        out.write(frame)

    cap.release()
    out.release()

    avg_height = np.mean(standing_heights) if standing_heights else 0
    max_jump = (np.max(jump_heights) - np.min(jump_heights)) if jump_heights else 0

    return {
        "estimated_height_cm": round(avg_height, 1),
        "vertical_jump_cm": round(max_jump * PIXEL_TO_METER * 100, 1),
        "output_video": output_path
    }


# Run script
stats = process_and_annotate("videos/pro3.mp4", "annotated_output1.mp4")
print("Final Stats:", stats)
print("Annotated video saved as 'annotated_output1.mp4'")
