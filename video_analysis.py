import cv2
import mediapipe as mp
import numpy as np
import math

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def analyze_video(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    height_pixels, width_pixels = cap.get(cv2.CAP_PROP_FRAME_HEIGHT), cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    
    # Calibration: Assume court length (18m) spans width_pixels
    meters_per_pixel = 18 / width_pixels

    attributes = {
        'Height': [], 'Weight': [], 'SpikePower': [], 'ReactionTime': [], 'VerticalJump': []
    }
    spike_frames = []
    prev_ball_pos = None
    prev_time = None

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(frame_rgb)
            if not results.pose_landmarks:
                continue

            landmarks = results.pose_landmarks.landmark
            frame_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            # Height: Measure shoulder-to-foot distance
            shoulder_y = (landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y + 
                          landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].y) / 2
            foot_y = (landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX].y + 
                      landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX].y) / 2
            height_m = (foot_y - shoulder_y) * height_pixels * meters_per_pixel
            attributes['Height'].append(height_m * 100)

            # Vertical Jump: Detect peak height during jump
            hip_y = (landmarks[mp_pose.PoseLandmark.LEFT_HIP].y + 
                     landmarks[mp_pose.PoseLandmark.RIGHT_HIP].y) / 2
            if len(attributes['VerticalJump']) > 0:
                prev_hip_y = attributes['VerticalJump'][-1]
                jump_diff = (prev_hip_y - hip_y) * height_pixels * meters_per_pixel * 100
                if jump_diff > 10:
                    attributes['VerticalJump'].append(jump_diff)
            else:
                attributes['VerticalJump'].append(hip_y * height_pixels * meters_per_pixel * 100)  # Initial

            # Spike Power: Estimate ball speed during spike
            ball_pos = detect_ball(frame)
            if ball_pos and prev_ball_pos:
                dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(ball_pos, prev_ball_pos)))
                time_diff = frame_time - prev_time
                speed = (dist * meters_per_pixel) / time_diff if time_diff > 0 else 0
                if speed > 10:
                    attributes['SpikePower'].append(speed)
                    spike_frames.append(frame_time)
            prev_ball_pos = ball_pos
            prev_time = frame_time

            # Reaction Time: Time between ball approach and player movement
            if ball_pos and len(spike_frames) > 0:
                reaction = frame_time - spike_frames[-1]
                if 0.1 < reaction < 1.0:
                    attributes['ReactionTime'].append(reaction)

            # Weight: Estimate via body proportions (rough)
            shoulder_width = abs(landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].x - 
                                 landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].x) * width_pixels * meters_per_pixel
            weight_est = height_m * shoulder_width * 25  # Adjusted correlation factor for kg estimate
            attributes['Weight'].append(weight_est)

    cap.release()
    results = {k: np.mean(v) if v else 0 for k, v in attributes.items()}
    results['Height'] = max(170, min(200, results['Height']))
    results['Weight'] = max(60, min(100, results['Weight']))
    results['SpikePower'] = max(20, min(40, results['SpikePower']))
    results['ReactionTime'] = max(0.2, min(0.5, results['ReactionTime']))
    results['VerticalJump'] = max(50, min(80, results['VerticalJump']))
    return results

def detect_ball(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=100, param1=50, param2=30, minRadius=10, maxRadius=30)
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (x, y, r) in circles:
            return (x, y)
    return None