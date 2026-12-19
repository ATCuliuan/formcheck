import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from collections import deque

# ==========================================
# 1. CONFIGURATION
# ==========================================
EXERCISE = "squat" # Change this to test different models
MODEL_PATH = f"models/tflite/st_gcn_{EXERCISE}.tflite"
SEQUENCE_LENGTH = 30
BUFFER_LENGTH = 90    # ~3 seconds at 30 FPS (matches UI-PRMD rep length)
MODEL_FRAMES = 30     # What the TFLite model expects

# ==========================================
# 2. TFLITE SETUP
# ==========================================
print(f"Loading FormCheck TFLite Model: {MODEL_PATH}")
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ==========================================
# 3. AI PRE-PROCESSING 
# ==========================================
def apply_joint_mask(sequence, exercise):
    masked_seq = np.copy(sequence)
    upper_body_exercises = [
        "standing_overhead_extension", "dumbbell_kickback", "floor_skull_crusher",
        "reverse_curl", "concentration_curl", "dumbbell_floor_press",
        "dumbbell_floor_flye", "pullup", "tricep_dips"
    ]
    plank_core_exercises = [
        "renegade_row", "wall_pushup", "decline_pushup", "plank_triceps_extension", 
        "good_morning" 
    ]
    
    if exercise in upper_body_exercises:
        joints_to_mask = [0, 12, 13, 14, 15, 16, 17, 18, 19]
        for j in joints_to_mask:
            if j < masked_seq.shape[1]: masked_seq[:, j, :] = 0.0
                
    elif exercise in plank_core_exercises:
        joints_to_mask = [13, 14, 15, 17, 18, 19]
        for j in joints_to_mask:
            if j < masked_seq.shape[1]: masked_seq[:, j, :] = 0.0

    elif exercise == "squat":
     # Mask elbows & wrists so bodyweight arm positions match UI-PRMD training
     joints_to_mask = [5, 6, 9, 10]
     for j in joints_to_mask:
         if j < masked_seq.shape[1]: masked_seq[:, j, :] = 0.0
                
    elif exercise == "seated_knee_tucks":
        joints_to_mask = [14, 15, 18, 19]
        for j in joints_to_mask:
            if j < masked_seq.shape[1]: masked_seq[:, j, :] = 0.0
            
    return masked_seq

def normalize_skeleton(sequence):
    """Centers at Neck (joint 2), auto-aligns yaw, and scales by Torso Length ||HipCtr - Neck||."""
    norm_seq = np.copy(sequence)
    for i in range(len(norm_seq)):
        frame = norm_seq[i]
        center = np.copy(frame[2])
        torso_len = np.linalg.norm(frame[0] - frame[2])
        if torso_len < 1e-5:
            torso_len = 1.0

        # Auto-align yaw so shoulders always face forward along the X-axis
        dx = frame[4, 0] - frame[8, 0]
        dz = frame[4, 2] - frame[8, 2]
        theta = np.arctan2(dz, dx)
        c, s = np.cos(theta), np.sin(theta)

        for j in range(25):
            if np.all(frame[j] == 0.0):
                norm_seq[i, j] = 0.0
            else:
                rel = (frame[j] - center) / torso_len
                x_aligned =  rel[0] * c + rel[2] * s
                z_aligned = -rel[0] * s + rel[2] * c
                norm_seq[i, j] = [x_aligned, rel[1], z_aligned]
    return norm_seq

def resample_to_30(sequence, target_len=30):
    idx = np.linspace(0, len(sequence) - 1, target_len).astype(int)
    return sequence[idx]

def mediapipe_to_ntu25(landmarks):
    ntu = np.zeros((25, 3))
    def get_xyz(mp_idx):
        lm = landmarks.landmark[mp_idx]
        return [lm.x, lm.y, lm.z]
    
    ntu[3] = get_xyz(0)
    ntu[4] = get_xyz(11)
    ntu[8] = get_xyz(12)
    ntu[5] = get_xyz(13)
    ntu[9] = get_xyz(14)
    ntu[6] = get_xyz(15)
    ntu[10] = get_xyz(16)
    ntu[12] = get_xyz(23)
    ntu[16] = get_xyz(24)
    ntu[13] = get_xyz(25)
    ntu[17] = get_xyz(26)
    ntu[14] = get_xyz(27)
    ntu[18] = get_xyz(28)
    ntu[15] = get_xyz(31)
    ntu[19] = get_xyz(32)
    
    ntu[0] = (ntu[12] + ntu[16]) / 2.0
    ntu[2] = (ntu[4] + ntu[8]) / 2.0
    ntu[1] = (ntu[0] + ntu[2]) / 2.0
    return ntu

# THE MOTION GATEKEEPER
def is_moving(sequence, threshold=0.015):
    # Calculates the standard deviation of all joints across the 30 frames.
    # If the skeleton is completely still, the deviation is near 0.0.
    movement_variance = np.mean(np.std(sequence, axis=0))
    return movement_variance > threshold

# ==========================================
# 4. WEBCAM INFERENCE LOOP
# ==========================================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
frame_buffer = deque(maxlen=BUFFER_LENGTH)
current_prediction = f"Waiting for {BUFFER_LENGTH} frames..."
prediction_color = (0, 255, 255)

frame_count = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1
    
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if results.pose_landmarks and results.pose_world_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        ntu_frame = mediapipe_to_ntu25(results.pose_world_landmarks)
        frame_buffer.append(ntu_frame)

        if len(frame_buffer) == BUFFER_LENGTH:
            raw_sequence = resample_to_30(np.array(frame_buffer), MODEL_FRAMES)
            masked_sequence = apply_joint_mask(raw_sequence, EXERCISE)
            normalized_sequence = normalize_skeleton(masked_sequence)

            # Check if the user is actually moving before running the AI
            if not is_moving(normalized_sequence):
                current_prediction = "STANDING STILL - Waiting for rep..."
                prediction_color = (150, 150, 150)  # Gray
            else:
                input_data = np.expand_dims(normalized_sequence, axis=0).astype(np.float32)
                interpreter.set_tensor(input_details[0]['index'], input_data)
                interpreter.invoke()
                output_data = interpreter.get_tensor(output_details[0]['index'])

                confidence = output_data[0]
                predicted_class = np.argmax(confidence)

                if frame_count % 30 == 0:
                 # Compare current live frame (last frame in 30-frame window) vs UI-PRMD format
                    f = normalized_sequence[-1]
                    var = np.mean(np.std(normalized_sequence, axis=0))
                    print("\n" + "-" * 55)
                    print(f"Pred: {'GOOD' if predicted_class==1 else 'BAD'} "
                        f"(Good={confidence[1]*100:.1f}%, Bad={confidence[0]*100:.1f}%) | MotionVar={var:.4f}")
                    print(f"  LSh(4):    {np.round(f[4], 2)}   RSh(8):    {np.round(f[8], 2)}")
                    print(f"  HipCtr(0): {np.round(f[0], 2)}   LKnee(13): {np.round(f[13], 2)}")
                    print(f"  LAnk(14):  {np.round(f[14], 2)}   LElb(5):   {np.round(f[5], 2)}")
                    print(f"  Min/Max:   {normalized_sequence.min():.2f} / {normalized_sequence.max():.2f}")

                if predicted_class == 1:
                    current_prediction = f"GOOD FORM ({confidence[1]*100:.1f}%)"
                    prediction_color = (0, 255, 0)  # Green
                else:
                    current_prediction = f"BAD FORM ({confidence[0]*100:.1f}%)"
                    prediction_color = (0, 0, 255)  # Red

    cv2.putText(frame, f"Exercise: {EXERCISE.upper()}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, current_prediction, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, prediction_color, 3)
    cv2.imshow('FormCheck AI Live Test', frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()