import os
import sys
import traceback
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# =====================================================================
# TRACKER TUNING CONFIGURATION (PUSH-UP - SAGITTAL VIEW + ST-GCN)
# =====================================================================

# 1. Setup & Starting Guard Parameters
SETUP_ELBOW_MIN_ANGLE = 150.0        # Straight arms in high plank
SETUP_BODY_MIN_ANGLE = 150.0         # Rigid horizontal plank line
SETUP_KNEE_MIN_ANGLE = 150.0         # Knees locked straight off floor
SETUP_MIN_READY_FRAMES = 8           # Frames holding plank to confirm READY
UNLOCK_RESET_FRAMES = 15             # Frames held in high plank to clear LOCKED_FAULT (~0.5s)
MIN_VISIBILITY_THRESHOLD = 2.5       # Minimum keypoint visibility
MIN_LANDMARK_VISIBILITY = 0.35       # Minimum active landmark visibility before counting out-of-view
OUT_OF_VIEW_RESET_FRAMES = 15        # Frames out of view before full state reset (survives brief blinks)
REST_EXIT_FRAMES = 14                # Frames leaving high plank while resting before returning to WAITING

# 2. Strict Kinematic & Form Thresholds
MIN_KNEE_STRAIGHT_ANGLE = 145.0      # Bending knees / knee push-up cheat
MIN_CORE_SAG_BODY_ANGLE = 140.0      # Hips collapsing toward floor (banana back)
MIN_CORE_PIKE_BODY_ANGLE = 140.0     # Butt peaking upward into an A-frame
MIN_NECK_NEUTRAL_ANGLE = 130.0       # Chin poking forward to fake chest depth
MAX_WRIST_Y_DIFF = 0.08              # Vertical height gap allowed between hands on floor
MAX_WRIST_X_STAGGER = 0.12           # Anterior/posterior horizontal stagger gap allowed between hands
ECCENTRIC_DROP_SPEED_MAX = 22.0      # Free-falling into floor cutoff (deg/frame)
EARLY_ASCENT_DELTA = 8.0             # Early upward push before hitting 90°

# 3. Pushup Depth, Half-Rep & Return / Completion Thresholds
FULL_DEPTH_MAX_ELBOW_ANGLE = 90.0    # Chest to floor level (elbows <= 90°)
DESCENDING_START_ELBOW_ANGLE = 135.0 # Initiating descent
ASCENDING_START_ELBOW_ANGLE = 100.0  # Pushing up from bottom
REP_COMPLETE_ELBOW_ANGLE = 150.0     # Lockout evaluating completion
MIN_VALID_REP_ELBOW_ANGLE = 128.0    # Ignore minor plank twitches above this flexion angle
MIN_DESCENT_FOR_PARTIAL_REP = 18.0   # Minimum upward elbow opening (deg) to count as real ascent
PARTIAL_BOTTOM_REBOUND_MAX_ANGLE = 120.0
PARTIAL_BOTTOM_REBOUND_DELTA = 12.0
ASCENT_STALL_FRAMES = 24
ASCENT_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_REPULL_DELTA = 14.0
DEBOUNCE_LOCKED_REPULL = 3
RECOVERY_MIN_ASCENT_DELTA = 8.0

# 4. Debounce Frame Thresholds
DEBOUNCE_KNEE_GROUND = 3             # Fast trigger for knees touching the floor
DEBOUNCE_SAG = 4
DEBOUNCE_PIKE = 4
DEBOUNCE_NECK = 4
DEBOUNCE_HAND_MISALIGN = 4
DEBOUNCE_DROP = 2
DEBOUNCE_HALF_REP = 6
DEBOUNCE_ML_FAULT = 5
DEBOUNCE_COMPLETE = 2
REBOUND_DEBOUNCE = 3

# 5. Full-Rep ST-GCN Settings (Matches prepare_fit3d_data.py plank_core_exercises mask)
# ST-GCN already ends in Dense(2, activation="softmax") - read probabilities directly (no double softmax)
ML_FAULT_CONFIDENCE_THRESHOLD = 0.82
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
MAX_REP_FRAMES = 600
PUSHUP_MASKED_JOINTS = (13, 14, 15, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40

# =====================================================================


class PushupTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = 0
        self.bad_reps = 0
        self.half_reps = 0                 # Kept at 0 for API compatibility

        self.rep_started = False
        self.depth_reached = False
        self.min_elbow_angle = 180.0
        self.max_ascent_elbow = 0.0
        self.ascent_base_elbow = 0.0
        self.stall_trough_elbow = 180.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_extension_top = True
        self.active_side = None
        self.prev_elbow_angle = None

        # Posture Tripwires (SIDE / SAGITTAL PROFILE)
        self.knees_off_floor = True        # Catches knee push-up / knees touching down
        self.core_maintained = True
        self.no_pike = True
        self.neck_neutral = True
        self.hands_aligned = True
        self.controlled_descent = True
        self.ml_posture_maintained = True

        # Last ST-GCN rep evaluation telemetry
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None

        # Debounce counters
        self.knee_ground_frames = 0
        self.sag_frames = 0
        self.pike_frames = 0
        self.neck_frames = 0
        self.hand_misalign_frames = 0
        self.drop_frames = 0
        self.half_rep_frames = 0
        self.ml_fault_frames = 0
        self.out_of_view_frames = 0
        self.rest_exit_frames = 0
        self.plank_frames = 0
        self.unlock_frames = 0
        self.locked_bent_anchor_elbow = None
        self.locked_repull_frames = 0
        self.post_rep_timer = 0
        self.is_ready = False

        self.current_feedback = "Get down on the floor into a straight plank, knees off floor"
        self.mp_pose = mp.solutions.pose

        # Full-rep NTU-25 skeleton collector (resampled to 30 frames at rep completion)
        self.sequence_length = SEQUENCE_LENGTH
        self.frame_buffer = []

        # Load TFLite model
        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_pushup.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(
                    f"[PUSHUP ST-GCN] Loaded {model_path} | "
                    f"input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}",
                    flush=True,
                )
            except Exception as exc:
                self._log_error("__init__", exc)
                self.interpreter = None
        else:
            print(f"[PUSHUP ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _log_error(self, func_name, exc):
        _, _, tb = sys.exc_info()
        frames = traceback.extract_tb(tb) if tb else []
        deepest = frames[-1] if frames else None
        line_no = deepest.lineno if deepest else -1
        src_line = deepest.line if deepest else ""
        print(
            f"[PUSHUP ERROR] {func_name} line={line_no} ({type(exc).__name__}): {exc} | code: {src_line}",
            flush=True,
        )

    def _extract_body_keypoints(self, landmarks):
        """Maps MediaPipe 33 landmarks to the NTU-25 skeleton layout."""
        ntu = np.zeros((25, 3), dtype=np.float32)

        def xyz(idx):
            lm = landmarks[idx]
            return np.array([lm.x, lm.y, lm.z], dtype=np.float32)

        ntu[3] = xyz(0)    # Nose
        ntu[4] = xyz(11)   # Left Shoulder
        ntu[5] = xyz(13)   # Left Elbow
        ntu[6] = xyz(15)   # Left Wrist
        ntu[7] = xyz(19)   # Left Hand/Index
        ntu[8] = xyz(12)   # Right Shoulder
        ntu[9] = xyz(14)   # Right Elbow
        ntu[10] = xyz(16)  # Right Wrist
        ntu[11] = xyz(20)  # Right Hand/Index
        ntu[12] = xyz(23)  # Left Hip
        ntu[13] = xyz(25)  # Left Knee
        ntu[14] = xyz(27)  # Left Ankle
        ntu[15] = xyz(31)  # Left Foot
        ntu[16] = xyz(24)  # Right Hip
        ntu[17] = xyz(26)  # Right Knee
        ntu[18] = xyz(28)  # Right Ankle
        ntu[19] = xyz(32)  # Right Foot

        ntu[0] = (ntu[12] + ntu[16]) / 2.0  # Base Spine (Mid-Hip)
        ntu[2] = (ntu[4] + ntu[8]) / 2.0    # Spine Shoulder / Neck (Mid-Shoulder)
        ntu[1] = (ntu[0] + ntu[2]) / 2.0    # Mid Spine
        ntu[20] = ntu[2]                    # Chest

        ntu[21] = xyz(17)  # Left Pinky
        ntu[22] = xyz(21)  # Left Thumb
        ntu[23] = xyz(18)  # Right Pinky
        ntu[24] = xyz(22)  # Right Thumb
        return ntu

    def _prepare_stgcn_sequence(self, rep_frames):
        """Resamples full rep to 30 frames (nearest index), applies plank_core mask, and normalizes."""
        n = len(rep_frames)
        if n == 0:
            seq = np.zeros((self.sequence_length, 25, 3), dtype=np.float32)
        else:
            indices = np.linspace(0, n - 1, self.sequence_length, dtype=int)
            seq = np.array([rep_frames[i] for i in indices], dtype=np.float32)

        for j in PUSHUP_MASKED_JOINTS:
            if j < seq.shape[1]:
                seq[:, j, :] = 0.0

        norm_seq = np.zeros_like(seq, dtype=np.float32)
        for i in range(self.sequence_length):
            frame = seq[i]
            center = np.copy(frame[2])
            shoulder_dist = float(np.linalg.norm(frame[4] - frame[8]))
            if shoulder_dist < 1e-5:
                shoulder_dist = 1.0
            for j in range(25):
                if np.all(frame[j] == 0.0):
                    norm_seq[i, j] = 0.0
                else:
                    norm_seq[i, j] = (frame[j] - center) / shoulder_dist

        expected_shape = self.input_details[0]["shape"]
        if len(expected_shape) == 5:
            tensor = np.transpose(norm_seq, (2, 0, 1))[None, :, :, :, None].astype(np.float32)
        elif len(expected_shape) == 4 and tuple(expected_shape[1:]) == (norm_seq.shape[2], norm_seq.shape[0], norm_seq.shape[1]):
            tensor = np.transpose(norm_seq, (2, 0, 1))[None, :, :, :].astype(np.float32)
        else:
            tensor = np.expand_dims(norm_seq, axis=0).astype(np.float32)

        input_dtype = self.input_details[0]["dtype"]
        if input_dtype == np.int8:
            scale, zero_point = self.input_details[0]["quantization"]
            if scale and scale > 0:
                tensor = np.clip(np.round(tensor / scale + zero_point), -128, 127).astype(np.int8)
            else:
                tensor = tensor.astype(np.int8)
        else:
            tensor = tensor.astype(input_dtype)

        if tuple(tensor.shape) != tuple(expected_shape):
            print(
                f"[PUSHUP ST-GCN] Shape mismatch: expected={tuple(expected_shape)} actual={tuple(tensor.shape)}",
                flush=True,
            )
        return tensor

    def _evaluate_rep_with_stgcn(self, rep_num):
        """Runs ST-GCN once at rep completion using direct softmax output probabilities."""
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None
        frame_count = len(self.frame_buffer)

        if self.interpreter is None or frame_count < MIN_STGCN_REP_FRAMES:
            print(f"[PUSHUP ST-GCN] stgcn=skipped(<{MIN_STGCN_REP_FRAMES} frames)", flush=True)
            return None, None

        try:
            tensor_input = self._prepare_stgcn_sequence(self.frame_buffer)
            self.interpreter.set_tensor(self.input_details[0]["index"], tensor_input)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
            print(f"[DEBUG ST-GCN] out_shape={self.output_details[0]['shape']} out_dtype={self.output_details[0]['dtype']} output_data={output_data}", flush=True)

            if len(output_data) < 2 or not (np.isfinite(output_data[0]) and np.isfinite(output_data[1])):
                print("[PUSHUP ST-GCN] stgcn=ERROR", flush=True)
                return None, None

            p_bad = float(output_data[0])
            p_good = float(output_data[1])
            self.last_ml_bad_prob = p_bad
            self.last_ml_good_prob = p_good

            if p_bad >= ML_FAULT_CONFIDENCE_THRESHOLD:
                self.ml_posture_maintained = False
                print(
                    f"[PUSHUP ST-GCN] Flagged BAD FORM on full rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[PUSHUP ST-GCN] Approved rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            return p_bad, p_good
        except Exception as exc:
            self._log_error("_evaluate_rep_with_stgcn", exc)
            print("[PUSHUP ST-GCN] stgcn=ERROR", flush=True)
            return None, None

    def _reset_rep_tracking(self):
        self.rep_started = False
        self.depth_reached = False
        self.min_elbow_angle = 180.0
        self.max_ascent_elbow = 0.0
        self.ascent_base_elbow = 0.0
        self.stall_trough_elbow = 180.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_extension_top = True
        self.active_side = None
        self.prev_elbow_angle = None

        self.knees_off_floor = True
        self.core_maintained = True
        self.no_pike = True
        self.neck_neutral = True
        self.hands_aligned = True
        self.controlled_descent = True
        self.ml_posture_maintained = True

        self.knee_ground_frames = 0
        self.sag_frames = 0
        self.pike_frames = 0
        self.neck_frames = 0
        self.hand_misalign_frames = 0
        self.drop_frames = 0
        self.half_rep_frames = 0
        self.ml_fault_frames = 0

        self.frame_buffer = []

    def _start_new_descent(self, side_key, elbow_angle, landmarks):
        """Cleanly initializes a new DESCENDING rep strictly from PLANK or LOCKED_FAULT."""
        self._reset_rep_tracking()
        self.state = "DESCENDING"
        self.rep_started = True
        self.active_side = side_key
        self.min_elbow_angle = elbow_angle
        self.prev_elbow_angle = elbow_angle
        if len(self.frame_buffer) < MAX_REP_FRAMES:
            self.frame_buffer.append(self._extract_body_keypoints(landmarks))

    def _finalize_rep(
        self,
        is_bad_rep,
        reason_msg,
        elbow_angle,
        body_angle,
        return_to_plank_direct=False,
        rebound_restart_data=None,
        force_waiting=False,
    ):
        rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
        p_bad, p_good = self._evaluate_rep_with_stgcn(rep_num)
        if p_bad is not None and p_good is not None:
            ml_str = f"stgcn_bad={p_bad:.3f}, stgcn_good={p_good:.3f}"
        elif len(self.frame_buffer) < MIN_STGCN_REP_FRAMES:
            ml_str = f"stgcn=skipped({len(self.frame_buffer)} frames)"
        else:
            ml_str = "stgcn=ERROR"

        if not self.ml_posture_maintained and not is_bad_rep:
            is_bad_rep = True
            reason_msg = "Bad rep: AI detected elbow flare/breakdown! Hold plank to reset."

        if is_bad_rep:
            self.bad_reps += 1
            self.current_feedback = reason_msg
            print(
                f"[PUSHUP REP #{rep_num} -> BAD REP] reason={self.current_feedback} | "
                f"{ml_str} | min_elbow={self.min_elbow_angle:.1f}°",
                flush=True,
            )
            if rebound_restart_data is not None:
                r_side, r_elbow, r_landmarks = rebound_restart_data
                self._start_new_descent(r_side, r_elbow, r_landmarks)
                self.unlock_frames = 0
                self.locked_bent_anchor_elbow = None
            else:
                self._reset_rep_tracking()
                if force_waiting:
                    self.state = "WAITING"
                    self.is_ready = False
                    self.plank_frames = 0
                    self.locked_bent_anchor_elbow = None
                elif return_to_plank_direct:
                    self.state = "PLANK"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = None
                else:
                    self.state = "LOCKED_FAULT"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = elbow_angle
                    self.locked_repull_frames = 0
        else:
            self.good_reps += 1
            self.current_feedback = "Clean push-up! Good rep."
            print(
                f"[PUSHUP REP #{rep_num} -> GOOD REP] reason={self.current_feedback} | "
                f"{ml_str} | min_elbow={self.min_elbow_angle:.1f}°",
                flush=True,
            )
            self.state = "PLANK"
            self.locked_bent_anchor_elbow = None
            self._reset_rep_tracking()

        self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
        total_reps = self.good_reps + self.bad_reps + self.half_reps
        form_score = 100 if self.state == "PLANK" else 0
        return {
            "exercise": "Push-Up",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "elbow_angle": round(elbow_angle, 1),
            "body_angle": round(body_angle, 1),
            "depth_reached": self.depth_reached,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        try:
            return self._process_frame_inner(landmarks)
        except Exception as exc:
            self._log_error("process_frame", exc)
            total_reps = self.good_reps + self.bad_reps + self.half_reps
            form_score = 100 if self.state == "PLANK" else 0
            return {
                "exercise": "Push-Up",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback,
                "elbow_angle": 0.0,
                "body_angle": 0.0,
                "depth_reached": self.depth_reached,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

    def _process_frame_inner(self, landmarks):
        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        total_reps = self.good_reps + self.bad_reps + self.half_reps

        if landmarks is None or len(landmarks) < 33:
            self.out_of_view_frames += 1
            self.prev_elbow_angle = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self.min_elbow_angle <= MIN_VALID_REP_ELBOW_ANGLE:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Moved out of view mid-rep! Hold plank to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.plank_frames = 0
            form_score = 100 if self.state == "PLANK" else 0
            return {
                "exercise": "Push-Up",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Show full side profile on floor",
                "elbow_angle": 0.0,
                "body_angle": 0.0,
                "depth_reached": self.depth_reached,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        l_ear = landmarks[self.mp_pose.PoseLandmark.LEFT_EAR.value]
        r_ear = landmarks[self.mp_pose.PoseLandmark.RIGHT_EAR.value]
        l_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        r_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        l_elbow = landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value]
        r_elbow = landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW.value]
        l_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value]
        r_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]
        l_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value]
        r_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value]
        l_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value]
        r_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE.value]
        l_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value]
        r_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE.value]

        l_vis = sum([l_shoulder.visibility, l_elbow.visibility, l_wrist.visibility, l_hip.visibility, l_knee.visibility, l_ankle.visibility])
        r_vis = sum([r_shoulder.visibility, r_elbow.visibility, r_wrist.visibility, r_hip.visibility, r_knee.visibility, r_ankle.visibility])

        if max(l_vis, r_vis) < MIN_VISIBILITY_THRESHOLD:
            self.out_of_view_frames += 1
            self.prev_elbow_angle = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self.min_elbow_angle <= MIN_VALID_REP_ELBOW_ANGLE:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Left camera view mid-rep! Hold plank to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.plank_frames = 0
            form_score = 100 if self.state == "PLANK" else 0
            return {
                "exercise": "Push-Up",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Show full side profile on floor",
                "elbow_angle": 0.0,
                "body_angle": 0.0,
                "depth_reached": self.depth_reached,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        self.out_of_view_frames = 0

        if self.rep_started and self.active_side in ("left", "right"):
            use_right = (self.active_side == "right")
        else:
            use_right = (r_vis > l_vis)
        side_key = "right" if use_right else "left"

        active_ear = r_ear if use_right else l_ear
        active_shoulder = r_shoulder if use_right else l_shoulder
        active_elbow = r_elbow if use_right else l_elbow
        active_wrist = r_wrist if use_right else l_wrist
        active_hip = r_hip if use_right else l_hip
        active_knee = r_knee if use_right else l_knee
        active_ankle = r_ankle if use_right else l_ankle

        elbow_angle = calculate_angle(active_shoulder, active_elbow, active_wrist)
        body_angle = calculate_angle(active_shoulder, active_hip, active_ankle)
        knee_angle = calculate_angle(active_hip, active_knee, active_ankle)
        neck_angle = calculate_angle(active_ear, active_shoulder, active_hip)

        # Orientation check
        dy = abs(active_ankle.y - active_shoulder.y)
        dx = abs(active_ankle.x - active_shoulder.x)
        is_horizontal = dx > (dy * 0.90)

        # Knee on floor / knee-support check:
        # 1. Knee angle bent (not locked out)
        # 2. Knee landmark sagging toward floor near wrist plane level
        is_knee_on_floor = (knee_angle < MIN_KNEE_STRAIGHT_ANGLE) or (active_knee.y > max(active_hip.y, active_ankle.y) + 0.03)

        # ---------------------------------------------------------
        # 1. SETUP GUARD
        # ---------------------------------------------------------
        is_plank = (
            (elbow_angle >= SETUP_ELBOW_MIN_ANGLE)
            and (body_angle >= SETUP_BODY_MIN_ANGLE)
            and (knee_angle >= SETUP_KNEE_MIN_ANGLE)
            and not is_knee_on_floor
            and is_horizontal
        )

        if is_plank:
            self.plank_frames += 1
            self.rest_exit_frames = 0
            if self.plank_frames > SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.plank_frames = max(0, self.plank_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer = []
            if not is_horizontal:
                feedback_msg = "Get horizontal on floor"
            elif is_knee_on_floor or knee_angle < SETUP_KNEE_MIN_ANGLE:
                feedback_msg = "Lift knees off the floor! Hold full toe plank"
            else:
                feedback_msg = "Hold straight plank to begin"

            return {
                "exercise": "Push-Up",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": 0,
                "feedback": feedback_msg,
                "elbow_angle": round(elbow_angle, 1),
                "body_angle": round(body_angle, 1),
                "depth_reached": False,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        if self.state == "PLANK" and not is_plank:
            self.rest_exit_frames += 1
            if self.rest_exit_frames >= REST_EXIT_FRAMES:
                self.state = "WAITING"
                self.is_ready = False
                self.plank_frames = 0
                self.rest_exit_frames = 0
                self._reset_rep_tracking()
                return {
                    "exercise": "Push-Up",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": "Get down on the floor into a straight plank, knees off floor",
                    "elbow_angle": round(elbow_angle, 1),
                    "body_angle": round(body_angle, 1),
                    "depth_reached": False,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        # ---------------------------------------------------------
        # 2. KINEMATIC FORM TRIPWIRES (2-FRAME CONFIRMED LOW ELBOW)
        # ---------------------------------------------------------
        confirmed_low_elbow = (
            min(elbow_angle, self.prev_elbow_angle)
            if (self.rep_started and self.prev_elbow_angle is not None)
            else elbow_angle
        )

        if self.rep_started and self.state in ["DESCENDING", "BOTTOM", "ASCENDING"]:
            # A. Knee Touching Floor / Bending Tripwire
            if is_knee_on_floor:
                self.knee_ground_frames += 1
                if self.knee_ground_frames >= DEBOUNCE_KNEE_GROUND:
                    if self.knees_off_floor:
                        print(
                            f"[PUSHUP FAULT] Knees on floor / bent: knee_angle={knee_angle:.1f}° "
                            f"(min={MIN_KNEE_STRAIGHT_ANGLE}°)",
                            flush=True,
                        )
                    self.knees_off_floor = False
            else:
                self.knee_ground_frames = max(0, self.knee_ground_frames - 1)

            # B. Core Sagging (Banana Back)
            if (active_hip.y > active_shoulder.y + 0.04) and (body_angle < MIN_CORE_SAG_BODY_ANGLE):
                self.sag_frames += 1
                if self.sag_frames >= DEBOUNCE_SAG:
                    if self.core_maintained:
                        print(
                            f"[PUSHUP FAULT] Core sagging: body_angle={body_angle:.1f}° "
                            f"(min={MIN_CORE_SAG_BODY_ANGLE}°)",
                            flush=True,
                        )
                    self.core_maintained = False
            else:
                self.sag_frames = max(0, self.sag_frames - 1)

            # C. Hip Piking (Butt too high)
            if active_hip.y < active_shoulder.y and body_angle < MIN_CORE_PIKE_BODY_ANGLE:
                self.pike_frames += 1
                if self.pike_frames >= DEBOUNCE_PIKE:
                    if self.no_pike:
                        print(
                            f"[PUSHUP FAULT] Hip piking: body_angle={body_angle:.1f}° "
                            f"(min={MIN_CORE_PIKE_BODY_ANGLE}°)",
                            flush=True,
                        )
                    self.no_pike = False
            else:
                self.pike_frames = max(0, self.pike_frames - 1)

            # D. Neck Craning (Chin reaching to fake depth)
            if neck_angle < MIN_NECK_NEUTRAL_ANGLE:
                self.neck_frames += 1
                if self.neck_frames >= DEBOUNCE_NECK:
                    if self.neck_neutral:
                        print(
                            f"[PUSHUP FAULT] Neck craning: neck_angle={neck_angle:.1f}° "
                            f"(min={MIN_NECK_NEUTRAL_ANGLE}°)",
                            flush=True,
                        )
                    self.neck_neutral = False
            else:
                self.neck_frames = max(0, self.neck_frames - 1)

            # E. Hand Asymmetry / Stagger Check
            if l_wrist.visibility > 0.45 and r_wrist.visibility > 0.45:
                vertical_wrist_diff = abs(l_wrist.y - r_wrist.y)
                horizontal_wrist_stagger = abs(l_wrist.x - r_wrist.x)
                if vertical_wrist_diff > MAX_WRIST_Y_DIFF or horizontal_wrist_stagger > MAX_WRIST_X_STAGGER:
                    self.hand_misalign_frames += 1
                    if self.hand_misalign_frames >= DEBOUNCE_HAND_MISALIGN:
                        if self.hands_aligned:
                            print(
                                f"[PUSHUP FAULT] Hands misaligned: y_diff={vertical_wrist_diff:.3f} "
                                f"(max={MAX_WRIST_Y_DIFF}), x_stagger={horizontal_wrist_stagger:.3f} "
                                f"(max={MAX_WRIST_X_STAGGER})",
                                flush=True,
                            )
                        self.hands_aligned = False
                else:
                    self.hand_misalign_frames = max(0, self.hand_misalign_frames - 1)

            self.min_elbow_angle = min(self.min_elbow_angle, confirmed_low_elbow)

        # ---------------------------------------------------------
        # 3. STATE MACHINE (STRICT PLANK START + REBOUND/STALL/RECOVERY)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_plank:
                self.unlock_frames += 1
                self.locked_repull_frames = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state = "PLANK"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = None
                    self._reset_rep_tracking()
                    self.current_feedback = "Reset complete! Keep knees locked and lower chest."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor_elbow is not None and is_horizontal:
                    self.locked_bent_anchor_elbow = min(self.locked_bent_anchor_elbow, elbow_angle)
                    if (
                        (self.locked_bent_anchor_elbow - elbow_angle) >= LOCKED_BENT_REPULL_DELTA
                        and elbow_angle <= DESCENDING_START_ELBOW_ANGLE
                    ):
                        self.locked_repull_frames += 1
                        if self.locked_repull_frames >= DEBOUNCE_LOCKED_REPULL:
                            self.locked_bent_anchor_elbow = None
                            self.locked_repull_frames = 0
                            self._start_new_descent(side_key, elbow_angle, landmarks)
                            started_this_frame = True
                    else:
                        self.locked_repull_frames = max(0, self.locked_repull_frames - 1)

            if not started_this_frame:
                return {
                    "exercise": "Push-Up",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": self.current_feedback,
                    "elbow_angle": round(elbow_angle, 1),
                    "body_angle": round(body_angle, 1),
                    "depth_reached": False,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        if self.state == "WAITING" and self.is_ready:
            self.state = "PLANK"
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower chest toward the floor!"

        # Descent initiated strictly from PLANK via _start_new_descent
        elif self.state == "PLANK" and elbow_angle <= DESCENDING_START_ELBOW_ANGLE:
            self._start_new_descent(side_key, elbow_angle, landmarks)
            started_this_frame = True
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower chest to 90 degrees..."

        # Full ROM: Elbows <= 90°
        elif self.state == "DESCENDING" and not started_this_frame and confirmed_low_elbow <= FULL_DEPTH_MAX_ELBOW_ANGLE:
            self.depth_reached = True
            self.half_rep_frames = 0
            self.state = "BOTTOM"
            if self.post_rep_timer == 0:
                self.current_feedback = "Depth hit! Drive floor away."

        elif self.state == "BOTTOM" and elbow_angle > ASCENDING_START_ELBOW_ANGLE:
            self.state = "ASCENDING"
            self.ascent_base_elbow = self.min_elbow_angle
            self.max_ascent_elbow = elbow_angle
            self.stall_trough_elbow = elbow_angle
            self.stall_frames = 0
            self.rebound_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Push back to full lockout!"

        # Incomplete rep: Early reversal check with debounce
        elif self.state == "DESCENDING" and not started_this_frame and not self.depth_reached and (elbow_angle - self.min_elbow_angle) > EARLY_ASCENT_DELTA:
            self.half_rep_frames += 1
            if self.half_rep_frames >= DEBOUNCE_HALF_REP:
                self.state = "ASCENDING"
                self.ascent_base_elbow = self.min_elbow_angle
                self.max_ascent_elbow = elbow_angle
                self.stall_trough_elbow = elbow_angle
                self.stall_frames = 0
                self.rebound_frames = 0
                self.current_feedback = "Incomplete depth! Pushing up early..."
        else:
            self.half_rep_frames = max(0, self.half_rep_frames - 1)

        if self.state == "ASCENDING":
            self.max_ascent_elbow = max(self.max_ascent_elbow, elbow_angle)
            ascended_enough = (self.max_ascent_elbow - self.ascent_base_elbow) >= RECOVERY_MIN_ASCENT_DELTA
            if not self.depth_reached and not ascended_enough and confirmed_low_elbow <= FULL_DEPTH_MAX_ELBOW_ANGLE:
                self.depth_reached = True
                self.state = "BOTTOM"
                self.rebound_frames = 0
                self.stall_frames = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Depth hit! Drive floor away."
            else:
                rebounding_down = (
                    (self.max_ascent_elbow - self.ascent_base_elbow) >= MIN_DESCENT_FOR_PARTIAL_REP
                    and self.max_ascent_elbow <= PARTIAL_BOTTOM_REBOUND_MAX_ANGLE
                    and (self.max_ascent_elbow - elbow_angle) > PARTIAL_BOTTOM_REBOUND_DELTA
                )
                if rebounding_down:
                    self.rebound_frames += 1
                    if self.rebound_frames >= REBOUND_DEBOUNCE:
                        self.full_extension_top = False
                else:
                    self.rebound_frames = max(0, self.rebound_frames - 1)

                if (self.max_ascent_elbow - self.ascent_base_elbow) >= MIN_DESCENT_FOR_PARTIAL_REP and elbow_angle < REP_COMPLETE_ELBOW_ANGLE:
                    if elbow_angle >= self.stall_trough_elbow + ASCENT_STALL_PROGRESS_DEG:
                        self.stall_trough_elbow = elbow_angle
                        self.stall_frames = 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= ASCENT_STALL_FRAMES:
                            self.full_extension_top = False
                else:
                    self.stall_frames = 0
                    self.stall_trough_elbow = elbow_angle

        # Record NTU-25 skeleton frame during active rep for full-rep ST-GCN evaluation
        if self.rep_started and not started_this_frame and self.state in ["DESCENDING", "BOTTOM", "ASCENDING"]:
            if len(self.frame_buffer) < MAX_REP_FRAMES:
                self.frame_buffer.append(self._extract_body_keypoints(landmarks))

        # Eccentric drop detector
        if self.rep_started and not started_this_frame and self.state in ["DESCENDING", "ASCENDING"]:
            if self.prev_elbow_angle is not None:
                drop_speed = self.prev_elbow_angle - elbow_angle
                if drop_speed > ECCENTRIC_DROP_SPEED_MAX:
                    self.drop_frames += 1
                    if self.drop_frames >= DEBOUNCE_DROP:
                        if self.controlled_descent:
                            print(
                                f"[PUSHUP FAULT] Uncontrolled descent speed: {drop_speed:.1f} deg/frame "
                                f"(max={ECCENTRIC_DROP_SPEED_MAX})",
                                flush=True,
                            )
                        self.controlled_descent = False
                else:
                    self.drop_frames = max(0, self.drop_frames - 1)
            self.prev_elbow_angle = elbow_angle
        elif not started_this_frame:
            self.prev_elbow_angle = None
        else:
            self.prev_elbow_angle = elbow_angle

        # ---------------------------------------------------------
        # 4. REP COMPLETION & THREE-TIER EVALUATION
        # ---------------------------------------------------------
        if self.rep_started and not started_this_frame and elbow_angle >= REP_COMPLETE_ELBOW_ANGLE:
            self.complete_frames += 1
        else:
            self.complete_frames = 0

        rebounded_without_lockout = (not self.full_extension_top) and (self.rebound_frames >= REBOUND_DEBOUNCE)
        stalled_finish = (not self.full_extension_top) and (self.stall_frames >= ASCENT_STALL_FRAMES)
        can_complete_phase = self.state in ["DESCENDING", "BOTTOM", "ASCENDING"]

        if self.rep_started and not started_this_frame and can_complete_phase and (
            self.complete_frames >= DEBOUNCE_COMPLETE or rebounded_without_lockout or stalled_finish
        ):
            if (
                self.min_elbow_angle > MIN_VALID_REP_ELBOW_ANGLE
                and not self.depth_reached
                and self.knees_off_floor
                and self.core_maintained
                and self.no_pike
                and self.neck_neutral
                and self.hands_aligned
                and self.full_extension_top
            ):
                self._reset_rep_tracking()
                self.state = "PLANK"
                return {
                    "exercise": "Push-Up",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 100,
                    "feedback": self.current_feedback,
                    "elbow_angle": round(elbow_angle, 1),
                    "body_angle": round(body_angle, 1),
                    "depth_reached": self.depth_reached,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

            is_bad_rep = False
            reason_msg = self.current_feedback

            if not self.knees_off_floor:
                reason_msg = "Bad rep: Knees touched floor! Push-ups must be on toes. Hold plank to reset."
                is_bad_rep = True
            elif not self.hands_aligned:
                reason_msg = "Bad rep: Uneven hand placement! Align hands evenly and hold plank to reset."
                is_bad_rep = True
            elif not self.core_maintained:
                reason_msg = "Bad rep: Core collapsed! Do not sag hips. Hold plank to reset."
                is_bad_rep = True
            elif not self.no_pike:
                reason_msg = "Bad rep: Butt too high! Maintain straight plank and hold plank to reset."
                is_bad_rep = True
            elif not self.neck_neutral:
                reason_msg = "Bad rep: Neutral neck! Do not drop chin. Hold plank to reset."
                is_bad_rep = True
            elif not self.controlled_descent:
                reason_msg = "Bad rep: Control the negative! Do not drop to floor. Hold plank to reset."
                is_bad_rep = True
            elif not self.full_extension_top:
                reason_msg = "Bad rep: Incomplete lockout! Push all the way back to straight arms."
                is_bad_rep = True
            elif not self.depth_reached:
                reason_msg = "Bad rep: Incomplete depth! Lower chest to 90° and hold plank to reset."
                is_bad_rep = True

            if not is_bad_rep and not self.ml_posture_maintained:
                reason_msg = "Bad rep: AI detected elbow flare/breakdown! Hold plank to reset."
                is_bad_rep = True

            rebound_data = (
                (side_key, elbow_angle, landmarks)
                if (rebounded_without_lockout and is_horizontal and elbow_angle <= DESCENDING_START_ELBOW_ANGLE)
                else None
            )
            return self._finalize_rep(
                is_bad_rep,
                reason_msg,
                elbow_angle,
                body_angle,
                return_to_plank_direct=(self.complete_frames >= DEBOUNCE_COMPLETE and is_plank),
                rebound_restart_data=rebound_data,
            )

        # Dynamic Scoring (100% when PLANK; depth penalty only while ASCENDING)
        if self.state == "PLANK":
            form_score = 100
        else:
            form_score = max(0, min(100, int(100 - abs(elbow_angle - 90) * 0.4)))
        if not self.knees_off_floor: form_score -= 40
        if not self.core_maintained: form_score -= 30
        if not self.no_pike: form_score -= 25
        if not self.hands_aligned: form_score -= 20
        if not self.neck_neutral: form_score -= 15
        if not self.controlled_descent: form_score -= 20
        if not self.ml_posture_maintained: form_score -= 30
        if not self.depth_reached and self.state == "ASCENDING": form_score -= 25
        form_score = max(0, form_score)

        return {
            "exercise": "Push-Up",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "elbow_angle": round(elbow_angle, 1),
            "body_angle": round(body_angle, 1),
            "depth_reached": self.depth_reached,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }