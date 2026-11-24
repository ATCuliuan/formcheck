import os
import sys
import traceback
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# =====================================================================
# TRACKER TUNING CONFIGURATION (SAGITTAL / SIDE VIEW)
# =====================================================================

# 1. Setup & Starting Guard Parameters
SETUP_KNEE_MIN_ANGLE = 160.0         # Knees extended to confirm tall standing posture
SETUP_HIP_MIN_ANGLE = 155.0          # Hips extended to confirm tall standing posture
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.45 # Max shoulder width / torso length for profile view
SETUP_MAX_ANKLE_SPREAD_RATIO = 0.35  # Max horizontal ankle distance / torso_len when standing tall
SETUP_MIN_READY_FRAMES = 8           # Consecutive frames standing upright to confirm READY
UNLOCK_RESET_FRAMES = 15             # Frames standing tall to clear LOCKED_FAULT (~0.5s)
MIN_VISIBILITY_THRESHOLD = 2.0       # Minimum landmark visibility for profile detection
MIN_LANDMARK_VISIBILITY = 0.35       # Minimum active landmark visibility before counting out-of-view
OUT_OF_VIEW_RESET_FRAMES = 15        # Frames out of view before full state reset (survives brief blinks)
REST_EXIT_FRAMES = 14                # Frames leaving standing setup while resting before returning to WAITING
BASELINE_EXPONENTIAL_ALPHA = 0.90    # Moving average weight for stance baseline
BASELINE_NEW_SAMPLE_WEIGHT = 0.10    # Sample update weight for stance baseline

# 2. Strict Kinematic & Form Thresholds
MIN_LUNGE_STRIDE_RATIO = 0.45        # Minimum horizontal ankle separation required during Step 2 (Step Backward)
MIN_ARM_HANG_ELBOW_ANGLE = 125.0     # Dumbbells held down at sides (prevents curling weights up)
MAX_TORSO_FORWARD_LEAN_DEG = 28.0    # Max torso forward tilt from vertical (replaces buggy hip-knee angle)
MAX_FRONT_SHIN_DISPLACEMENT = 0.42  # Max horizontal drift between front knee and ankle (vertical shin check)
ECCENTRIC_DROP_SPEED_MAX = 25.0      # Maximum descent speed (deg/frame) before flagging free-fall
EARLY_REVERSAL_DELTA = 22.0        # Early upward bounce delta before reaching depth

# 3. Pull Depth, Half-Rep & Return / Completion Thresholds
FULL_LUNGE_BACK_KNEE_ANGLE = 112.0  # Back knee bending to <= 105° confirms deep lunge
FULL_LUNGE_FRONT_KNEE_ANGLE = 115.0 # Front knee bending to <= 110° confirms both knees bent ~90°
HALF_LUNGE_BACK_KNEE_ANGLE = 118.0   # Reaching between 105° and 130° flags half rep (counted as bad rep)
DESCENT_START_KNEE_ANGLE = 145.0     # Dropping below this initiates DESCENDING
ASCENT_START_KNEE_ANGLE = 110.0      # Rising from bottom initiates ASCENDING
REP_COMPLETE_KNEE_ANGLE = 158.0      # Standing extension lockout to complete rep
MIN_VALID_REP_KNEE_DELTA = 14.0
MIN_ASCENT_FOR_PARTIAL_REP = 16.0
PARTIAL_BOTTOM_REBOUND_MAX_ANGLE = 125.0
PARTIAL_BOTTOM_REBOUND_DELTA = 10.0
ASCENT_STALL_FRAMES = 24
ASCENT_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_REKICK_DELTA = 14.0
RECOVERY_MIN_ASCENT_DELTA = 18.0

# 4. Debounce Frame Thresholds
DEBOUNCE_PROFILE = 4                 # Frames before flagging lost side profile
DEBOUNCE_TORSO = 4                   # Frames before flagging torso lean
DEBOUNCE_SHIN = 4                    # Frames before flagging forward front knee drift
DEBOUNCE_ARMS = 4                    # Frames before flagging curled dumbbells
DEBOUNCE_DROP = 2                    # Frames before flagging uncontrolled drop
DEBOUNCE_HALF_REP = 6              # Frames before confirming premature reversal
DEBOUNCE_ML_FAULT = 5                # Consecutive frames required to trip ML fault
DEBOUNCE_COMPLETE = 2
REBOUND_DEBOUNCE = 3
DEBOUNCE_LOCKED_REPULL = 3

# 5. Full-Rep ST-GCN Settings (Matches plank_core_exercises mask & normalization)
# ST-GCN already ends in Dense(2, activation="softmax") - read probabilities directly (no double softmax)
ML_FAULT_CONFIDENCE_THRESHOLD = 0.90
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30                 # ST-GCN temporal frame buffer size
MAX_REP_FRAMES = 600
DUMBBELL_REVERSE_LUNGE_MASKED_JOINTS = (13, 14, 15, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40        # Feedback display duration post-rep

# =====================================================================


class DumbbellReverseLungeTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = 0
        self.bad_reps = 0
        self.half_reps = 0

        self.rep_started = False
        self.depth_reached = False
        self.half_depth_reached = False
        self.stride_achieved = False
        self.start_back_knee_angle = 175.0
        self.min_back_knee_angle = 180.0
        self.min_front_knee_angle = 180.0
        self.max_ascent_knee = 0.0
        self.ascent_base_knee = 0.0
        self.stall_trough_knee = 180.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_return_standing = True
        self.locked_back_leg = None          # Locks 'left' or 'right' during a rep to prevent mid-rep jitter swaps
        self.active_side = None
        self.prev_knee_angle = None

        # Posture Tripwires (SIDE / SAGITTAL VIEW)
        self.is_side_view = True
        self.torso_upright = True
        self.front_shin_vertical = True
        self.arms_at_sides = True
        self.controlled_descent = True
        self.ml_posture_maintained = True

        self.baseline_ankle_y = None

        # Last ST-GCN rep evaluation telemetry
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None

        # Debounce & Lifecycle counters
        self.profile_frames = 0
        self.torso_frames = 0
        self.shin_frames = 0
        self.arm_frames = 0
        self.drop_frames = 0
        self.reversal_frames = 0
        self.ml_fault_frames = 0
        self.out_of_view_frames = 0
        self.rest_exit_frames = 0
        self.standing_frames = 0
        self.unlock_frames = 0
        self.locked_bent_anchor_knee = None
        self.locked_repull_frames = 0
        self.post_rep_timer = 0
        self.is_ready = False

        self.current_feedback = "Stand sideways to camera with feet together and dumbbells at sides"
        self.mp_pose = mp.solutions.pose

        # Full-rep NTU-25 skeleton collector (resampled to 30 frames at rep completion)
        self.sequence_length = SEQUENCE_LENGTH
        self.frame_buffer = []

        # Load TFLite model
        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_dumbbell_reverse_lunge.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(
                    f"[REVERSE LUNGE ST-GCN] Loaded {model_path} | "
                    f"input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}",
                    flush=True,
                )
            except Exception as exc:
                self._log_error("__init__", exc)
                self.interpreter = None
        else:
            print(f"[REVERSE LUNGE ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _log_error(self, func_name, exc):
        _, _, tb = sys.exc_info()
        frames = traceback.extract_tb(tb) if tb else []
        deepest = frames[-1] if frames else None
        line_no = deepest.lineno if deepest else -1
        src_line = deepest.line if deepest else ""
        print(
            f"[REVERSE LUNGE ERROR] {func_name} line={line_no} ({type(exc).__name__}): {exc} | code: {src_line}",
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

        for j in DUMBBELL_REVERSE_LUNGE_MASKED_JOINTS:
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
                f"[REVERSE LUNGE ST-GCN] Shape mismatch: expected={tuple(expected_shape)} actual={tuple(tensor.shape)}",
                flush=True,
            )
        return tensor

    def _evaluate_rep_with_stgcn(self, rep_num):
        """Runs ST-GCN once at rep completion using direct softmax output probabilities."""
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None
        frame_count = len(self.frame_buffer)

        if self.interpreter is None or frame_count < MIN_STGCN_REP_FRAMES:
            print(f"[REVERSE LUNGE ST-GCN] stgcn=skipped(<{MIN_STGCN_REP_FRAMES} frames)", flush=True)
            return None, None

        try:
            tensor_input = self._prepare_stgcn_sequence(self.frame_buffer)
            self.interpreter.set_tensor(self.input_details[0]["index"], tensor_input)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
            print(f"[DEBUG ST-GCN] out_shape={self.output_details[0]['shape']} out_dtype={self.output_details[0]['dtype']} output_data={output_data}", flush=True)

            if len(output_data) < 2 or not (np.isfinite(output_data[0]) and np.isfinite(output_data[1])):
                print("[REVERSE LUNGE ST-GCN] stgcn=ERROR", flush=True)
                return None, None

            p_bad = float(output_data[0])
            p_good = float(output_data[1])
            self.last_ml_bad_prob = p_bad
            self.last_ml_good_prob = p_good

            if p_bad >= ML_FAULT_CONFIDENCE_THRESHOLD:
                self.ml_posture_maintained = False
                print(
                    f"[REVERSE LUNGE ST-GCN] Flagged BAD FORM on full rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[REVERSE LUNGE ST-GCN] Approved rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            return p_bad, p_good
        except Exception as exc:
            self._log_error("_evaluate_rep_with_stgcn", exc)
            print("[REVERSE LUNGE ST-GCN] stgcn=ERROR", flush=True)
            return None, None

    def _reset_rep_tracking(self):
        self.rep_started = False
        self.depth_reached = False
        self.half_depth_reached = False
        self.stride_achieved = False
        self.start_back_knee_angle = 175.0
        self.min_back_knee_angle = 180.0
        self.min_front_knee_angle = 180.0
        self.max_ascent_knee = 0.0
        self.ascent_base_knee = 0.0
        self.stall_trough_knee = 180.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_return_standing = True
        self.locked_back_leg = None
        self.active_side = None
        self.reversal_frames = 0
        self.prev_knee_angle = None

        self.is_side_view = True
        self.torso_upright = True
        self.front_shin_vertical = True
        self.arms_at_sides = True
        self.controlled_descent = True
        self.ml_posture_maintained = True

        self.profile_frames = 0
        self.torso_frames = 0
        self.shin_frames = 0
        self.arm_frames = 0
        self.drop_frames = 0
        self.ml_fault_frames = 0

        self.frame_buffer = []

    def _start_new_lunge(self, back_leg_key, back_knee_angle, has_lunge_stride, landmarks):
        """Cleanly initializes a new DESCENDING reverse lunge strictly from STANDING or LOCKED_FAULT."""
        self._reset_rep_tracking()
        self.state = "DESCENDING"
        self.rep_started = True
        self.locked_back_leg = back_leg_key
        self.stride_achieved = has_lunge_stride
        self.start_back_knee_angle = back_knee_angle
        self.min_back_knee_angle = back_knee_angle
        self.prev_knee_angle = back_knee_angle
        if len(self.frame_buffer) < MAX_REP_FRAMES:
            self.frame_buffer.append(self._extract_body_keypoints(landmarks))

    def _finalize_rep(
        self,
        is_bad_rep,
        reason_msg,
        front_knee_angle,
        back_knee_angle,
        is_half_rep=False,
        return_to_standing_direct=False,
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
            is_half_rep = False
            reason_msg = "Bad rep: AI flagged poor lunge posture. Stand tall to reset."

        if is_bad_rep or is_half_rep:
            self.bad_reps += 1
            self.current_feedback = reason_msg
            suffix = " (HALF REP)" if is_half_rep and not is_bad_rep else ""
            print(
                f"[REVERSE LUNGE REP #{rep_num} -> BAD REP{suffix}] "
                f"Reason: {self.current_feedback} | {ml_str} | "
                f"min_back={self.min_back_knee_angle:.1f}°, min_front={self.min_front_knee_angle:.1f}°",
                flush=True,
            )
            if rebound_restart_data is not None:
                r_leg, r_knee, r_stride, r_landmarks = rebound_restart_data
                self._start_new_lunge(r_leg, r_knee, r_stride, r_landmarks)
                self.unlock_frames = 0
                self.locked_bent_anchor_knee = None
            else:
                self._reset_rep_tracking()
                if force_waiting:
                    self.state = "WAITING"
                    self.is_ready = False
                    self.standing_frames = 0
                    self.locked_bent_anchor_knee = None
                elif return_to_standing_direct:
                    self.state = "STANDING"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_knee = None
                else:
                    self.state = "LOCKED_FAULT"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_knee = back_knee_angle
                    self.locked_repull_frames = 0
        else:
            self.good_reps += 1
            self.current_feedback = "Clean reverse lunge! Great 90° depth and drive."
            print(
                f"[REVERSE LUNGE REP #{rep_num} -> GOOD REP] "
                f"Reason: {self.current_feedback} | {ml_str} | "
                f"min_back={self.min_back_knee_angle:.1f}°, min_front={self.min_front_knee_angle:.1f}°",
                flush=True,
            )
            self.state = "STANDING"
            self.locked_bent_anchor_knee = None
            self._reset_rep_tracking()

        self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
        total_reps = self.good_reps + self.bad_reps + self.half_reps
        form_score = 100 if self.state == "STANDING" else 0
        return {
            "exercise": "Dumbbell Reverse Lunge",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "front_knee": round(front_knee_angle, 1),
            "back_knee": round(back_knee_angle, 1),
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
            form_score = 100 if self.state == "STANDING" else 0
            return {
                "exercise": "Dumbbell Reverse Lunge",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback,
                "front_knee": 0.0,
                "back_knee": 0.0,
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
            self.prev_knee_angle = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and (self.start_back_knee_angle - self.min_back_knee_angle) >= MIN_VALID_REP_KNEE_DELTA:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Moved out of camera frame mid-rep! Stand tall to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.standing_frames = 0
            form_score = 100 if self.state == "STANDING" else 0
            return {
                "exercise": "Dumbbell Reverse Lunge",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Step back: Full lower body not visible",
                "front_knee": 0.0,
                "back_knee": 0.0,
                "depth_reached": self.depth_reached,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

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

        l_vis = sum([l_hip.visibility, l_knee.visibility, l_ankle.visibility])
        r_vis = sum([r_hip.visibility, r_knee.visibility, r_ankle.visibility])

        if max(l_vis, r_vis) < MIN_VISIBILITY_THRESHOLD:
            self.out_of_view_frames += 1
            self.prev_knee_angle = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and (self.start_back_knee_angle - self.min_back_knee_angle) >= MIN_VALID_REP_KNEE_DELTA:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Left camera view mid-rep! Stand tall to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.standing_frames = 0
            form_score = 100 if self.state == "STANDING" else 0
            return {
                "exercise": "Dumbbell Reverse Lunge",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Step back: Full lower body not visible",
                "front_knee": 0.0,
                "back_knee": 0.0,
                "depth_reached": self.depth_reached,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        self.out_of_view_frames = 0

        active_shoulder = r_shoulder if r_vis > l_vis else l_shoulder
        active_elbow = r_elbow if r_vis > l_vis else l_elbow
        active_wrist = r_wrist if r_vis > l_vis else l_wrist
        active_hip = r_hip if r_vis > l_vis else l_hip

        # Side profile & stride metrics (exact original logic from dumbbell_reverse_lunge_4.py)
        torso_len = np.hypot(active_shoulder.x - active_hip.x, active_shoulder.y - active_hip.y) or 0.40
        shoulder_span_x = abs(l_shoulder.x - r_shoulder.x)
        shoulder_span_ratio = shoulder_span_x / torso_len
        is_side = shoulder_span_ratio < SETUP_MAX_SHOULDER_SPAN_RATIO

        # Horizontal foot separation (Step 1 feet together vs Step 2 backward lunge stride)
        ankle_spread_ratio = abs(l_ankle.x - r_ankle.x) / torso_len
        feet_together = ankle_spread_ratio <= SETUP_MAX_ANKLE_SPREAD_RATIO
        has_lunge_stride = ankle_spread_ratio >= MIN_LUNGE_STRIDE_RATIO

        # Arm hang check (Step 1: Hold dumbbells at sides)
        active_elbow_angle = calculate_angle(active_shoulder, active_elbow, active_wrist)
        is_arm_hanging = (active_elbow_angle >= MIN_ARM_HANG_ELBOW_ANGLE) or (active_wrist.y >= active_hip.y - 0.05)

        # True vertical torso lean angle (0° = dead vertical upright)
        torso_dx = abs(active_shoulder.x - active_hip.x)
        torso_dy = max(abs(active_hip.y - active_shoulder.y), 0.10)
        torso_lean_deg = np.degrees(np.arctan2(torso_dx, torso_dy))
        is_torso_tall = torso_lean_deg <= MAX_TORSO_FORWARD_LEAN_DEG

        # Bilateral knee angles
        l_knee_angle = calculate_angle(l_hip, l_knee, l_ankle)
        r_knee_angle = calculate_angle(r_hip, r_knee, r_ankle)

        if self.rep_started and self.locked_back_leg is not None:
            use_left_as_back = (self.locked_back_leg == "left")
        else:
            use_left_as_back = (l_knee.y > r_knee.y)
        back_leg_key = "left" if use_left_as_back else "right"

        if use_left_as_back:
            back_knee_angle = l_knee_angle
            front_knee_angle = r_knee_angle
            front_knee = r_knee
            front_ankle = r_ankle
        else:
            back_knee_angle = r_knee_angle
            front_knee_angle = l_knee_angle
            front_knee = l_knee
            front_ankle = l_ankle

        # Front shin verticality check (prevents front knee shooting over toe)
        front_shin_len = np.hypot(front_knee.x - front_ankle.x, front_knee.y - front_ankle.y) or 0.35
        front_shin_drift = abs(front_knee.x - front_ankle.x) / front_shin_len
        is_shin_vertical = front_shin_drift <= MAX_FRONT_SHIN_DISPLACEMENT

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Step 1: Stand Tall, Feet Together, Dumbbells at Sides)
        # ---------------------------------------------------------
        is_standing = (
            (front_knee_angle > SETUP_KNEE_MIN_ANGLE)
            and (back_knee_angle > SETUP_KNEE_MIN_ANGLE)
            and feet_together
            and is_torso_tall
            and is_arm_hanging
            and is_side
        )

        if is_standing:
            self.standing_frames += 1
            self.rest_exit_frames = 0
            if self.baseline_ankle_y is None:
                self.baseline_ankle_y = max(l_ankle.y, r_ankle.y)
            elif not self.rep_started:
                self.baseline_ankle_y = (
                    BASELINE_EXPONENTIAL_ALPHA * self.baseline_ankle_y
                    + BASELINE_NEW_SAMPLE_WEIGHT * max(l_ankle.y, r_ankle.y)
                )
            if self.standing_frames > SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.standing_frames = max(0, self.standing_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer = []
            if not is_side:
                feedback_msg = "Turn sideways to camera"
            elif not feet_together:
                feedback_msg = "Stand tall with feet hip-width apart (aligned side-by-side)"
            elif not is_arm_hanging:
                feedback_msg = "Hold dumbbells down at your sides"
            else:
                feedback_msg = "Stand tall with chest up to begin reverse lunge"
            return {
                "exercise": "Dumbbell Reverse Lunge",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": 0,
                "feedback": feedback_msg,
                "front_knee": round(front_knee_angle, 1),
                "back_knee": round(back_knee_angle, 1),
                "depth_reached": False,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        if self.state == "STANDING" and not is_standing:
            self.rest_exit_frames += 1
            if self.rest_exit_frames >= REST_EXIT_FRAMES:
                self.state = "WAITING"
                self.is_ready = False
                self.standing_frames = 0
                self.rest_exit_frames = 0
                self._reset_rep_tracking()
                return {
                    "exercise": "Dumbbell Reverse Lunge",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": "Stand sideways to camera with feet together and dumbbells at sides",
                    "front_knee": round(front_knee_angle, 1),
                    "back_knee": round(back_knee_angle, 1),
                    "depth_reached": False,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        # ---------------------------------------------------------
        # 2. KINEMATIC FORM TRIPWIRES (2-FRAME CONFIRMED MIN KNEE)
        # ---------------------------------------------------------
        confirmed_low_back_knee = (
            min(back_knee_angle, self.prev_knee_angle)
            if (self.rep_started and self.prev_knee_angle is not None)
            else back_knee_angle
        )

        if self.rep_started and self.state in ["DESCENDING", "BOTTOM", "ASCENDING"]:
            if has_lunge_stride:
                self.stride_achieved = True

            if not is_side:
                self.profile_frames += 1
                if self.profile_frames >= DEBOUNCE_PROFILE:
                    if self.is_side_view:
                        print(
                            f"[REVERSE LUNGE FAULT] Lost side view: shoulder_span_ratio={shoulder_span_ratio:.2f} "
                            f"(max={SETUP_MAX_SHOULDER_SPAN_RATIO})",
                            flush=True,
                        )
                    self.is_side_view = False
            else:
                self.profile_frames = max(0, self.profile_frames - 1)

            # Torso collapse forward check (measured against true vertical)
            if not is_torso_tall:
                self.torso_frames += 1
                if self.torso_frames >= DEBOUNCE_TORSO:
                    if self.torso_upright:
                        print(
                            f"[REVERSE LUNGE FAULT] Torso leaned forward: torso_lean_deg={torso_lean_deg:.1f}° "
                            f"(max={MAX_TORSO_FORWARD_LEAN_DEG}°)",
                            flush=True,
                        )
                    self.torso_upright = False
            else:
                self.torso_frames = max(0, self.torso_frames - 1)

            # Front shin verticality check
            if not is_shin_vertical:
                self.shin_frames += 1
                if self.shin_frames >= DEBOUNCE_SHIN:
                    if self.front_shin_vertical:
                        print(
                            f"[REVERSE LUNGE FAULT] Front shin drifted past ankle: drift={front_shin_drift:.2f} "
                            f"(max={MAX_FRONT_SHIN_DISPLACEMENT})",
                            flush=True,
                        )
                    self.front_shin_vertical = False
            else:
                self.shin_frames = max(0, self.shin_frames - 1)

            # Arms at sides check
            if not is_arm_hanging:
                self.arm_frames += 1
                if self.arm_frames >= DEBOUNCE_ARMS:
                    if self.arms_at_sides:
                        print(
                            f"[REVERSE LUNGE FAULT] Dumbbells raised/curled: elbow_angle={active_elbow_angle:.1f}°",
                            flush=True,
                        )
                    self.arms_at_sides = False
            else:
                self.arm_frames = max(0, self.arm_frames - 1)

            self.min_back_knee_angle = min(self.min_back_knee_angle, confirmed_low_back_knee)
            self.min_front_knee_angle = min(self.min_front_knee_angle, front_knee_angle)

        # ---------------------------------------------------------
        # 3. STATE MACHINE (STRICT STANDING START + REBOUND/STALL/RECOVERY)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_standing:
                self.unlock_frames += 1
                self.locked_repull_frames = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state = "STANDING"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_knee = None
                    self._reset_rep_tracking()
                    self.current_feedback = "Reset complete! Step backward into a lunge."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor_knee is not None and is_side:
                    self.locked_bent_anchor_knee = min(self.locked_bent_anchor_knee, back_knee_angle)
                    if (
                        (self.locked_bent_anchor_knee - back_knee_angle) >= LOCKED_BENT_REKICK_DELTA
                        and back_knee_angle < DESCENT_START_KNEE_ANGLE
                    ):
                        self.locked_repull_frames += 1
                        if self.locked_repull_frames >= DEBOUNCE_LOCKED_REPULL:
                            self.locked_bent_anchor_knee = None
                            self.locked_repull_frames = 0
                            self._start_new_lunge(back_leg_key, back_knee_angle, has_lunge_stride, landmarks)
                            started_this_frame = True
                    else:
                        self.locked_repull_frames = max(0, self.locked_repull_frames - 1)

            if not started_this_frame:
                return {
                    "exercise": "Dumbbell Reverse Lunge",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": self.current_feedback,
                    "front_knee": round(front_knee_angle, 1),
                    "back_knee": round(back_knee_angle, 1),
                    "depth_reached": False,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        if self.state == "WAITING" and self.is_ready:
            self.state = "STANDING"
            if self.post_rep_timer == 0:
                self.current_feedback = "Step backward and lower both knees to ~90°"

        # Step 2: Step backward & lower body initiates strictly from STANDING
        elif self.state == "STANDING" and back_knee_angle < DESCENT_START_KNEE_ANGLE:
            self._start_new_lunge(back_leg_key, back_knee_angle, has_lunge_stride, landmarks)
            started_this_frame = True
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower straight down, keep torso upright..."

        # Step 3: Full Lunge depth (Both knees bent ~90°: back knee <= 105° and front knee <= 110°)
        elif (
            self.state == "DESCENDING"
            and not started_this_frame
            and confirmed_low_back_knee <= FULL_LUNGE_BACK_KNEE_ANGLE
            and front_knee_angle <= FULL_LUNGE_FRONT_KNEE_ANGLE
        ):
            self.depth_reached = True
            self.reversal_frames = 0
            self.state = "BOTTOM"
            if self.post_rep_timer == 0:
                self.current_feedback = "Good 90° depth! Drive through front heel and step forward."

        # Premature upward reversal (Half rep branch)
        elif (
            self.state == "DESCENDING"
            and not started_this_frame
            and not self.depth_reached
            and (back_knee_angle - self.min_back_knee_angle) > EARLY_REVERSAL_DELTA
        ):
            self.reversal_frames += 1
            if self.reversal_frames >= DEBOUNCE_HALF_REP:
                if self.min_back_knee_angle <= HALF_LUNGE_BACK_KNEE_ANGLE:
                    self.half_depth_reached = True
                self.state = "ASCENDING"
                self.ascent_base_knee = self.min_back_knee_angle
                self.max_ascent_knee = back_knee_angle
                self.stall_trough_knee = back_knee_angle
                self.stall_frames = 0
                self.rebound_frames = 0
                self.current_feedback = "Incomplete depth! Rising early..."
                print(
                    f"[REVERSE LUNGE FAULT] Early reversal before 90° depth: "
                    f"min_back_knee={self.min_back_knee_angle:.1f}°, min_front_knee={self.min_front_knee_angle:.1f}°",
                    flush=True,
                )

        # Step 4: Driving upward from bottom
        elif self.state == "BOTTOM" and back_knee_angle > ASCENT_START_KNEE_ANGLE:
            self.state = "ASCENDING"
            self.ascent_base_knee = self.min_back_knee_angle
            self.max_ascent_knee = back_knee_angle
            self.stall_trough_knee = back_knee_angle
            self.stall_frames = 0
            self.rebound_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Push through front heel, step back foot forward to start"

        if self.state == "DESCENDING" and not ((back_knee_angle - self.min_back_knee_angle) > EARLY_REVERSAL_DELTA):
            self.reversal_frames = max(0, self.reversal_frames - 1)

        if self.state == "ASCENDING":
            self.max_ascent_knee = max(self.max_ascent_knee, back_knee_angle)
            ascended_enough = (self.max_ascent_knee - self.ascent_base_knee) >= RECOVERY_MIN_ASCENT_DELTA
            if (
                not self.depth_reached
                and not ascended_enough
                and confirmed_low_back_knee <= FULL_LUNGE_BACK_KNEE_ANGLE
                and front_knee_angle <= FULL_LUNGE_FRONT_KNEE_ANGLE
            ):
                self.depth_reached = True
                self.state = "BOTTOM"
                self.rebound_frames = 0
                self.stall_frames = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Good 90° depth! Drive through front heel and step forward."
            else:
                rebounding_down = (
                    (self.max_ascent_knee - self.ascent_base_knee) >= MIN_ASCENT_FOR_PARTIAL_REP
                    and self.max_ascent_knee <= PARTIAL_BOTTOM_REBOUND_MAX_ANGLE
                    and (self.max_ascent_knee - back_knee_angle) > PARTIAL_BOTTOM_REBOUND_DELTA
                )
                if rebounding_down:
                    self.rebound_frames += 1
                    if self.rebound_frames >= REBOUND_DEBOUNCE:
                        self.full_return_standing = False
                else:
                    self.rebound_frames = max(0, self.rebound_frames - 1)

                if (self.max_ascent_knee - self.ascent_base_knee) >= MIN_ASCENT_FOR_PARTIAL_REP and back_knee_angle < REP_COMPLETE_KNEE_ANGLE:
                    if back_knee_angle >= (self.stall_trough_knee + ASCENT_STALL_PROGRESS_DEG):
                        self.stall_trough_knee = back_knee_angle
                        self.stall_frames = 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= ASCENT_STALL_FRAMES:
                            self.full_return_standing = False
                else:
                    self.stall_frames = 0
                    self.stall_trough_knee = back_knee_angle

        # Record NTU-25 skeleton frame during active rep for full-rep ST-GCN evaluation
        if self.rep_started and not started_this_frame and self.state in ["DESCENDING", "BOTTOM", "ASCENDING"]:
            if len(self.frame_buffer) < MAX_REP_FRAMES:
                self.frame_buffer.append(self._extract_body_keypoints(landmarks))

        # Eccentric drop monitor
        if self.rep_started and not started_this_frame and self.state in ["DESCENDING", "ASCENDING"]:
            if self.prev_knee_angle is not None:
                drop_speed = self.prev_knee_angle - back_knee_angle
                if drop_speed > ECCENTRIC_DROP_SPEED_MAX:
                    self.drop_frames += 1
                    if self.drop_frames >= DEBOUNCE_DROP:
                        if self.controlled_descent:
                            print(
                                f"[REVERSE LUNGE FAULT] Uncontrolled descent speed: {drop_speed:.1f} deg/frame "
                                f"(max={ECCENTRIC_DROP_SPEED_MAX})",
                                flush=True,
                            )
                        self.controlled_descent = False
                else:
                    self.drop_frames = max(0, self.drop_frames - 1)
            self.prev_knee_angle = back_knee_angle
        elif not started_this_frame:
            self.prev_knee_angle = None
        else:
            self.prev_knee_angle = back_knee_angle

        # ---------------------------------------------------------
        # 4. REP COMPLETION & THREE-TIER EVALUATION
        # ---------------------------------------------------------
        if (
            self.rep_started
            and not started_this_frame
            and front_knee_angle >= REP_COMPLETE_KNEE_ANGLE
            and back_knee_angle >= REP_COMPLETE_KNEE_ANGLE
            and feet_together
        ):
            self.complete_frames += 1
        else:
            self.complete_frames = 0

        rebounded_without_return = (not self.full_return_standing) and (self.rebound_frames >= REBOUND_DEBOUNCE)
        stalled_finish = (not self.full_return_standing) and (self.stall_frames >= ASCENT_STALL_FRAMES)
        can_complete_phase = self.state in ["ASCENDING", "BOTTOM", "DESCENDING"]

        if self.rep_started and not started_this_frame and can_complete_phase and (
            self.complete_frames >= DEBOUNCE_COMPLETE or rebounded_without_return or stalled_finish
        ):
            if (
                (self.start_back_knee_angle - self.min_back_knee_angle) < MIN_VALID_REP_KNEE_DELTA
                and not self.depth_reached
                and not self.half_depth_reached
                and self.is_side_view
                and self.torso_upright
                and self.front_shin_vertical
                and self.arms_at_sides
                and self.full_return_standing
            ):
                self._reset_rep_tracking()
                self.state = "STANDING"
                return {
                    "exercise": "Dumbbell Reverse Lunge",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 100,
                    "feedback": self.current_feedback,
                    "front_knee": round(front_knee_angle, 1),
                    "back_knee": round(back_knee_angle, 1),
                    "depth_reached": self.depth_reached,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

            is_bad_rep = False
            is_half_rep = False
            reason_msg = self.current_feedback

            if not self.is_side_view:
                reason_msg = "Bad rep: Stand sideways to camera! Stand tall to reset."
                is_bad_rep = True
            elif not self.stride_achieved:
                reason_msg = "Bad rep: Take a full step backward into a lunge! Stand tall to reset."
                is_bad_rep = True
            elif not self.torso_upright:
                reason_msg = "Bad rep: Torso leaned too far forward! Keep chest upright. Stand tall to reset."
                is_bad_rep = True
            elif not self.front_shin_vertical:
                reason_msg = "Bad rep: Front knee drifted forward past ankle! Keep front shin vertical."
                is_bad_rep = True
            elif not self.arms_at_sides:
                reason_msg = "Bad rep: Keep dumbbells hanging at your sides! Stand tall to reset."
                is_bad_rep = True
            elif not self.controlled_descent:
                reason_msg = "Bad rep: Control your descent! Do not crash your knee down."
                is_bad_rep = True
            elif not self.full_return_standing:
                reason_msg = "Bad rep: Incomplete return! Stand tall with feet together to finish."
                is_bad_rep = True
            elif not self.depth_reached:
                if self.min_back_knee_angle <= HALF_LUNGE_BACK_KNEE_ANGLE or self.half_depth_reached:
                    reason_msg = "Bad rep: Half rep! Bend both knees to ~90°. Stand tall to reset."
                    is_half_rep = True
                else:
                    reason_msg = "Bad rep: Lunge was too shallow! Bend both knees to ~90°. Stand tall to reset."
                    is_bad_rep = True

            if not is_bad_rep and not self.ml_posture_maintained:
                is_half_rep = False
                reason_msg = "Bad rep: AI flagged poor lunge posture. Stand tall to reset."
                is_bad_rep = True

            rebound_data = (
                (back_leg_key, back_knee_angle, has_lunge_stride, landmarks)
                if (rebounded_without_return and is_side and back_knee_angle < DESCENT_START_KNEE_ANGLE)
                else None
            )
            return self._finalize_rep(
                is_bad_rep,
                reason_msg,
                front_knee_angle,
                back_knee_angle,
                is_half_rep=is_half_rep,
                return_to_standing_direct=(self.complete_frames >= DEBOUNCE_COMPLETE and is_standing),
                rebound_restart_data=rebound_data,
            )

        # Dynamic Scoring
        form_score = max(0, min(100, int((160 - back_knee_angle) / 60 * 100))) if self.state != "STANDING" else 100
        if not self.is_side_view: form_score -= 35
        if not self.torso_upright: form_score -= 30
        if not self.front_shin_vertical: form_score -= 30
        if not self.arms_at_sides: form_score -= 20
        if not self.controlled_descent: form_score -= 20
        if not self.ml_posture_maintained: form_score -= 25
        if not self.depth_reached and self.state == "ASCENDING": form_score -= 25
        form_score = max(0, form_score)

        return {
            "exercise": "Dumbbell Reverse Lunge",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "front_knee": round(front_knee_angle, 1),
            "back_knee": round(back_knee_angle, 1),
            "depth_reached": self.depth_reached,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }