import os
import sys
import traceback
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# =====================================================================
# TRACKER TUNING CONFIGURATION (ADJUST PARAMETERS HERE)
# =====================================================================

# 1. Setup & Starting Guard Parameters
SETUP_RACKED_MAX_ELBOW_ANGLE = 120.0 # Elbows bent below this to count as racked stance
SETUP_WRIST_HIP_MARGIN = 0.06        # Wrists must be held above hips by at least this normalized margin
SETUP_MIN_READY_FRAMES = 5           # Frames required holding racked stance to transition to READY
UNLOCK_RESET_FRAMES = 15             # Frames held in racked stance to clear LOCKED_FAULT (~0.5s)
MIN_KEYPOINT_VISIBILITY = 0.35       # Minimum landmark confidence for front view
MIN_LANDMARK_VISIBILITY = 0.35       # Minimum active landmark visibility before counting out-of-view
OUT_OF_VIEW_RESET_FRAMES = 15        # Frames out of view before full state reset (survives brief blinks)
REST_EXIT_FRAMES = 14                # Frames leaving racked stance while resting before returning to WAITING
BASELINE_EXPONENTIAL_ALPHA = 0.90    # Moving average weight for stance baseline
BASELINE_NEW_SAMPLE_WEIGHT = 0.10    # Sample update weight for stance baseline

# 2. Strict Kinematic & Form Thresholds
STRAIGHT_ARM_SWING_ANGLE = 135.0     # Angle cutoff flagging arms extended too low below chest
SWING_WRIST_SHOULDER_MARGIN = 0.05   # Hands below shoulder level margin flagging straight-arm swing
MAX_ELBOW_FLARE_RATIO = 0.45         # Max horizontal elbow flare displacement / shoulder width
MAX_TORSO_LATERAL_OFFSET = 0.09      # Mid-shoulder to mid-hip lateral difference limit (spine lean)
MAX_WRIST_ASYMMETRY = 0.14           # Max vertical difference between left and right wrists
MIN_FRONT_SHOULDER_SPAN_RATIO = 0.30 # Shoulder span / torso height below this means turned sideways (side view)

# 3. Pull Depth, Half-Rep & Return / Completion Thresholds
FULL_LOCKOUT_MIN_ANGLE = 155.0       # Minimum elbow angle required for full overhead lockout credit
HALF_PRESS_THRESHOLD_ANGLE = 155.0   # Reversing before this angle flags incomplete/half press
PRESS_START_ELBOW_ANGLE = 110.0      # Transition threshold from RACKED to PRESSING
LOWERING_START_ELBOW_ANGLE = 140.0   # Moving below this angle from TOP transitions to LOWERING
EARLY_REVERSAL_DELTA = 8.0           # Drop in elbow angle from peak during ascent to catch early descent
REP_COMPLETE_ELBOW_ANGLE = 120.0     # Return angle to racked stance evaluating rep completion
MIN_VALID_REP_ELBOW_DELTA = 14.0
MIN_LOWERING_FOR_PARTIAL_REP = 16.0
PARTIAL_TOP_REBOUND_MAX_ANGLE = 135.0
PARTIAL_TOP_REBOUND_DELTA = 10.0
LOWERING_STALL_FRAMES = 24
LOWERING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_REKICK_DELTA = 14.0
RECOVERY_MIN_LOWERING_DELTA = 8.0

# 4. Debounce Frame Thresholds
DEBOUNCE_FLARE = 3                   # Frames before flagging elbow flare
DEBOUNCE_TORSO = 3                   # Frames before flagging lateral lean
DEBOUNCE_EVEN = 3                    # Frames before flagging asymmetric press
DEBOUNCE_HALF_PRESS = 2              # Frames before confirming premature reversal
DEBOUNCE_VIEW = 3                    # Frames before flagging a side view (not facing camera)
DEBOUNCE_ML_FAULT = 5
DEBOUNCE_COMPLETE = 2
REBOUND_DEBOUNCE = 3
DEBOUNCE_LOCKED_REPULL = 3

# 5. Full-Rep ST-GCN Settings (Matches plank_core_exercises mask & normalization)
# ST-GCN already ends in Dense(2, activation="softmax") - read probabilities directly (no double softmax)
ML_FAULT_CONFIDENCE_THRESHOLD = 0.82
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30                 # ST-GCN temporal frame buffer size
MAX_REP_FRAMES = 600
DUMBBELL_OVERHEAD_SHOULDER_PRESS_MASKED_JOINTS = (13, 14, 15, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40        # Feedback display duration post-rep

# =====================================================================


class DumbbellOverheadShoulderPressTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = 0
        self.bad_reps = 0
        self.half_reps = 0

        self.rep_started = False
        self.lockout_reached = False
        self.half_press_reached = False
        self.started_from_racked = False
        self.straight_arm_swing = False
        self.start_elbow_angle = 100.0
        self.max_reach_angle = 0.0
        self.min_lowering_angle = 180.0
        self.lowering_base_angle = 180.0
        self.stall_trough_angle = 180.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_return_racked = True
        self.active_side = None
        self.prev_elbow_angle = None
        self.reversal_frames = 0

        # Front View Form Tripwires
        self.arm_path_aligned = True
        self.torso_upright = True
        self.arms_even = True
        self.ml_posture_maintained = True
        self.is_front_view = True

        self.baseline_wrist_y = None

        # Last ST-GCN rep evaluation telemetry
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None

        # Debounce counters
        self.flare_frames = 0
        self.torso_frames = 0
        self.even_frames = 0
        self.view_frames = 0
        self.ml_fault_frames = 0
        self.out_of_view_frames = 0
        self.rest_exit_frames = 0
        self.is_ready = False
        self.racked_frames = 0
        self.unlock_frames = 0
        self.locked_bent_anchor_angle = None
        self.locked_repull_frames = 0
        self.post_rep_timer = 0

        self.current_feedback = "Bring dumbbells to shoulder level"
        self.mp_pose = mp.solutions.pose

        # Full-rep NTU-25 skeleton collector (resampled to 30 frames at rep completion)
        self.sequence_length = SEQUENCE_LENGTH
        self.frame_buffer = []

        # Load TFLite model
        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_dumbbell_overhead_shoulder_press.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(
                    f"[OVERHEAD PRESS ST-GCN] Loaded {model_path} | "
                    f"input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}",
                    flush=True,
                )
            except Exception as exc:
                self._log_error("__init__", exc)
                self.interpreter = None
        else:
            print(f"[OVERHEAD PRESS ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _log_error(self, func_name, exc):
        _, _, tb = sys.exc_info()
        frames = traceback.extract_tb(tb) if tb else []
        deepest = frames[-1] if frames else None
        line_no = deepest.lineno if deepest else -1
        src_line = deepest.line if deepest else ""
        print(
            f"[OVERHEAD PRESS ERROR] {func_name} line={line_no} ({type(exc).__name__}): {exc} | code: {src_line}",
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

        for j in DUMBBELL_OVERHEAD_SHOULDER_PRESS_MASKED_JOINTS:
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
                f"[OVERHEAD PRESS ST-GCN] Shape mismatch: expected={tuple(expected_shape)} actual={tuple(tensor.shape)}",
                flush=True,
            )
        return tensor

    def _evaluate_rep_with_stgcn(self, rep_num):
        """Runs ST-GCN once at rep completion using direct softmax output probabilities."""
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None
        frame_count = len(self.frame_buffer)

        if self.interpreter is None or frame_count < MIN_STGCN_REP_FRAMES:
            print(f"[OVERHEAD PRESS ST-GCN] stgcn=skipped(<{MIN_STGCN_REP_FRAMES} frames)", flush=True)
            return None, None

        try:
            tensor_input = self._prepare_stgcn_sequence(self.frame_buffer)
            self.interpreter.set_tensor(self.input_details[0]["index"], tensor_input)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
            print(f"[DEBUG ST-GCN] out_shape={self.output_details[0]['shape']} out_dtype={self.output_details[0]['dtype']} output_data={output_data}", flush=True)

            if len(output_data) < 2 or not (np.isfinite(output_data[0]) and np.isfinite(output_data[1])):
                print("[OVERHEAD PRESS ST-GCN] stgcn=ERROR", flush=True)
                return None, None

            p_bad = float(output_data[0])
            p_good = float(output_data[1])
            self.last_ml_bad_prob = p_bad
            self.last_ml_good_prob = p_good

            if p_bad >= ML_FAULT_CONFIDENCE_THRESHOLD:
                self.ml_posture_maintained = False
                print(
                    f"[OVERHEAD PRESS ST-GCN] Flagged BAD FORM on full rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[OVERHEAD PRESS ST-GCN] Approved rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            return p_bad, p_good
        except Exception as exc:
            self._log_error("_evaluate_rep_with_stgcn", exc)
            print("[OVERHEAD PRESS ST-GCN] stgcn=ERROR", flush=True)
            return None, None

    def _reset_rep_tracking(self, is_proper_racked_stance=False):
        self.rep_started = False
        self.lockout_reached = False
        self.half_press_reached = False
        self.started_from_racked = is_proper_racked_stance
        self.straight_arm_swing = False
        self.start_elbow_angle = 100.0
        self.max_reach_angle = 0.0
        self.min_lowering_angle = 180.0
        self.lowering_base_angle = 180.0
        self.stall_trough_angle = 180.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_return_racked = True
        self.active_side = None
        self.prev_elbow_angle = None
        self.reversal_frames = 0

        self.flare_frames = 0
        self.torso_frames = 0
        self.even_frames = 0
        self.view_frames = 0
        self.ml_fault_frames = 0

        self.arm_path_aligned = True
        self.torso_upright = True
        self.arms_even = True
        self.ml_posture_maintained = True
        self.is_front_view = True

        self.frame_buffer = []

    def _start_new_press(self, elbow_angle, is_proper_racked_stance, landmarks):
        """Cleanly initializes a new PRESSING rep strictly from RACKED or LOCKED_FAULT."""
        self._reset_rep_tracking(is_proper_racked_stance=is_proper_racked_stance)
        self.state = "PRESSING"
        self.rep_started = True
        self.started_from_racked = True
        self.start_elbow_angle = elbow_angle
        self.max_reach_angle = elbow_angle
        self.prev_elbow_angle = elbow_angle
        if len(self.frame_buffer) < MAX_REP_FRAMES:
            self.frame_buffer.append(self._extract_body_keypoints(landmarks))

    def _finalize_rep(
        self,
        is_bad_rep,
        reason_msg,
        elbow_angle,
        hip_angle,
        is_half_rep=False,
        return_to_racked_direct=False,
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
            reason_msg = "Bad rep: AI detected posture breakdown."

        if is_bad_rep or is_half_rep:
            self.bad_reps += 1
            self.current_feedback = reason_msg
            print(
                f"[OVERHEAD PRESS REP #{rep_num} -> BAD REP] "
                f"Reason: {self.current_feedback} | {ml_str} | max_reach={self.max_reach_angle:.1f}°",
                flush=True,
            )
            if rebound_restart_data is not None:
                r_angle, r_racked, r_landmarks = rebound_restart_data
                self._start_new_press(r_angle, r_racked, r_landmarks)
                self.unlock_frames = 0
                self.locked_bent_anchor_angle = None
            else:
                self._reset_rep_tracking(is_proper_racked_stance=False)
                if force_waiting:
                    self.state = "WAITING"
                    self.is_ready = False
                    self.racked_frames = 0
                    self.locked_bent_anchor_angle = None
                elif return_to_racked_direct:
                    self.state = "RACKED"
                    self.started_from_racked = True
                    self.unlock_frames = 0
                    self.locked_bent_anchor_angle = None
                else:
                    self.state = "LOCKED_FAULT"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_angle = elbow_angle
                    self.locked_repull_frames = 0
        else:
            self.good_reps += 1
            self.current_feedback = "Clean press! Full lockout."
            print(
                f"[OVERHEAD PRESS REP #{rep_num} -> GOOD REP] "
                f"Reason: {self.current_feedback} | {ml_str} | max_reach={self.max_reach_angle:.1f}°",
                flush=True,
            )
            self.state = "RACKED"
            self.started_from_racked = True
            self.locked_bent_anchor_angle = None
            self._reset_rep_tracking(is_proper_racked_stance=True)

        self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
        total_reps = self.good_reps + self.bad_reps + self.half_reps
        form_score = 100 if self.state == "RACKED" else 0
        return {
            "exercise": "Dumbbell Overhead Press",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "elbow_angle": round(elbow_angle, 1),
            "hip_angle": round(hip_angle, 1),
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        try:
            return self._process_frame_inner(landmarks)
        except Exception as exc:
            self._log_error("process_frame", exc)
            total_reps = self.good_reps + self.bad_reps + self.half_reps
            form_score = 100 if self.state == "RACKED" else 0
            return {
                "exercise": "Dumbbell Overhead Press",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback,
                "elbow_angle": 0.0,
                "hip_angle": 0.0,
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
                if self.rep_started and (self.max_reach_angle - self.start_elbow_angle) >= MIN_VALID_REP_ELBOW_DELTA:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Moved out of camera frame mid-rep! Return to racked stance to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking(is_proper_racked_stance=False)
                self.state = "WAITING"
                self.is_ready = False
                self.racked_frames = 0
            form_score = 100 if self.state == "RACKED" else 0
            return {
                "exercise": "Dumbbell Overhead Press",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Face camera directly: show full torso and arms",
                "elbow_angle": 0.0,
                "hip_angle": 0.0,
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

        vis_all = [
            l_shoulder.visibility, r_shoulder.visibility,
            l_elbow.visibility, r_elbow.visibility,
            l_wrist.visibility, r_wrist.visibility,
            l_hip.visibility, r_hip.visibility
        ]

        if min(vis_all) < MIN_KEYPOINT_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow_angle = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and (self.max_reach_angle - self.start_elbow_angle) >= MIN_VALID_REP_ELBOW_DELTA:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Left camera view mid-rep! Return to racked stance to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking(is_proper_racked_stance=False)
                self.state = "WAITING"
                self.is_ready = False
                self.racked_frames = 0
            form_score = 100 if self.state == "RACKED" else 0
            return {
                "exercise": "Dumbbell Overhead Press",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Face camera directly: show full torso and arms",
                "elbow_angle": 0.0,
                "hip_angle": 0.0,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        self.out_of_view_frames = 0

        # Elbow extension angles
        l_elbow_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
        r_elbow_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)
        min_elbow_angle = min(l_elbow_angle, r_elbow_angle)
        max_elbow_angle = max(l_elbow_angle, r_elbow_angle)

        shoulder_width = abs(l_shoulder.x - r_shoulder.x) or 0.30
        current_hip_y = (l_hip.y + r_hip.y) / 2.0
        avg_shoulder_y = (l_shoulder.y + r_shoulder.y) / 2.0
        avg_wrist_y = (l_wrist.y + r_wrist.y) / 2.0

        # ---------------------------------------------------------------------
        # 1. SETUP GUARD
        # ---------------------------------------------------------------------
        elbows_bent = max_elbow_angle <= SETUP_RACKED_MAX_ELBOW_ANGLE
        wrists_above_waist = (l_wrist.y < (current_hip_y - SETUP_WRIST_HIP_MARGIN)) and (r_wrist.y < (current_hip_y - SETUP_WRIST_HIP_MARGIN))
        is_proper_racked_stance = elbows_bent and wrists_above_waist

        if is_proper_racked_stance:
            self.racked_frames += 1
            self.rest_exit_frames = 0
            if self.baseline_wrist_y is None:
                self.baseline_wrist_y = avg_wrist_y
            elif not self.rep_started:
                self.baseline_wrist_y = (
                    BASELINE_EXPONENTIAL_ALPHA * self.baseline_wrist_y
                    + BASELINE_NEW_SAMPLE_WEIGHT * avg_wrist_y
                )
            if self.racked_frames > SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.racked_frames = max(0, self.racked_frames - 1)

        if not self.is_ready and self.state not in ["RACKED", "PRESSING", "TOP", "LOWERING", "LOCKED_FAULT"]:
            self.state = "WAITING"
            self.frame_buffer = []
            self.started_from_racked = False
            return {
                "exercise": "Dumbbell Overhead Press",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": 0,
                "feedback": "Bring dumbbells to shoulder level to begin",
                "elbow_angle": round(min_elbow_angle, 1),
                "hip_angle": 0.0,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        if self.state == "RACKED" and not is_proper_racked_stance:
            self.rest_exit_frames += 1
            if self.rest_exit_frames >= REST_EXIT_FRAMES:
                self.state = "WAITING"
                self.is_ready = False
                self.racked_frames = 0
                self.rest_exit_frames = 0
                self._reset_rep_tracking(is_proper_racked_stance=False)
                return {
                    "exercise": "Dumbbell Overhead Press",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": "Bring dumbbells to shoulder level",
                    "elbow_angle": round(min_elbow_angle, 1),
                    "hip_angle": 0.0,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        # ---------------------------------------------------------------------
        # 2. KINEMATIC TRIPWIRES (2-FRAME CONFIRMED MAX REACH)
        # ---------------------------------------------------------------------
        confirmed_high_reach = (
            max(min_elbow_angle, self.prev_elbow_angle)
            if (self.rep_started and self.prev_elbow_angle is not None)
            else min_elbow_angle
        )

        if self.rep_started and self.state in ["RACKED", "PRESSING", "TOP", "LOWERING"]:
            # 0. Side View Check (turned sideways to the camera) - untouched original logic
            torso_height = abs(avg_shoulder_y - current_hip_y) or 0.40
            shoulder_span_ratio = abs(l_shoulder.x - r_shoulder.x) / torso_height
            if shoulder_span_ratio < MIN_FRONT_SHOULDER_SPAN_RATIO:
                self.view_frames += 1
                if self.view_frames >= DEBOUNCE_VIEW:
                    self.is_front_view = False
            else:
                self.view_frames = max(0, self.view_frames - 1)

            # A. Catch Straight-Arm Swing
            hands_low = (l_wrist.y > (avg_shoulder_y + SWING_WRIST_SHOULDER_MARGIN)) or (r_wrist.y > (avg_shoulder_y + SWING_WRIST_SHOULDER_MARGIN))
            if hands_low and (min_elbow_angle > STRAIGHT_ARM_SWING_ANGLE):
                self.straight_arm_swing = True

            # B. Excessive Elbow Flare
            l_elbow_flare = abs(l_elbow.x - l_shoulder.x) / shoulder_width
            r_elbow_flare = abs(r_elbow.x - r_shoulder.x) / shoulder_width
            if (l_elbow_flare > MAX_ELBOW_FLARE_RATIO) or (r_elbow_flare > MAX_ELBOW_FLARE_RATIO):
                self.flare_frames += 1
                if self.flare_frames >= DEBOUNCE_FLARE:
                    self.arm_path_aligned = False
            else:
                self.flare_frames = max(0, self.flare_frames - 1)

            # C. Lateral Spine Sway
            mid_shoulder_x = (l_shoulder.x + r_shoulder.x) / 2.0
            mid_hip_x = (l_hip.x + r_hip.x) / 2.0
            if abs(mid_shoulder_x - mid_hip_x) > MAX_TORSO_LATERAL_OFFSET:
                self.torso_frames += 1
                if self.torso_frames >= DEBOUNCE_TORSO:
                    self.torso_upright = False
            else:
                self.torso_frames = max(0, self.torso_frames - 1)

            # D. Asymmetric Pressing
            if abs(l_wrist.y - r_wrist.y) > MAX_WRIST_ASYMMETRY:
                self.even_frames += 1
                if self.even_frames >= DEBOUNCE_EVEN:
                    self.arms_even = False
            else:
                self.even_frames = max(0, self.even_frames - 1)

            self.max_reach_angle = max(self.max_reach_angle, confirmed_high_reach)

        # ---------------------------------------------------------------------
        # 3. STATE MACHINE (STRICT RACKED START + REBOUND/STALL/RECOVERY)
        # ---------------------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_proper_racked_stance:
                self.unlock_frames += 1
                self.locked_repull_frames = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state = "RACKED"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_angle = None
                    self._reset_rep_tracking(is_proper_racked_stance=True)
                    self.current_feedback = "Reset complete! Press dumbbells overhead."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor_angle is not None and self.is_front_view:
                    self.locked_bent_anchor_angle = max(self.locked_bent_anchor_angle, min_elbow_angle)
                    if (
                        (min_elbow_angle - self.locked_bent_anchor_angle) >= LOCKED_BENT_REKICK_DELTA
                        and min_elbow_angle > PRESS_START_ELBOW_ANGLE
                    ):
                        self.locked_repull_frames += 1
                        if self.locked_repull_frames >= DEBOUNCE_LOCKED_REPULL:
                            self.locked_bent_anchor_angle = None
                            self.locked_repull_frames = 0
                            self._start_new_press(min_elbow_angle, is_proper_racked_stance, landmarks)
                            started_this_frame = True
                    else:
                        self.locked_repull_frames = max(0, self.locked_repull_frames - 1)

            if not started_this_frame:
                return {
                    "exercise": "Dumbbell Overhead Press",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": self.current_feedback,
                    "elbow_angle": round(min_elbow_angle, 1),
                    "hip_angle": 0.0,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        if self.state == "WAITING" and self.is_ready:
            self.state = "RACKED"
            self.started_from_racked = True
            if self.post_rep_timer == 0:
                self.current_feedback = "Press dumbbells overhead!"

        elif self.state == "RACKED":
            if is_proper_racked_stance:
                self.started_from_racked = True
            if min_elbow_angle > PRESS_START_ELBOW_ANGLE:
                self._start_new_press(min_elbow_angle, is_proper_racked_stance, landmarks)
                started_this_frame = True
                if self.post_rep_timer == 0:
                    self.current_feedback = "Drive weights straight up..."

        # Full Lockout (>= 155 deg overhead)
        elif (
            self.state == "PRESSING"
            and not started_this_frame
            and confirmed_high_reach >= FULL_LOCKOUT_MIN_ANGLE
            and (l_wrist.y < avg_shoulder_y)
            and (r_wrist.y < avg_shoulder_y)
        ):
            self.state = "TOP"
            self.lockout_reached = True
            self.reversal_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Full lockout! Lower under control."

        # Premature descent check
        elif (
            self.state == "PRESSING"
            and not started_this_frame
            and (self.max_reach_angle < HALF_PRESS_THRESHOLD_ANGLE)
            and (self.max_reach_angle - min_elbow_angle) > EARLY_REVERSAL_DELTA
        ):
            self.reversal_frames += 1
            if self.reversal_frames >= DEBOUNCE_HALF_PRESS:
                self.half_press_reached = True
                self.state = "LOWERING"
                self.lowering_base_angle = self.max_reach_angle
                self.min_lowering_angle = max_elbow_angle
                self.stall_trough_angle = max_elbow_angle
                self.stall_frames = 0
                self.rebound_frames = 0
                self.current_feedback = "Incomplete rep: Lowering arms early..."

        elif self.state == "TOP" and max_elbow_angle < LOWERING_START_ELBOW_ANGLE:
            self.state = "LOWERING"
            self.lowering_base_angle = self.max_reach_angle
            self.min_lowering_angle = max_elbow_angle
            self.stall_trough_angle = max_elbow_angle
            self.stall_frames = 0
            self.rebound_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower weights down..."

        # Reversal frame decay
        if self.state == "PRESSING" and not ((self.max_reach_angle < HALF_PRESS_THRESHOLD_ANGLE) and (self.max_reach_angle - min_elbow_angle) > EARLY_REVERSAL_DELTA):
            self.reversal_frames = max(0, self.reversal_frames - 1)

        if self.state == "LOWERING":
            self.min_lowering_angle = min(self.min_lowering_angle, max_elbow_angle)
            lowered_enough = (self.lowering_base_angle - self.min_lowering_angle) >= RECOVERY_MIN_LOWERING_DELTA
            if (
                not self.lockout_reached
                and not lowered_enough
                and confirmed_high_reach >= FULL_LOCKOUT_MIN_ANGLE
                and (l_wrist.y < avg_shoulder_y)
                and (r_wrist.y < avg_shoulder_y)
            ):
                self.lockout_reached = True
                self.state = "TOP"
                self.rebound_frames = 0
                self.stall_frames = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full lockout! Lower under control."
            else:
                rebounding_up = (
                    (self.lowering_base_angle - self.min_lowering_angle) >= MIN_LOWERING_FOR_PARTIAL_REP
                    and self.min_lowering_angle >= PARTIAL_TOP_REBOUND_MAX_ANGLE
                    and (max_elbow_angle - self.min_lowering_angle) > PARTIAL_TOP_REBOUND_DELTA
                )
                if rebounding_up:
                    self.rebound_frames += 1
                    if self.rebound_frames >= REBOUND_DEBOUNCE:
                        self.full_return_racked = False
                else:
                    self.rebound_frames = max(0, self.rebound_frames - 1)

                if (self.lowering_base_angle - self.min_lowering_angle) >= MIN_LOWERING_FOR_PARTIAL_REP and max_elbow_angle > REP_COMPLETE_ELBOW_ANGLE:
                    if max_elbow_angle <= (self.stall_trough_angle - LOWERING_STALL_PROGRESS_DEG):
                        self.stall_trough_angle = max_elbow_angle
                        self.stall_frames = 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= LOWERING_STALL_FRAMES:
                            self.full_return_racked = False
                else:
                    self.stall_frames = 0
                    self.stall_trough_angle = max_elbow_angle

        # Record NTU-25 skeleton frame during active rep for full-rep ST-GCN evaluation
        if self.rep_started and not started_this_frame and self.state in ["PRESSING", "TOP", "LOWERING"]:
            if len(self.frame_buffer) < MAX_REP_FRAMES:
                self.frame_buffer.append(self._extract_body_keypoints(landmarks))

        self.prev_elbow_angle = min_elbow_angle if self.rep_started else None

        # ---------------------------------------------------------------------
        # 4. REP COMPLETION & THREE-TIER EVALUATION
        # ---------------------------------------------------------------------
        if (
            self.rep_started
            and not started_this_frame
            and self.state in ["LOWERING", "TOP", "PRESSING"]
            and (self.lockout_reached or self.half_press_reached)
            and max_elbow_angle <= REP_COMPLETE_ELBOW_ANGLE
        ):
            self.complete_frames += 1
        else:
            self.complete_frames = 0

        rebounded_without_return = (not self.full_return_racked) and (self.rebound_frames >= REBOUND_DEBOUNCE)
        stalled_finish = (not self.full_return_racked) and (self.stall_frames >= LOWERING_STALL_FRAMES)
        can_complete_phase = self.state in ["LOWERING", "TOP", "PRESSING"]

        if self.rep_started and not started_this_frame and can_complete_phase and (
            self.complete_frames >= DEBOUNCE_COMPLETE or rebounded_without_return or stalled_finish
        ):
            if (
                (self.max_reach_angle - self.start_elbow_angle) < MIN_VALID_REP_ELBOW_DELTA
                and not self.lockout_reached
                and not self.half_press_reached
                and self.is_front_view
                and self.arm_path_aligned
                and self.torso_upright
                and self.arms_even
                and not self.straight_arm_swing
                and self.full_return_racked
            ):
                self._reset_rep_tracking(is_proper_racked_stance=True)
                self.state = "RACKED"
                return {
                    "exercise": "Dumbbell Overhead Press",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 100,
                    "feedback": self.current_feedback,
                    "elbow_angle": round(min_elbow_angle, 1),
                    "hip_angle": 0.0,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

            is_bad_rep = False
            is_half_rep = False
            reason_msg = self.current_feedback

            if not self.is_front_view:
                reason_msg = "Bad rep: Face the camera! Do not turn sideways."
                is_bad_rep = True
            elif self.straight_arm_swing or not self.started_from_racked:
                reason_msg = "Bad rep: Do not swing arms from waist! Press from shoulder level."
                is_bad_rep = True
            elif not self.arm_path_aligned:
                reason_msg = "Bad rep: Keep elbows in! Do not flare arms wide outward."
                is_bad_rep = True
            elif not self.torso_upright:
                reason_msg = "Bad rep: Do not lean sideways! Keep spine upright."
                is_bad_rep = True
            elif not self.arms_even:
                reason_msg = "Bad rep: Press evenly! One arm lagged behind."
                is_bad_rep = True
            elif not self.full_return_racked:
                reason_msg = "Bad rep: Incomplete return! Lower dumbbells back to shoulder rack."
                is_bad_rep = True
            elif not self.lockout_reached:
                if self.half_press_reached:
                    reason_msg = "Bad rep: Half rep! Press all the way to full lockout."
                    is_half_rep = True
                else:
                    reason_msg = "Bad rep: Incomplete range! Press all the way to full lockout."
                    is_bad_rep = True

            if not is_bad_rep and not self.ml_posture_maintained:
                is_half_rep = False
                reason_msg = "Bad rep: AI detected posture breakdown."
                is_bad_rep = True

            rebound_data = (
                (min_elbow_angle, is_proper_racked_stance, landmarks)
                if (rebounded_without_return and self.is_front_view and min_elbow_angle > PRESS_START_ELBOW_ANGLE)
                else None
            )
            return self._finalize_rep(
                is_bad_rep,
                reason_msg,
                min_elbow_angle,
                0.0,
                is_half_rep=is_half_rep,
                return_to_racked_direct=(self.complete_frames >= DEBOUNCE_COMPLETE and is_proper_racked_stance),
                rebound_restart_data=rebound_data,
            )

        # Dynamic Scoring
        form_score = max(0, min(100, int((min_elbow_angle / 160) * 100)))
        if not self.is_front_view: form_score -= 35
        if not self.arm_path_aligned: form_score -= 30
        if not self.torso_upright: form_score -= 20
        if not self.arms_even: form_score -= 20
        if self.straight_arm_swing: form_score -= 35
        if not self.ml_posture_maintained: form_score -= 25
        if not self.lockout_reached and (self.state in ["PRESSING", "LOWERING", "TOP"]): form_score -= 30
        form_score = max(0, form_score)

        return {
            "exercise": "Dumbbell Overhead Press",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "elbow_angle": round(min_elbow_angle, 1),
            "hip_angle": 0.0,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }