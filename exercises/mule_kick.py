import os
import sys
import traceback
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# =====================================================================
# TRACKER TUNING CONFIGURATION (MULE KICK - TWO-FOOT BILATERAL LIFT)
# =====================================================================

# 1. Setup & Starting Guard Parameters
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.40 # Strict side profile view (16:9 webcam calibrated)
SETUP_MAX_TORSO_DROP = 0.32          # Quadruped / bear-crouch torso angle
SETUP_MAX_HIP_ANGLE = 122.0          # Knees bent in loaded quadruped/crouch base
SETUP_MIN_SUPPORT_ARM_ANGLE = 135.0  # Arms extended supporting body on hands (not elbows)
SETUP_MAX_WRIST_SHOULDER_DRIFT = 0.35# Wrists stacked roughly under shoulders
SETUP_MIN_READY_FRAMES = 6           # Frames holding steady base to confirm READY
UNLOCK_RESET_FRAMES = 10             # Frames held in base to clear LOCKED_FAULT
MIN_VISIBILITY_THRESHOLD = 2.0       # Minimum keypoint visibility
OUT_OF_VIEW_RESET_FRAMES = 15        # Frames out of view before full state reset (survives brief blinks)
REST_EXIT_FRAMES = 14                # Frames leaving tabletop while resting before returning to WAITING
BASELINE_EXPONENTIAL_ALPHA = 0.90    # Moving average weight for floor/stance baseline
BASELINE_NEW_SAMPLE_WEIGHT = 0.10    # Sample update weight for floor/stance baseline

# 2. Strict Kinematic & Form Thresholds
MIN_FOOT_LIFT_RATIO = 0.14           # Minimum vertical lift of ankles off floor (normalized by torso_len)
HALF_KICK_LIFT_RATIO = 0.22          # Partial kick lift ratio threshold
MAX_BILATERAL_ANKLE_SPLIT = 0.16     # Max Y-difference between left & right ankles (catches 1-foot donkey kick!)
MAX_BILATERAL_KNEE_SPLIT = 0.16      # Both knees must lift together off the floor
MIN_KICK_KNEE_BEND_ANGLE = 30.0      # Knees stay bent as heels kick toward glutes/ceiling
MAX_KICK_KNEE_BEND_ANGLE = 150.0     # Rejects piking with locked straight legs
MIN_KICK_HIP_ANGLE = 65.0            # Minimum hip angle reached during a valid kick
MAX_SPINE_COLLAPSE_DROP = 0.10       # Prevents collapsing chest/hips onto the floor
EARLY_REVERSAL_RATIO_DELTA = 0.22    # Prevents slight lift jitter from falsely triggering early reversal
MAX_ANKLE_HIP_X_PROXIMITY_RATIO = 1.15 # Feet/ankles stay reasonably near hips during execution

# 3. Pull Depth, Half-Rep & Return / Completion Thresholds
FULL_KICK_LIFT_RATIO = 0.35          # Full two-foot kick height threshold
MIN_TOP_HIP_LIFT_RATIO = 0.24        # Lower-foot lift ratio when ankles are near hip height
RETURNING_START_RATIO_DROP = 0.10    # Dropping 10% below peak height transitions TOP -> RETURNING
REP_COMPLETE_LIFT_RATIO = 0.10       # Both feet returned to the floor evaluates rep completion
MIN_VALID_REP_LIFT_RATIO = 0.18      # Minimum lift ratio to count as a real rep attempt
MIN_RETURN_FOR_PARTIAL_REP = 0.06
PARTIAL_TOP_REBOUND_MAX_RATIO = 0.28
PARTIAL_TOP_REBOUND_DELTA = 0.05
RETURNING_STALL_FRAMES = 24
RETURNING_STALL_PROGRESS_RATIO = 0.02
LOCKED_BENT_REKICK_DELTA = 0.08
RECOVERY_MIN_RETURN_DELTA = 0.04

# 4. Debounce Frame Thresholds
DEBOUNCE_PROFILE = 3
DEBOUNCE_SINGLE_FOOT = 3             # Frames before flagging kicking with only 1 foot instead of 2
DEBOUNCE_KNEE_ANGLE = 4
DEBOUNCE_ARMS = 3                    # Frames before flagging collapsed support arms
DEBOUNCE_SPINE = 4
DEBOUNCE_FEET_PROXIMITY = 4
DEBOUNCE_HALF_REP = 4                # Frames before confirming premature downward return
DEBOUNCE_ML_FAULT = 5
DEBOUNCE_COMPLETE = 2
REBOUND_DEBOUNCE = 3
DEBOUNCE_LOCKED_REKICK = 3

# 5. Full-Rep ST-GCN Settings (Matches plank_core_exercises mask & normalization)
# ST-GCN already ends in Dense(2, activation="softmax") - read probabilities directly (no double softmax)
ML_FAULT_CONFIDENCE_THRESHOLD = 0.82
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
MAX_REP_FRAMES = 600
MULE_KICK_MASKED_JOINTS = (13, 14, 15, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40

# =====================================================================


class MuleKickTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = 0
        self.bad_reps = 0
        self.half_reps = 0

        self.rep_started = False
        self.target_height_reached = False
        self.half_height_reached = False
        self.max_lift_ratio = 0.0
        self.max_kick_angle = 0.0
        self.min_return_ratio = 1.0
        self.return_base_ratio = 0.0
        self.stall_trough_ratio = 1.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_return_floor = True
        self.active_side = None
        self.prev_lift_ratio = None
        self.reversal_frames = 0

        # Instructor Tripwires (SIDE VIEW - TWO-FOOT MULE KICK)
        self.is_side_view = True
        self.both_feet_lifted = True         # Enforces BOTH feet lifting together (rejects 1-leg kick)
        self.knee_bent_90 = True             # Knees bent driving heels up
        self.spine_neutral = True            # Core braced, no collapsing
        self.arms_supported = True           # Wrists planted under shoulders, arms straight
        self.feet_near_hips = True           # Feet kept close under/near hips during execution
        self.ml_posture_maintained = True

        self.baseline_ankle_y = None
        self.baseline_knee_y = None
        self.baseline_hip_y = None
        self.baseline_wrist_y = None

        # Last ST-GCN rep evaluation telemetry
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None

        # Debounce & Lifecycle counters
        self.profile_frames = 0
        self.single_foot_frames = 0
        self.knee_bend_frames = 0
        self.arch_frames = 0
        self.arm_frames = 0
        self.feet_proximity_frames = 0
        self.ml_fault_frames = 0
        self.out_of_view_frames = 0
        self.rest_exit_frames = 0
        self.tabletop_frames = 0
        self.unlock_frames = 0
        self.locked_bent_anchor_lift = None
        self.locked_rekick_frames = 0
        self.post_rep_timer = 0
        self.is_ready = False

        self.current_feedback = "Get on all fours sideways to camera: hands under shoulders, ready to kick BOTH feet up"
        self.mp_pose = mp.solutions.pose

        # Full-rep NTU-25 skeleton collector (resampled to 30 frames at rep completion)
        self.sequence_length = SEQUENCE_LENGTH
        self.frame_buffer = []

        # Load TFLite model
        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_mule_kick.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(
                    f"[MULE KICK ST-GCN] Loaded {model_path} | "
                    f"input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}",
                    flush=True,
                )
            except Exception as exc:
                self._log_error("__init__", exc)
                self.interpreter = None
        else:
            print(f"[MULE KICK ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _log_error(self, func_name, exc):
        _, _, tb = sys.exc_info()
        frames = traceback.extract_tb(tb) if tb else []
        deepest = frames[-1] if frames else None
        line_no = deepest.lineno if deepest else -1
        src_line = deepest.line if deepest else ""
        print(
            f"[MULE KICK ERROR] {func_name} line={line_no} ({type(exc).__name__}): {exc} | code: {src_line}",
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

        for j in MULE_KICK_MASKED_JOINTS:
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
                f"[MULE KICK ST-GCN] Shape mismatch: expected={tuple(expected_shape)} actual={tuple(tensor.shape)}",
                flush=True,
            )
        return tensor

    def _evaluate_rep_with_stgcn(self, rep_num):
        """Runs ST-GCN once at rep completion using direct softmax output probabilities."""
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None
        frame_count = len(self.frame_buffer)

        if self.interpreter is None or frame_count < MIN_STGCN_REP_FRAMES:
            print(f"[MULE KICK ST-GCN] stgcn=skipped(<{MIN_STGCN_REP_FRAMES} frames)", flush=True)
            return None, None

        try:
            tensor_input = self._prepare_stgcn_sequence(self.frame_buffer)
            self.interpreter.set_tensor(self.input_details[0]["index"], tensor_input)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
            print(f"[DEBUG ST-GCN] out_shape={self.output_details[0]['shape']} out_dtype={self.output_details[0]['dtype']} output_data={output_data}", flush=True)

            if len(output_data) < 2 or not (np.isfinite(output_data[0]) and np.isfinite(output_data[1])):
                print("[MULE KICK ST-GCN] stgcn=ERROR", flush=True)
                return None, None

            p_bad = float(output_data[0])
            p_good = float(output_data[1])
            self.last_ml_bad_prob = p_bad
            self.last_ml_good_prob = p_good

            if p_bad >= ML_FAULT_CONFIDENCE_THRESHOLD:
                self.ml_posture_maintained = False
                print(
                    f"[MULE KICK ST-GCN] Flagged BAD FORM on full rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[MULE KICK ST-GCN] Approved rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            return p_bad, p_good
        except Exception as exc:
            self._log_error("_evaluate_rep_with_stgcn", exc)
            print("[MULE KICK ST-GCN] stgcn=ERROR", flush=True)
            return None, None

    def _reset_rep_tracking(self):
        self.rep_started = False
        self.target_height_reached = False
        self.half_height_reached = False
        self.max_lift_ratio = 0.0
        self.max_kick_angle = 0.0
        self.min_return_ratio = 1.0
        self.return_base_ratio = 0.0
        self.stall_trough_ratio = 1.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_return_floor = True
        self.active_side = None
        self.prev_lift_ratio = None
        self.reversal_frames = 0

        self.is_side_view = True
        self.both_feet_lifted = True
        self.knee_bent_90 = True
        self.spine_neutral = True
        self.arms_supported = True
        self.feet_near_hips = True
        self.ml_posture_maintained = True

        self.profile_frames = 0
        self.single_foot_frames = 0
        self.knee_bend_frames = 0
        self.arch_frames = 0
        self.arm_frames = 0
        self.feet_proximity_frames = 0
        self.ml_fault_frames = 0

        self.frame_buffer = []

    def _start_new_kick(self, side_key, lift_ratio, hip_angle, landmarks):
        """Cleanly initializes a new KICKING rep strictly from TABLETOP or LOCKED_FAULT."""
        self._reset_rep_tracking()
        self.state = "KICKING"
        self.rep_started = True
        self.active_side = side_key
        self.max_lift_ratio = lift_ratio
        self.max_kick_angle = hip_angle
        self.prev_lift_ratio = lift_ratio
        if len(self.frame_buffer) < MAX_REP_FRAMES:
            self.frame_buffer.append(self._extract_body_keypoints(landmarks))

    def _finalize_rep(
        self,
        is_bad_rep,
        reason_msg,
        avg_knee_angle,
        avg_hip_angle,
        is_half_rep=False,
        return_to_tabletop_direct=False,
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
            reason_msg = "Bad rep: AI flagged posture breakdown during the kick."

        if is_bad_rep:
            self.bad_reps += 1
            self.current_feedback = reason_msg
            print(
                f"[MULE KICK REP #{rep_num} -> BAD REP] reason={self.current_feedback} | "
                f"{ml_str} | max_lift={self.max_lift_ratio:.2f}, knee={avg_knee_angle:.1f}°",
                flush=True,
            )
            if rebound_restart_data is not None:
                r_side, r_lift, r_hip, r_landmarks = rebound_restart_data
                self._start_new_kick(r_side, r_lift, r_hip, r_landmarks)
                self.unlock_frames = 0
                self.locked_bent_anchor_lift = None
            else:
                self._reset_rep_tracking()
                if force_waiting:
                    self.state = "WAITING"
                    self.is_ready = False
                    self.tabletop_frames = 0
                    self.locked_bent_anchor_lift = None
                elif return_to_tabletop_direct:
                    self.state = "TABLETOP"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_lift = None
                else:
                    self.state = "LOCKED_FAULT"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_lift = avg_knee_angle
                    self.locked_rekick_frames = 0
        else:
            self.good_reps += 1
            self.current_feedback = (
                "Good Two-Foot Mule Kick! Clean rep."
                if is_half_rep
                else "Perfect Two-Foot Mule Kick! Great bilateral lift and soft landing."
            )
            print(
                f"[MULE KICK REP #{rep_num} -> GOOD REP] reason={self.current_feedback} | "
                f"{ml_str} | max_lift={self.max_lift_ratio:.2f}, knee={avg_knee_angle:.1f}°",
                flush=True,
            )
            self.state = "TABLETOP"
            self.locked_bent_anchor_lift = None
            self._reset_rep_tracking()

        self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
        total_reps = self.good_reps + self.bad_reps + self.half_reps
        form_score = 100 if self.state == "TABLETOP" else 0
        return {
            "exercise": "Mule Kick",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "knee_angle": round(avg_knee_angle, 1),
            "hip_angle": round(avg_hip_angle, 1),
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        try:
            return self._process_frame_inner(landmarks)
        except Exception as exc:
            self._log_error("process_frame", exc)
            total_reps = self.good_reps + self.bad_reps + self.half_reps
            form_score = 100 if self.state == "TABLETOP" else 0
            return {
                "exercise": "Mule Kick",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback,
                "knee_angle": 0.0,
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
            self.prev_lift_ratio = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self.max_lift_ratio >= MIN_VALID_REP_LIFT_RATIO:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Moved out of camera frame mid-rep! Return to start to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.tabletop_frames = 0
            form_score = 100 if self.state == "TABLETOP" else 0
            return {
                "exercise": "Mule Kick",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Step back: show full side profile on the floor",
                "knee_angle": 0.0,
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
        l_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value]
        r_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE.value]
        l_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value]
        r_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE.value]

        l_vis = sum([l_shoulder.visibility, l_hip.visibility, l_knee.visibility, l_ankle.visibility])
        r_vis = sum([r_shoulder.visibility, r_hip.visibility, r_knee.visibility, r_ankle.visibility])

        if max(l_vis, r_vis) < MIN_VISIBILITY_THRESHOLD:
            self.out_of_view_frames += 1
            self.prev_lift_ratio = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self.max_lift_ratio >= MIN_VALID_REP_LIFT_RATIO:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Left camera view mid-rep! Return to start to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.tabletop_frames = 0
            form_score = 100 if self.state == "TABLETOP" else 0
            return {
                "exercise": "Mule Kick",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Step back: show full side profile on the floor",
                "knee_angle": 0.0,
                "hip_angle": 0.0,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        self.out_of_view_frames = 0

        if self.rep_started and self.active_side in ("left", "right"):
            use_right = (self.active_side == "right")
        else:
            use_right = (r_vis >= l_vis)
        side_key = "right" if use_right else "left"

        if use_right:
            active_shoulder, active_elbow, active_wrist, active_hip, active_ankle = (
                r_shoulder, r_elbow, r_wrist, r_hip, r_ankle
            )
        else:
            active_shoulder, active_elbow, active_wrist, active_hip, active_ankle = (
                l_shoulder, l_elbow, l_wrist, l_hip, l_ankle
            )

        torso_len = np.hypot(active_shoulder.x - active_hip.x, active_shoulder.y - active_hip.y) or 0.40
        shoulder_span_x = abs(l_shoulder.x - r_shoulder.x)
        shoulder_span_ratio = shoulder_span_x / torso_len
        is_side = shoulder_span_ratio < SETUP_MAX_SHOULDER_SPAN_RATIO

        # 1. Quadruped / Bear-Crouch Upper-Body Support (Wrists under shoulders, arms straight)
        support_arm_angle = calculate_angle(active_shoulder, active_elbow, active_wrist)
        wrist_shoulder_drift = abs(active_wrist.x - active_shoulder.x) / torso_len
        arms_properly_stacked = (
            (support_arm_angle >= SETUP_MIN_SUPPORT_ARM_ANGLE)
            and (wrist_shoulder_drift <= SETUP_MAX_WRIST_SHOULDER_DRIFT)
        )

        # 2. Bilateral Hip & Knee Angles
        l_hip_angle = calculate_angle(l_shoulder, l_hip, l_knee)
        r_hip_angle = calculate_angle(r_shoulder, r_hip, r_knee)
        l_knee_angle = calculate_angle(l_hip, l_knee, l_ankle)
        r_knee_angle = calculate_angle(r_hip, r_knee, r_ankle)

        both_ankles_vis = (l_ankle.visibility > 0.40 and r_ankle.visibility > 0.40)
        both_knees_vis = (l_knee.visibility > 0.40 and r_knee.visibility > 0.40)

        if both_ankles_vis:
            avg_hip_angle = (l_hip_angle + r_hip_angle) / 2.0
            avg_knee_angle = (l_knee_angle + r_knee_angle) / 2.0
            lowest_ankle_y = max(l_ankle.y, r_ankle.y)
            highest_ankle_y = min(l_ankle.y, r_ankle.y)
            ankle_split_ratio = abs(l_ankle.y - r_ankle.y) / torso_len
        else:
            avg_hip_angle = r_hip_angle if r_vis >= l_vis else l_hip_angle
            avg_knee_angle = r_knee_angle if r_vis >= l_vis else l_knee_angle
            lowest_ankle_y = r_ankle.y if r_vis >= l_vis else l_ankle.y
            highest_ankle_y = lowest_ankle_y
            ankle_split_ratio = 0.0

        knee_split_ratio = (abs(l_knee.y - r_knee.y) / torso_len) if both_knees_vis else 0.0

        # 3. Two-Foot Vertical Lift & Hip-Proximity Check (Relative to Floor Baseline)
        floor_ankle_y = self.baseline_ankle_y if self.baseline_ankle_y is not None else lowest_ankle_y
        both_feet_lift_ratio = max(0.0, (floor_ankle_y - lowest_ankle_y) / torso_len)
        single_foot_lift_ratio = max(0.0, (floor_ankle_y - highest_ankle_y) / torso_len)
        both_heels_near_hip_height = (
            lowest_ankle_y <= (active_hip.y + 0.06)
            and both_feet_lift_ratio >= MIN_TOP_HIP_LIFT_RATIO
        )
        ankle_hip_x_ratio = abs(active_ankle.x - active_hip.x) / torso_len
        feet_close_to_hips = ankle_hip_x_ratio <= MAX_ANKLE_HIP_X_PROXIMITY_RATIO

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Hands Under Shoulders, Both Feet on Floor)
        # ---------------------------------------------------------
        vertical_drop = abs(active_shoulder.y - active_hip.y)
        is_horizontal = vertical_drop < SETUP_MAX_TORSO_DROP
        knees_loaded = (l_hip_angle < SETUP_MAX_HIP_ANGLE) or (r_hip_angle < SETUP_MAX_HIP_ANGLE)
        feet_on_floor = both_feet_lift_ratio <= REP_COMPLETE_LIFT_RATIO and single_foot_lift_ratio <= MIN_FOOT_LIFT_RATIO

        is_tabletop = is_side and is_horizontal and knees_loaded and arms_properly_stacked and feet_on_floor

        if is_tabletop:
            self.tabletop_frames += 1
            self.rest_exit_frames = 0
            if self.baseline_ankle_y is None:
                self.baseline_ankle_y = lowest_ankle_y
                self.baseline_knee_y = max(l_knee.y, r_knee.y)
                self.baseline_hip_y = active_hip.y
                self.baseline_wrist_y = active_wrist.y
            elif not self.rep_started:
                self.baseline_ankle_y = (
                    BASELINE_EXPONENTIAL_ALPHA * self.baseline_ankle_y
                    + BASELINE_NEW_SAMPLE_WEIGHT * lowest_ankle_y
                )
                self.baseline_knee_y = (
                    BASELINE_EXPONENTIAL_ALPHA * self.baseline_knee_y
                    + BASELINE_NEW_SAMPLE_WEIGHT * max(l_knee.y, r_knee.y)
                )
                self.baseline_hip_y = (
                    BASELINE_EXPONENTIAL_ALPHA * self.baseline_hip_y
                    + BASELINE_NEW_SAMPLE_WEIGHT * active_hip.y
                )
                self.baseline_wrist_y = (
                    BASELINE_EXPONENTIAL_ALPHA * self.baseline_wrist_y
                    + BASELINE_NEW_SAMPLE_WEIGHT * active_wrist.y
                )

            if self.tabletop_frames > SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.tabletop_frames = max(0, self.tabletop_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer = []
            if not is_side:
                feedback_msg = "Turn sideways to camera on all fours"
            elif not is_horizontal:
                feedback_msg = "Place hands on floor and keep back flat"
            elif not arms_properly_stacked:
                feedback_msg = "Stack wrists directly under shoulders with straight arms"
            else:
                feedback_msg = "Bend knees with both feet on the floor to begin"

            return {
                "exercise": "Mule Kick",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": 0,
                "feedback": feedback_msg,
                "knee_angle": round(avg_knee_angle, 1),
                "hip_angle": round(avg_hip_angle, 1),
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        if self.state == "TABLETOP" and not is_tabletop:
            self.rest_exit_frames += 1
            if self.rest_exit_frames >= REST_EXIT_FRAMES:
                self.state = "WAITING"
                self.is_ready = False
                self.tabletop_frames = 0
                self.rest_exit_frames = 0
                self._reset_rep_tracking()
                return {
                    "exercise": "Mule Kick",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": "Get on all fours sideways to camera: hands under shoulders, ready to kick BOTH feet up",
                    "knee_angle": round(avg_knee_angle, 1),
                    "hip_angle": round(avg_hip_angle, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        # ---------------------------------------------------------
        # 2. KINEMATIC TRIPWIRES (2-FRAME CONFIRMED PEAK LIFT)
        # ---------------------------------------------------------
        confirmed_high_lift = (
            max(both_feet_lift_ratio, self.prev_lift_ratio)
            if (self.rep_started and self.prev_lift_ratio is not None)
            else both_feet_lift_ratio
        )

        if self.rep_started and self.state in ["KICKING", "TOP", "RETURNING"]:
            self.max_lift_ratio = max(self.max_lift_ratio, confirmed_high_lift)
            self.max_kick_angle = max(self.max_kick_angle, avg_hip_angle)

            # A. Strict Side View Check (untouched from original logic)
            if not is_side:
                self.profile_frames += 1
                if self.profile_frames >= DEBOUNCE_PROFILE:
                    if self.is_side_view:
                        print(f"[MULE KICK FAULT] Lost side view: ratio={shoulder_span_ratio:.2f}", flush=True)
                    self.is_side_view = False
            else:
                self.profile_frames = max(0, self.profile_frames - 1)

            # B. Two-Foot Simultaneous Lift Check
            one_foot_left_on_floor = (
                both_ankles_vis
                and (single_foot_lift_ratio > MIN_FOOT_LIFT_RATIO)
                and (
                    (both_feet_lift_ratio < 0.10)
                    or (ankle_split_ratio > MAX_BILATERAL_ANKLE_SPLIT)
                    or (knee_split_ratio > MAX_BILATERAL_KNEE_SPLIT)
                )
            )
            if one_foot_left_on_floor:
                self.single_foot_frames += 1
                if self.single_foot_frames >= DEBOUNCE_SINGLE_FOOT:
                    if self.both_feet_lifted:
                        print(
                            f"[MULE KICK FAULT] Only 1 foot lifted! ankle_split={ankle_split_ratio:.2f}, "
                            f"low_foot_lift={both_feet_lift_ratio:.2f}, high_foot_lift={single_foot_lift_ratio:.2f}",
                            flush=True,
                        )
                    self.both_feet_lifted = False
            else:
                self.single_foot_frames = max(0, self.single_foot_frames - 1)

            # C. Bent Knees Check
            if both_feet_lift_ratio > 0.20:
                is_knee_bent = (MIN_KICK_KNEE_BEND_ANGLE <= avg_knee_angle <= MAX_KICK_KNEE_BEND_ANGLE)
                if not is_knee_bent:
                    self.knee_bend_frames += 1
                    if self.knee_bend_frames >= DEBOUNCE_KNEE_ANGLE:
                        if self.knee_bent_90:
                            print(
                                f"[MULE KICK FAULT] Knees not bent during kick: avg_knee={avg_knee_angle:.1f}°",
                                flush=True,
                            )
                        self.knee_bent_90 = False
                else:
                    self.knee_bend_frames = max(0, self.knee_bend_frames - 1)

            # D. Support Arms Locked & Hands Planted on Floor
            if support_arm_angle < (SETUP_MIN_SUPPORT_ARM_ANGLE - 12.0):
                self.arm_frames += 1
                if self.arm_frames >= DEBOUNCE_ARMS:
                    if self.arms_supported:
                        print(f"[MULE KICK FAULT] Support arms buckled: angle={support_arm_angle:.1f}°", flush=True)
                    self.arms_supported = False
            else:
                self.arm_frames = max(0, self.arm_frames - 1)

            # E. Spine / Hip Collapse Check
            hip_collapse = (active_hip.y - self.baseline_hip_y) if self.baseline_hip_y is not None else 0.0
            if hip_collapse > MAX_SPINE_COLLAPSE_DROP:
                self.arch_frames += 1
                if self.arch_frames >= DEBOUNCE_SPINE:
                    if self.spine_neutral:
                        print(f"[MULE KICK FAULT] Hips/spine sagged downward: drop={hip_collapse:.3f}", flush=True)
                    self.spine_neutral = False
            else:
                self.arch_frames = max(0, self.arch_frames - 1)

            # F. Foot Near Hips During Execution Check
            if both_feet_lift_ratio >= MIN_FOOT_LIFT_RATIO and not feet_close_to_hips:
                self.feet_proximity_frames += 1
                if self.feet_proximity_frames >= DEBOUNCE_FEET_PROXIMITY:
                    if self.feet_near_hips:
                        print(
                            f"[MULE KICK FAULT] Feet drifted too far from hips during kick: "
                            f"ankle_hip_x_ratio={ankle_hip_x_ratio:.2f} (max={MAX_ANKLE_HIP_X_PROXIMITY_RATIO})",
                            flush=True,
                        )
                    self.feet_near_hips = False
            else:
                self.feet_proximity_frames = max(0, self.feet_proximity_frames - 1)

        peak_hip_angle = max(self.max_kick_angle, avg_hip_angle)
        is_full_kick_rom = (
            self.both_feet_lifted
            and (peak_hip_angle >= MIN_KICK_HIP_ANGLE)
            and (
                confirmed_high_lift >= FULL_KICK_LIFT_RATIO
                or (both_heels_near_hip_height and confirmed_high_lift >= MIN_TOP_HIP_LIFT_RATIO)
            )
        )

        # ---------------------------------------------------------
        # 3. STATE MACHINE (STRICT TABLETOP START + REBOUND/STALL/RECOVERY)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_tabletop:
                self.unlock_frames += 1
                self.locked_rekick_frames = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state = "TABLETOP"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_lift = None
                    self._reset_rep_tracking()
                    self.current_feedback = "Reset complete! Press through hands and kick BOTH feet up."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor_lift is not None and is_side:
                    self.locked_bent_anchor_lift = min(self.locked_bent_anchor_lift, both_feet_lift_ratio)
                    if (
                        (both_feet_lift_ratio - self.locked_bent_anchor_lift) >= LOCKED_BENT_REKICK_DELTA
                        and single_foot_lift_ratio >= MIN_FOOT_LIFT_RATIO
                    ):
                        self.locked_rekick_frames += 1
                        if self.locked_rekick_frames >= DEBOUNCE_LOCKED_REKICK:
                            self.locked_bent_anchor_lift = None
                            self.locked_rekick_frames = 0
                            self._start_new_kick(side_key, both_feet_lift_ratio, avg_hip_angle, landmarks)
                            started_this_frame = True
                    else:
                        self.locked_rekick_frames = max(0, self.locked_rekick_frames - 1)

            if not started_this_frame:
                return {
                    "exercise": "Mule Kick",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": self.current_feedback,
                    "knee_angle": round(avg_knee_angle, 1),
                    "hip_angle": round(avg_hip_angle, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        if self.state == "WAITING" and self.is_ready:
            self.state = "TABLETOP"
            if self.post_rep_timer == 0:
                self.current_feedback = "Press into hands and kick BOTH feet up toward the ceiling!"

        # Initiate Kick strictly from TABLETOP via _start_new_kick
        elif self.state == "TABLETOP" and single_foot_lift_ratio >= MIN_FOOT_LIFT_RATIO:
            self._start_new_kick(side_key, both_feet_lift_ratio, avg_hip_angle, landmarks)
            started_this_frame = True
            if self.post_rep_timer == 0:
                self.current_feedback = "Drive BOTH heels high into the air, keep arms locked..."

        # Full Kick Height Reached
        elif self.state == "KICKING" and not started_this_frame and is_full_kick_rom:
            self.state = "TOP"
            self.target_height_reached = True
            self.reversal_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Great two-foot kick height! Land softly on the balls of your feet."

        # Early downward reversal (Half Rep Branch - treated as valid kick height only if hip angle & lift are sufficient)
        elif self.state == "KICKING" and not started_this_frame and not self.target_height_reached and (
            (self.max_lift_ratio - both_feet_lift_ratio) > EARLY_REVERSAL_RATIO_DELTA
            or (single_foot_lift_ratio < MIN_FOOT_LIFT_RATIO and self.max_lift_ratio > 0.05)
        ):
            self.reversal_frames += 1
            if self.reversal_frames >= DEBOUNCE_HALF_REP:
                if self.max_lift_ratio >= HALF_KICK_LIFT_RATIO and peak_hip_angle >= MIN_KICK_HIP_ANGLE:
                    self.half_height_reached = True
                self.state = "RETURNING"
                self.return_base_ratio = self.max_lift_ratio
                self.min_return_ratio = both_feet_lift_ratio
                self.stall_trough_ratio = both_feet_lift_ratio
                self.stall_frames = 0
                self.rebound_frames = 0
                self.current_feedback = "Lower both feet under control back to the floor..."

        # Controlled Return from TOP
        elif self.state == "TOP" and (self.max_lift_ratio - both_feet_lift_ratio) >= RETURNING_START_RATIO_DROP:
            self.state = "RETURNING"
            self.return_base_ratio = self.max_lift_ratio
            self.min_return_ratio = both_feet_lift_ratio
            self.stall_trough_ratio = both_feet_lift_ratio
            self.stall_frames = 0
            self.rebound_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Land softly on both feet with knees bent..."

        if self.state == "KICKING" and not ((self.max_lift_ratio - both_feet_lift_ratio) > EARLY_REVERSAL_RATIO_DELTA):
            self.reversal_frames = max(0, self.reversal_frames - 1)

        if self.state == "RETURNING":
            self.min_return_ratio = min(self.min_return_ratio, both_feet_lift_ratio)
            returned_enough = (self.return_base_ratio - self.min_return_ratio) >= RECOVERY_MIN_RETURN_DELTA
            if not self.target_height_reached and not returned_enough and is_full_kick_rom:
                self.target_height_reached = True
                self.state = "TOP"
                self.rebound_frames = 0
                self.stall_frames = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Great two-foot kick height! Land softly on the balls of your feet."
            else:
                rebounding_up = (
                    (self.return_base_ratio - self.min_return_ratio) >= MIN_RETURN_FOR_PARTIAL_REP
                    and self.min_return_ratio <= PARTIAL_TOP_REBOUND_MAX_RATIO
                    and (both_feet_lift_ratio - self.min_return_ratio) > PARTIAL_TOP_REBOUND_DELTA
                )
                if rebounding_up:
                    self.rebound_frames += 1
                    if self.rebound_frames >= REBOUND_DEBOUNCE:
                        self.full_return_floor = False
                else:
                    self.rebound_frames = max(0, self.rebound_frames - 1)

                if (self.return_base_ratio - self.min_return_ratio) >= MIN_RETURN_FOR_PARTIAL_REP and single_foot_lift_ratio > REP_COMPLETE_LIFT_RATIO:
                    if both_feet_lift_ratio <= (self.stall_trough_ratio - RETURNING_STALL_PROGRESS_RATIO):
                        self.stall_trough_ratio = both_feet_lift_ratio
                        self.stall_frames = 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= RETURNING_STALL_FRAMES:
                            self.full_return_floor = False
                else:
                    self.stall_frames = 0
                    self.stall_trough_ratio = both_feet_lift_ratio

        # Record NTU-25 skeleton frame during active rep for full-rep ST-GCN evaluation
        if self.rep_started and not started_this_frame and self.state in ["KICKING", "TOP", "RETURNING"]:
            if len(self.frame_buffer) < MAX_REP_FRAMES:
                self.frame_buffer.append(self._extract_body_keypoints(landmarks))

        self.prev_lift_ratio = both_feet_lift_ratio

        # ---------------------------------------------------------
        # 4. REP COMPLETION & THREE-TIER EVALUATION
        # ---------------------------------------------------------
        if self.rep_started and not started_this_frame and single_foot_lift_ratio <= REP_COMPLETE_LIFT_RATIO:
            self.complete_frames += 1
        else:
            self.complete_frames = 0

        rebounded_without_return = (not self.full_return_floor) and (self.rebound_frames >= REBOUND_DEBOUNCE)
        stalled_finish = (not self.full_return_floor) and (self.stall_frames >= RETURNING_STALL_FRAMES)
        can_complete_phase = self.state in ["RETURNING", "TOP", "KICKING"]

        if self.rep_started and not started_this_frame and can_complete_phase and (
            self.complete_frames >= DEBOUNCE_COMPLETE or rebounded_without_return or stalled_finish
        ):
            if (
                self.max_lift_ratio < MIN_VALID_REP_LIFT_RATIO
                and not self.target_height_reached
                and not self.half_height_reached
                and self.is_side_view
                and self.both_feet_lifted
                and self.arms_supported
                and self.spine_neutral
                and self.feet_near_hips
                and self.full_return_floor
            ):
                self._reset_rep_tracking()
                self.state = "TABLETOP"
                return {
                    "exercise": "Mule Kick",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 100,
                    "feedback": self.current_feedback,
                    "knee_angle": round(avg_knee_angle, 1),
                    "hip_angle": round(avg_hip_angle, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

            is_bad_rep = False
            is_half_rep = False
            reason_msg = self.current_feedback

            if not self.is_side_view:
                reason_msg = "Bad rep: Stay sideways to camera! Return to start to reset."
                is_bad_rep = True
            elif not self.both_feet_lifted:
                reason_msg = "Bad rep: Kick with BOTH feet together! Do not leave one foot on the floor."
                is_bad_rep = True
            elif not self.feet_near_hips:
                reason_msg = "Bad rep: Keep your feet closer to your hips during the kick!"
                is_bad_rep = True
            elif not self.arms_supported:
                reason_msg = "Bad rep: Keep your arms locked straight with hands under shoulders!"
                is_bad_rep = True
            elif not self.knee_bent_90:
                reason_msg = "Bad rep: Keep your knees bent as you kick both heels up!"
                is_bad_rep = True
            elif not self.spine_neutral:
                reason_msg = "Bad rep: Keep your core braced! Do not collapse your hips."
                is_bad_rep = True
            elif not self.full_return_floor:
                reason_msg = "Bad rep: Incomplete return! Lower both feet all the way back to the floor."
                is_bad_rep = True
            elif not (self.target_height_reached or self.half_height_reached):
                reason_msg = "Bad rep: Kick was too low! Drive both feet higher off the floor."
                is_bad_rep = True
            elif not self.target_height_reached and self.half_height_reached:
                is_half_rep = True

            if not is_bad_rep and not self.ml_posture_maintained:
                is_half_rep = False
                reason_msg = "Bad rep: AI flagged posture breakdown during the kick."
                is_bad_rep = True

            rebound_data = (
                (side_key, both_feet_lift_ratio, avg_hip_angle, landmarks)
                if (rebounded_without_return and is_side and single_foot_lift_ratio >= MIN_FOOT_LIFT_RATIO)
                else None
            )
            return self._finalize_rep(
                is_bad_rep,
                reason_msg,
                avg_knee_angle,
                avg_hip_angle,
                is_half_rep=is_half_rep,
                return_to_tabletop_direct=(self.complete_frames >= DEBOUNCE_COMPLETE and is_tabletop),
                rebound_restart_data=rebound_data,
            )

        # Dynamic Form Score (100% when TABLETOP; fault deductions otherwise)
        if self.state == "TABLETOP":
            form_score = 100
        else:
            form_score = 100
            if not self.is_side_view: form_score -= 35
            if not self.both_feet_lifted: form_score -= 45
            if not self.feet_near_hips: form_score -= 25
            if not self.knee_bent_90: form_score -= 30
            if not self.spine_neutral: form_score -= 30
            if not self.arms_supported: form_score -= 25
            if not self.ml_posture_maintained: form_score -= 35
            if not (self.target_height_reached or self.half_height_reached) and self.state == "RETURNING": form_score -= 15
        form_score = max(0, form_score)

        return {
            "exercise": "Mule Kick",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "knee_angle": round(avg_knee_angle, 1),
            "hip_angle": round(avg_hip_angle, 1),
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }