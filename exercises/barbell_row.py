import os
import sys
import traceback
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# =====================================================================
# TRACKER TUNING CONFIGURATION (BARBELL ROW - SIDE VIEW + ST-GCN)
# =====================================================================

# 1. Setup & Starting Guard Parameters
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.35  # Strict side profile ratio (shoulder X-span / torso length)
SETUP_TORSO_MIN_ANGLE = 10.0          # Minimum forward hinge angle to count as setup
SETUP_TORSO_MAX_ANGLE = 70.0          # Maximum forward hinge angle to count as setup
SETUP_ELBOW_MIN_ANGLE = 115.0         # Arms must hang extended (> 115°)
SETUP_MIN_READY_FRAMES = 5            # Frames required in setup to transition to READY
UNLOCK_RESET_FRAMES = 15              # Frames in setup position required to clear LOCKED_FAULT (~0.5s)
MIN_VISIBILITY_THRESHOLD = 1.6        # Minimum cumulative visibility across core profile joints
MIN_LANDMARK_VISIBILITY = 0.35        # Minimum active landmark visibility before counting out-of-view
REST_EXIT_FRAMES = 12                 # Frames out of setup while resting before returning to WAITING
OUT_OF_VIEW_RESET_FRAMES = 15         # Frames with missing/low-visibility landmarks before resetting

# 2. Strict Kinematic & Form Thresholds
TORSO_MIN_ANGLE = 10.0                # Minimum forward hinge angle during rep
TORSO_MAX_ANGLE = 72.0                # Maximum torso upright limit during rep
SHIN_MIN_ANGLE = 80.0                 # Minimum shin angle to horizontal
SHIN_MAX_ANGLE = 100.0                # Maximum shin forward tilt angle
THIGH_MIN_ANGLE = 48.0                # Minimum knee-to-butt bend angle
THIGH_MAX_ANGLE = 88.0                # Maximum knee-to-butt bend angle
KNEE_LOCKOUT_MAX = 168.0              # Knees locked straight cutoff threshold
SPINE_MIN_ANGLE = 112.0               # Angle below which back rounding is flagged
FOREARM_MAX_TILT = 50.0               # Forearm tilt angle limit before flagging curling
FOOT_ALIGN_MAX_OFFSET = 0.10          # Screen-width ankle offset limit before flagging split stance

# 3. Pull Depth, Half-Rep & Return / Completion Thresholds
FULL_PULL_ELBOW_ANGLE = 92.0          # Elbow angle required to count full row depth
ARM_HORIZONTAL_TILT_MAX = 22.0        # Upper arm tilt angle relative to horizontal
ARM_ELBOW_SHOULDER_Y_MARGIN = 0.035   # Max vertical offset of elbow below shoulder
PULL_START_ELBOW_ANGLE = 125.0        # Transition threshold from EXTENDED/DESCENDING to ASCENDING
RETURN_START_ELBOW_ANGLE = 100.0      # Transition threshold from TOP to DESCENDING
EARLY_REVERSAL_DELTA = 10.0           # Reversal angle delta from peak before full ROM triggers half-rep
ECCENTRIC_DROP_SPEED_MAX = 35.0       # Angular speed threshold for uncontrolled free-fall drop
MIN_DROP_DISP_RATIO = 0.06            # Vertical wrist drop ratio to corroborate free-fall
REP_COMPLETE_ELBOW_ANGLE = 128.0      # Arm extension threshold to evaluate rep completion
PEAK_TO_RETURN_DELTA = 8.0            # Min rise off peak before leaving TOP
REBOUND_MIN_DESC_ELBOW = 105.0
REBOUND_DELTA_DEG = 12.0
DESCENDING_STALL_FRAMES = 24
DESCENDING_STALL_PROGRESS_DEG = 4.0
MIN_DESC_FOR_GUARD = 18.0
RECOVERY_MIN_DESC_DELTA = 8.0

# 4. Debounce Frame Thresholds
DEBOUNCE_PROFILE = 2                  # Fast trigger when rotating out of strict side view
DEBOUNCE_FOOT_ALIGN = 8               # Frames before flagging foot misalignment
DEBOUNCE_SHIN = 8                     # Frames before flagging shin drift
DEBOUNCE_KNEE = 8                     # Frames before flagging straight/locked legs
DEBOUNCE_TORSO = 12                   # Frames before flagging improper torso hinge
DEBOUNCE_SPINE = 8                    # Frames before flagging rounded back
DEBOUNCE_FOREARM = 8                  # Frames before flagging bicep curl cheat
DEBOUNCE_DROP = 3                     # Frames before flagging eccentric free-fall
DEBOUNCE_HALF_REP = 8                 # Frames before flagging premature reversal / incomplete row
DEBOUNCE_COMPLETE = 2                 # Consecutive frames required in extension to finish rep
REBOUND_DEBOUNCE = 3
DEBOUNCE_LOCKED_REPULL = 3
LOCKED_BENT_REPULL_DELTA = 14.0

# 5. Full-Rep ST-GCN Settings (Matches prepare_fit3d_data.py plank_core_exercises mask)
# ST-GCN already ends in Dense(2, activation="softmax") - read probabilities directly (no double softmax)
ML_FAULT_CONFIDENCE_THRESHOLD = 0.82
STGCN_FAULT_THRESHOLD = 0.82          # ST-GCN confidence evaluation threshold
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30                  # ST-GCN temporal frame buffer size
MAX_REP_FRAMES = 600
BARBELL_ROW_MASKED_JOINTS = (13, 14, 15, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40         # Duration feedback remains visible post-rep

# =====================================================================


class BarbellRowTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = 0
        self.bad_reps = 0
        self.half_reps = 0

        self.rep_started = False
        self.pull_reached = False
        self.min_elbow_angle = 180.0
        self.max_elbow_angle = 0.0
        self.stall_peak_elbow = 0.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_extension_bottom = True
        self.descending_base_elbow = 0.0
        self.max_descending_elbow = 0.0

        self.active_side = None
        self.facing_sign = 1.0
        self.prev_elbow_angle = None
        self.prev_wrist_y = None

        # Biomechanical Tripwires (SIDE / SAGITTAL VIEW)
        self.is_side_view = True
        self.feet_aligned = True
        self.shin_angle_proper = True
        self.knee_bend_proper = True
        self.torso_angle_proper = True
        self.neutral_spine = True
        self.forearm_path_correct = True
        self.controlled_descent = True
        self.ml_posture_maintained = True

        # Last ST-GCN rep evaluation telemetry
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None

        # Debounce counters
        self.profile_frames = 0
        self.foot_align_frames = 0
        self.shin_frames = 0
        self.knee_frames = 0
        self.torso_frames = 0
        self.spine_frames = 0
        self.forearm_frames = 0
        self.half_rep_frames = 0
        self.drop_frames = 0

        self.out_of_view_frames = 0
        self.rest_exit_frames = 0
        self.unlock_frames = 0
        self.locked_bent_anchor_elbow = None
        self.locked_repull_frames = 0

        self.ready_frames = 0
        self.is_ready = False
        self.post_rep_timer = 0
        self.current_feedback = "Stand sideways, hinge at hips, keep knees softly bent"
        self.mp_pose = mp.solutions.pose

        # Full-rep NTU-25 skeleton collector (resampled to 30 frames at rep completion)
        self.sequence_length = SEQUENCE_LENGTH
        self.frame_buffer = []

        # Load TFLite model
        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_barbell_row.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(
                    f"[BARBELL ROW ST-GCN] Loaded {model_path} | "
                    f"input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}",
                    flush=True,
                )
            except Exception as exc:
                self._log_error("__init__", exc)
                self.interpreter = None
        else:
            print(f"[BARBELL ROW ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _log_error(self, func_name, exc):
        _, _, tb = sys.exc_info()
        frames = traceback.extract_tb(tb) if tb else []
        deepest = frames[-1] if frames else None
        line_no = deepest.lineno if deepest else -1
        src_line = deepest.line if deepest else ""
        print(
            f"[BARBELL ROW ERROR] {func_name} line={line_no} ({type(exc).__name__}): {exc} | code: {src_line}",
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

        ntu[0] = (ntu[12] + ntu[16]) / 2.0  # Base Spine / Mid-Hip
        ntu[2] = (ntu[4] + ntu[8]) / 2.0    # Spine Shoulder / Mid-Shoulder
        ntu[1] = (ntu[0] + ntu[2]) / 2.0    # Mid Spine
        ntu[20] = ntu[2]                    # Chest

        ntu[21] = xyz(17)  # Left Pinky
        ntu[22] = xyz(21)  # Left Thumb
        ntu[23] = xyz(18)  # Right Pinky
        ntu[24] = xyz(22)  # Right Thumb
        return ntu

    def _prepare_stgcn_sequence(self, rep_frames):
        """Resamples full rep to 30 frames (nearest index), applies plank_core mask, and normalizes."""
        current_length = len(rep_frames)
        if current_length == 0:
            seq = np.zeros((self.sequence_length, 25, 3), dtype=np.float32)
        else:
            indices = np.linspace(0, current_length - 1, self.sequence_length, dtype=int)
            seq = np.array([rep_frames[i] for i in indices], dtype=np.float32)

        for j in BARBELL_ROW_MASKED_JOINTS:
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
            tensor_input = np.transpose(norm_seq, (2, 0, 1))[None, :, :, :, None].astype(np.float32)
        elif len(expected_shape) == 4 and tuple(expected_shape[1:]) == (3, self.sequence_length, 25):
            tensor_input = np.transpose(norm_seq, (2, 0, 1))[None, :, :, :].astype(np.float32)
        else:
            tensor_input = np.expand_dims(norm_seq, axis=0).astype(np.float32)

        input_dtype = self.input_details[0]["dtype"]
        if input_dtype == np.int8:
            scale, zero_point = self.input_details[0]["quantization"]
            if scale and scale > 0:
                tensor_input = np.clip(np.round(tensor_input / scale + zero_point), -128, 127).astype(np.int8)
            else:
                tensor_input = tensor_input.astype(np.int8)
        else:
            tensor_input = tensor_input.astype(input_dtype)

        if tuple(tensor_input.shape) != tuple(expected_shape):
            print(
                f"[BARBELL ROW ST-GCN] Shape mismatch: expected={tuple(expected_shape)} actual={tuple(tensor_input.shape)}",
                flush=True,
            )
        return tensor_input

    def _evaluate_rep_with_stgcn(self, rep_num):
        """Runs ST-GCN once at rep completion using direct softmax output probabilities."""
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None
        frame_count = len(self.frame_buffer)

        if self.interpreter is None or frame_count < MIN_STGCN_REP_FRAMES:
            print(f"[BARBELL ROW ST-GCN] stgcn=skipped(<{MIN_STGCN_REP_FRAMES} frames)", flush=True)
            return None, None

        try:
            tensor_input = self._prepare_stgcn_sequence(self.frame_buffer)
            self.interpreter.set_tensor(self.input_details[0]["index"], tensor_input)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
            print(f"[DEBUG ST-GCN] out_shape={self.output_details[0]['shape']} out_dtype={self.output_details[0]['dtype']} output_data={output_data}", flush=True)

            if len(output_data) < 2 or not (np.isfinite(output_data[0]) and np.isfinite(output_data[1])):
                print("[BARBELL ROW ST-GCN] stgcn=ERROR", flush=True)
                return None, None

            # Model ends in Dense(2, activation="softmax"); read probabilities directly without extra softmax
            p_bad = float(output_data[0])
            p_good = float(output_data[1])
            self.last_ml_bad_prob = p_bad
            self.last_ml_good_prob = p_good

            threshold = max(ML_FAULT_CONFIDENCE_THRESHOLD, STGCN_FAULT_THRESHOLD)
            if p_bad >= threshold:
                self.ml_posture_maintained = False
                print(
                    f"[BARBELL ROW ST-GCN] Flagged rep #{rep_num} p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[BARBELL ROW ST-GCN] Approved rep #{rep_num} p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            return p_bad, p_good
        except Exception as exc:
            self._log_error("_evaluate_rep_with_stgcn", exc)
            print("[BARBELL ROW ST-GCN] stgcn=ERROR", flush=True)
            return None, None

    def _reset_rep_tracking(self):
        self.rep_started = False
        self.pull_reached = False
        self.min_elbow_angle = 180.0
        self.max_elbow_angle = 0.0
        self.stall_peak_elbow = 0.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_extension_bottom = True
        self.descending_base_elbow = 0.0
        self.max_descending_elbow = 0.0

        self.active_side = None
        self.facing_sign = 1.0
        self.prev_elbow_angle = None
        self.prev_wrist_y = None

        self.is_side_view = True
        self.feet_aligned = True
        self.shin_angle_proper = True
        self.knee_bend_proper = True
        self.torso_angle_proper = True
        self.neutral_spine = True
        self.forearm_path_correct = True
        self.controlled_descent = True
        self.ml_posture_maintained = True

        self.profile_frames = 0
        self.foot_align_frames = 0
        self.shin_frames = 0
        self.knee_frames = 0
        self.torso_frames = 0
        self.spine_frames = 0
        self.forearm_frames = 0
        self.drop_frames = 0
        self.half_rep_frames = 0

        self.frame_buffer = []

    def _start_new_pull(self, side_key, facing_sign, min_elbow_angle, avg_wrist_y, landmarks):
        """Cleanly initializes a new ASCENDING row rep strictly from EXTENDED or LOCKED_FAULT."""
        self._reset_rep_tracking()
        self.state = "ASCENDING"
        self.rep_started = True
        self.active_side = side_key
        self.facing_sign = facing_sign
        self.min_elbow_angle = min_elbow_angle
        self.prev_elbow_angle = min_elbow_angle
        self.prev_wrist_y = avg_wrist_y
        if len(self.frame_buffer) < MAX_REP_FRAMES:
            self.frame_buffer.append(self._extract_body_keypoints(landmarks))

    def _finalize_rep(
        self,
        is_bad_rep,
        reason_msg,
        elbow_angle,
        raw_knee_angle,
        torso_angle_horizontal,
        shin_angle_horizontal,
        thigh_angle_horizontal,
        return_to_extended_direct=False,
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
            reason_msg = "Bad rep: AI flagged poor spinal mechanics! Return to start."

        if is_bad_rep:
            self.bad_reps += 1
            self.current_feedback = reason_msg
            print(
                f"[BARBELL ROW REP #{rep_num} -> BAD REP] reason={self.current_feedback} | "
                f"{ml_str} | min_elbow={self.min_elbow_angle:.1f} deg",
                flush=True,
            )
            if rebound_restart_data is not None:
                r_side, r_sign, r_elbow, r_wrist_y, r_landmarks = rebound_restart_data
                self._start_new_pull(r_side, r_sign, r_elbow, r_wrist_y, r_landmarks)
                self.unlock_frames = 0
                self.locked_bent_anchor_elbow = None
            else:
                self._reset_rep_tracking()
                if force_waiting:
                    self.state = "WAITING"
                    self.is_ready = False
                    self.ready_frames = 0
                    self.locked_bent_anchor_elbow = None
                elif return_to_extended_direct:
                    self.state = "EXTENDED"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = None
                else:
                    self.state = "LOCKED_FAULT"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = elbow_angle
                    self.locked_repull_frames = 0
        else:
            self.good_reps += 1
            self.current_feedback = "Great row! Clean rep."
            print(
                f"[BARBELL ROW REP #{rep_num} -> GOOD REP] reason={self.current_feedback} | "
                f"{ml_str} | min_elbow={self.min_elbow_angle:.1f} deg",
                flush=True,
            )
            self.state = "EXTENDED"
            self.locked_bent_anchor_elbow = None
            self._reset_rep_tracking()

        self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
        total_reps = self.good_reps + self.bad_reps + self.half_reps
        form_score = 100 if self.state == "EXTENDED" else 0
        return {
            "exercise": "Barbell Row",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "elbow_angle": round(elbow_angle, 1),
            "knee_angle": round(raw_knee_angle, 1),
            "hip_angle": round(torso_angle_horizontal, 1),
            "shin_angle": round(shin_angle_horizontal, 1),
            "thigh_angle": round(thigh_angle_horizontal, 1),
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        try:
            return self._process_frame_inner(landmarks)
        except Exception as exc:
            self._log_error("process_frame", exc)
            total_reps = self.good_reps + self.bad_reps + self.half_reps
            form_score = 100 if self.state == "EXTENDED" else 0
            return {
                "exercise": "Barbell Row",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback,
                "elbow_angle": 0.0,
                "knee_angle": 0.0,
                "hip_angle": 0.0,
                "shin_angle": 0.0,
                "thigh_angle": 0.0,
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
            self.prev_wrist_y = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self.min_elbow_angle <= PULL_START_ELBOW_ANGLE - 10.0:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Moved out of camera frame mid-rep! Return to start to reset.",
                        0.0, 0.0, 0.0, 0.0, 0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.ready_frames = 0
            form_score = 100 if self.state == "EXTENDED" else 0
            return {
                "exercise": "Barbell Row",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Step back to show full body profile (side view)",
                "elbow_angle": 0.0,
                "knee_angle": 0.0,
                "hip_angle": 0.0,
                "shin_angle": 0.0,
                "thigh_angle": 0.0,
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

        l_vis = sum([l_shoulder.visibility, l_elbow.visibility, l_hip.visibility, l_knee.visibility])
        r_vis = sum([r_shoulder.visibility, r_elbow.visibility, r_hip.visibility, r_knee.visibility])

        if max(l_vis, r_vis) < MIN_VISIBILITY_THRESHOLD:
            self.out_of_view_frames += 1
            self.prev_elbow_angle = None
            self.prev_wrist_y = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self.min_elbow_angle <= PULL_START_ELBOW_ANGLE - 10.0:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Left camera view mid-rep! Return to start to reset.",
                        0.0, 0.0, 0.0, 0.0, 0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.ready_frames = 0
            form_score = 100 if self.state == "EXTENDED" else 0
            return {
                "exercise": "Barbell Row",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Step back to show full body profile (side view)",
                "elbow_angle": 0.0,
                "knee_angle": 0.0,
                "hip_angle": 0.0,
                "shin_angle": 0.0,
                "thigh_angle": 0.0,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        self.out_of_view_frames = 0

        if self.rep_started and self.active_side in ("left", "right"):
            use_right = (self.active_side == "right")
        else:
            use_right = (r_vis >= l_vis)
        side_key = "right" if use_right else "left"

        active_ear = r_ear if use_right else l_ear
        active_shoulder = r_shoulder if use_right else l_shoulder
        active_elbow = r_elbow if use_right else l_elbow
        active_wrist = r_wrist if use_right else l_wrist
        active_hip = r_hip if use_right else l_hip
        active_knee = r_knee if use_right else l_knee
        active_ankle = r_ankle if use_right else l_ankle

        elbow_angle = calculate_angle(active_shoulder, active_elbow, active_wrist)
        raw_knee_angle = calculate_angle(active_hip, active_knee, active_ankle)
        spine_angle = calculate_angle(active_ear, active_shoulder, active_hip)

        dx_torso = abs(active_shoulder.x - active_hip.x)
        dy_torso = abs(active_shoulder.y - active_hip.y)
        torso_len = max(np.hypot(dx_torso, dy_torso), 0.25)
        shoulder_span_x = abs(l_shoulder.x - r_shoulder.x)
        is_side = (shoulder_span_x / torso_len) < SETUP_MAX_SHOULDER_SPAN_RATIO

        dx_thigh = abs(active_hip.x - active_knee.x)
        dy_thigh = abs(active_hip.y - active_knee.y)
        thigh_angle_horizontal = np.degrees(np.arctan2(dy_thigh, dx_thigh)) if dx_thigh > 0 else 90.0

        is_knee_locked_straight = raw_knee_angle > KNEE_LOCKOUT_MAX
        is_thigh_in_bend_window = (THIGH_MIN_ANGLE <= thigh_angle_horizontal <= THIGH_MAX_ANGLE)

        torso_angle_horizontal = np.degrees(np.arctan2(dy_torso, dx_torso)) if dx_torso > 0 else 90.0

        dx_shin = abs(active_knee.x - active_ankle.x)
        dy_shin = abs(active_knee.y - active_ankle.y)
        shin_angle_horizontal = np.degrees(np.arctan2(dy_shin, dx_shin)) if dx_shin > 0 else 90.0

        ankle_x_offset = abs(l_ankle.x - r_ankle.x)

        dx_arm = abs(active_elbow.x - active_shoulder.x)
        dy_arm = abs(active_elbow.y - active_shoulder.y)
        arm_tilt_from_horizontal = np.degrees(np.arctan2(dy_arm, dx_arm)) if dx_arm > 0 else 90.0
        is_upper_arm_horizontal = (
            (arm_tilt_from_horizontal <= ARM_HORIZONTAL_TILT_MAX)
            or (active_elbow.y <= (active_shoulder.y + ARM_ELBOW_SHOULDER_Y_MARGIN))
        )

        dx_forearm = abs(active_wrist.x - active_elbow.x)
        dy_forearm = abs(active_wrist.y - active_elbow.y)
        forearm_tilt = np.degrees(np.arctan2(dx_forearm, dy_forearm)) if dy_forearm > 0 else 90.0

        if self.rep_started:
            facing_sign = self.facing_sign
        else:
            facing_sign = 1.0 if (active_shoulder.x >= active_hip.x) else -1.0

        # ---------------------------------------------------------
        # 1. SETUP GUARD
        # ---------------------------------------------------------
        is_in_hinge = (
            is_side
            and (SETUP_TORSO_MIN_ANGLE <= torso_angle_horizontal <= SETUP_TORSO_MAX_ANGLE)
            and (elbow_angle > SETUP_ELBOW_MIN_ANGLE)
            and (not is_knee_locked_straight)
        )

        if is_in_hinge:
            self.ready_frames += 1
            self.rest_exit_frames = 0
        else:
            self.ready_frames = max(0, self.ready_frames - 1)

        if self.ready_frames > SETUP_MIN_READY_FRAMES:
            self.is_ready = True

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer = []
            if not is_side:
                feedback_msg = "Turn sideways to camera (side view)"
            elif is_knee_locked_straight:
                feedback_msg = "Bend knees slightly, avoid locking legs"
            else:
                feedback_msg = "Hinge at hips, keep knees soft, let arms hang down"
            return {
                "exercise": "Barbell Row",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": 0,
                "feedback": feedback_msg,
                "elbow_angle": round(elbow_angle, 1),
                "knee_angle": round(raw_knee_angle, 1),
                "hip_angle": round(torso_angle_horizontal, 1),
                "shin_angle": round(shin_angle_horizontal, 1),
                "thigh_angle": round(thigh_angle_horizontal, 1),
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        if self.state == "EXTENDED" and not is_in_hinge:
            self.rest_exit_frames += 1
            if self.rest_exit_frames >= REST_EXIT_FRAMES:
                self.state = "WAITING"
                self.is_ready = False
                self.ready_frames = 0
                self.rest_exit_frames = 0
                self._reset_rep_tracking()
                return {
                    "exercise": "Barbell Row",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": "Hinge at hips, keep knees soft, let arms hang down to resume",
                    "elbow_angle": round(elbow_angle, 1),
                    "knee_angle": round(raw_knee_angle, 1),
                    "hip_angle": round(torso_angle_horizontal, 1),
                    "shin_angle": round(shin_angle_horizontal, 1),
                    "thigh_angle": round(thigh_angle_horizontal, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        # ---------------------------------------------------------
        # 2. KINEMATIC TRIPWIRES (2-FRAME CONFIRMED EXTREMA)
        # ---------------------------------------------------------
        confirmed_low_elbow = min(elbow_angle, self.prev_elbow_angle) if (self.prev_elbow_angle is not None and self.rep_started) else elbow_angle
        confirmed_high_elbow = max(elbow_angle, self.prev_elbow_angle) if (self.prev_elbow_angle is not None and self.rep_started) else elbow_angle

        if self.rep_started and self.state in ["ASCENDING", "TOP", "DESCENDING"]:
            self.min_elbow_angle = min(self.min_elbow_angle, confirmed_low_elbow)
            self.max_elbow_angle = max(self.max_elbow_angle, confirmed_high_elbow)

            if not is_side:
                self.profile_frames += 1
                if self.profile_frames >= DEBOUNCE_PROFILE:
                    self.is_side_view = False
            else:
                self.profile_frames = max(0, self.profile_frames - 1)

            if ankle_x_offset > FOOT_ALIGN_MAX_OFFSET:
                self.foot_align_frames += 1
                if self.foot_align_frames >= DEBOUNCE_FOOT_ALIGN:
                    self.feet_aligned = False
            else:
                self.foot_align_frames = max(0, self.foot_align_frames - 1)

            if (shin_angle_horizontal < SHIN_MIN_ANGLE) or (shin_angle_horizontal > SHIN_MAX_ANGLE):
                self.shin_frames += 1
                if self.shin_frames >= DEBOUNCE_SHIN:
                    self.shin_angle_proper = False
            else:
                self.shin_frames = max(0, self.shin_frames - 1)

            if is_knee_locked_straight or (not is_thigh_in_bend_window and raw_knee_angle > 164.0):
                self.knee_frames += 1
                if self.knee_frames >= DEBOUNCE_KNEE:
                    self.knee_bend_proper = False
            else:
                self.knee_frames = max(0, self.knee_frames - 1)

            if (torso_angle_horizontal < TORSO_MIN_ANGLE) or (torso_angle_horizontal > TORSO_MAX_ANGLE):
                self.torso_frames += 1
                if self.torso_frames >= DEBOUNCE_TORSO:
                    self.torso_angle_proper = False
            else:
                self.torso_frames = max(0, self.torso_frames - 1)

            if active_ear.visibility >= 0.35 and spine_angle < SPINE_MIN_ANGLE:
                self.spine_frames += 1
                if self.spine_frames >= DEBOUNCE_SPINE:
                    self.neutral_spine = False
            else:
                self.spine_frames = max(0, self.spine_frames - 1)

            if forearm_tilt >= FOREARM_MAX_TILT:
                self.forearm_frames += 1
                if self.forearm_frames >= DEBOUNCE_FOREARM:
                    self.forearm_path_correct = False
            else:
                self.forearm_frames = max(0, self.forearm_frames - 1)

            # Corroborated Free-Fall Monitor
            if self.state == "DESCENDING" and self.prev_elbow_angle is not None and self.prev_wrist_y is not None:
                drop_speed = elbow_angle - self.prev_elbow_angle
                wrist_drop_speed = (active_wrist.y - self.prev_wrist_y) / torso_len
                if drop_speed > ECCENTRIC_DROP_SPEED_MAX and wrist_drop_speed > MIN_DROP_DISP_RATIO:
                    self.drop_frames += 1
                    if self.drop_frames >= DEBOUNCE_DROP:
                        self.controlled_descent = False
                else:
                    self.drop_frames = max(0, self.drop_frames - 1)

        # ---------------------------------------------------------
        # 3. STATE MACHINE (STRICT EXTENDED START + REBOUND/STALL/RECOVERY)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_in_hinge:
                self.unlock_frames += 1
                self.locked_repull_frames = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = None
                    if elbow_angle < PULL_START_ELBOW_ANGLE:
                        self._start_new_pull(side_key, facing_sign, elbow_angle, active_wrist.y, landmarks)
                        started_this_frame = True
                        if self.post_rep_timer == 0:
                            self.current_feedback = "Drive elbows up past your torso..."
                    else:
                        self.state = "EXTENDED"
                        self._reset_rep_tracking()
                        if self.post_rep_timer == 0:
                            self.current_feedback = "Reset complete! Pull bar toward your lower chest/belly."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor_elbow is not None and is_side:
                    self.locked_bent_anchor_elbow = min(self.locked_bent_anchor_elbow, elbow_angle)
                    if (
                        (self.locked_bent_anchor_elbow - elbow_angle) >= LOCKED_BENT_REPULL_DELTA
                        and elbow_angle < PULL_START_ELBOW_ANGLE
                    ):
                        self.locked_repull_frames += 1
                        if self.locked_repull_frames >= DEBOUNCE_LOCKED_REPULL:
                            self.locked_bent_anchor_elbow = None
                            self.locked_repull_frames = 0
                            self._start_new_pull(side_key, facing_sign, elbow_angle, active_wrist.y, landmarks)
                            started_this_frame = True
                    else:
                        self.locked_repull_frames = max(0, self.locked_repull_frames - 1)

            if not started_this_frame:
                return {
                    "exercise": "Barbell Row",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": self.current_feedback,
                    "elbow_angle": round(elbow_angle, 1),
                    "knee_angle": round(raw_knee_angle, 1),
                    "hip_angle": round(torso_angle_horizontal, 1),
                    "shin_angle": round(shin_angle_horizontal, 1),
                    "thigh_angle": round(thigh_angle_horizontal, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        if self.state == "WAITING" and self.is_ready:
            self.state = "EXTENDED"
            if self.post_rep_timer == 0:
                self.current_feedback = "Pull bar toward your lower chest/belly!"

        elif self.state == "EXTENDED" and elbow_angle < PULL_START_ELBOW_ANGLE:
            self._start_new_pull(side_key, facing_sign, elbow_angle, active_wrist.y, landmarks)
            started_this_frame = True
            if self.post_rep_timer == 0:
                self.current_feedback = "Drive elbows up past your torso..."

        elif self.state == "ASCENDING" and not started_this_frame and (confirmed_low_elbow <= FULL_PULL_ELBOW_ANGLE or is_upper_arm_horizontal):
            self.pull_reached = True
            self.half_rep_frames = 0
            self.state = "TOP"
            if self.post_rep_timer == 0:
                self.current_feedback = "Full row depth hit! Lower under control."

        elif self.state == "TOP" and (elbow_angle - self.min_elbow_angle) >= PEAK_TO_RETURN_DELTA:
            self.state = "DESCENDING"
            self.descending_base_elbow = self.min_elbow_angle
            self.max_descending_elbow = elbow_angle
            self.stall_peak_elbow = elbow_angle
            self.stall_frames = 0
            self.rebound_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Control the bar down..."

        elif self.state == "ASCENDING" and not started_this_frame and not self.pull_reached:
            if (elbow_angle - self.min_elbow_angle) > EARLY_REVERSAL_DELTA:
                self.half_rep_frames += 1
                if self.half_rep_frames >= DEBOUNCE_HALF_REP:
                    self.state = "DESCENDING"
                    self.descending_base_elbow = self.min_elbow_angle
                    self.max_descending_elbow = elbow_angle
                    self.stall_peak_elbow = elbow_angle
                    self.stall_frames = 0
                    self.rebound_frames = 0
                    self.current_feedback = "Perform a full rep! Pull elbows up level with your torso."
            else:
                self.half_rep_frames = max(0, self.half_rep_frames - 1)

        elif self.state == "DESCENDING":
            self.max_descending_elbow = max(self.max_descending_elbow, elbow_angle)
            descended_enough = (self.max_descending_elbow - self.descending_base_elbow) >= RECOVERY_MIN_DESC_DELTA
            if not self.pull_reached and not descended_enough and (confirmed_low_elbow <= FULL_PULL_ELBOW_ANGLE or is_upper_arm_horizontal):
                self.pull_reached = True
                self.half_rep_frames = 0
                self.state = "TOP"
                self.stall_frames = 0
                self.rebound_frames = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full row depth hit! Lower under control."
            else:
                rebounding_up = (
                    (self.max_descending_elbow - self.descending_base_elbow) >= MIN_DESC_FOR_GUARD
                    and self.max_descending_elbow >= REBOUND_MIN_DESC_ELBOW
                    and (self.max_descending_elbow - elbow_angle) > REBOUND_DELTA_DEG
                )
                if rebounding_up:
                    self.rebound_frames += 1
                    if self.rebound_frames >= REBOUND_DEBOUNCE:
                        self.full_extension_bottom = False
                else:
                    self.rebound_frames = max(0, self.rebound_frames - 1)

                if (self.max_descending_elbow - self.descending_base_elbow) >= MIN_DESC_FOR_GUARD and elbow_angle < REP_COMPLETE_ELBOW_ANGLE:
                    if elbow_angle >= self.stall_peak_elbow + DESCENDING_STALL_PROGRESS_DEG:
                        self.stall_peak_elbow = elbow_angle
                        self.stall_frames = 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= DESCENDING_STALL_FRAMES:
                            self.full_extension_bottom = False
                else:
                    self.stall_frames = 0
                    self.stall_peak_elbow = elbow_angle

        # Record NTU-25 skeleton frame during active rep for full-rep ST-GCN evaluation
        if self.rep_started and not started_this_frame and self.state in ["DESCENDING", "TOP", "ASCENDING"]:
            if len(self.frame_buffer) < MAX_REP_FRAMES:
                self.frame_buffer.append(self._extract_body_keypoints(landmarks))

        if self.rep_started and not started_this_frame and self.state in ["DESCENDING", "ASCENDING"]:
            self.prev_elbow_angle = elbow_angle
            self.prev_wrist_y = active_wrist.y
        elif not started_this_frame:
            self.prev_elbow_angle = None
            self.prev_wrist_y = None
        else:
            self.prev_elbow_angle = elbow_angle
            self.prev_wrist_y = active_wrist.y

        # ---------------------------------------------------------
        # 4. REP COMPLETION & THREE-TIER EVALUATION
        # ---------------------------------------------------------
        if self.rep_started and not started_this_frame and elbow_angle >= REP_COMPLETE_ELBOW_ANGLE:
            self.complete_frames += 1
        else:
            self.complete_frames = 0

        rebounded_without_return = (not self.full_extension_bottom) and (self.rebound_frames >= REBOUND_DEBOUNCE)
        stalled_finish = (not self.full_extension_bottom) and (self.stall_frames >= DESCENDING_STALL_FRAMES)
        can_complete_phase = self.state in ["DESCENDING", "TOP", "ASCENDING"]

        if self.rep_started and not started_this_frame and can_complete_phase and (
            self.complete_frames >= DEBOUNCE_COMPLETE or rebounded_without_return or stalled_finish
        ):
            if (
                self.max_elbow_angle < PULL_START_ELBOW_ANGLE + 15.0
                and self.is_side_view
                and self.torso_angle_proper
                and self.full_extension_bottom
            ):
                self._reset_rep_tracking()
                self.state = "EXTENDED"
                return {
                    "exercise": "Barbell Row",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 100,
                    "feedback": self.current_feedback,
                    "elbow_angle": round(elbow_angle, 1),
                    "knee_angle": round(raw_knee_angle, 1),
                    "hip_angle": round(torso_angle_horizontal, 1),
                    "shin_angle": round(shin_angle_horizontal, 1),
                    "thigh_angle": round(thigh_angle_horizontal, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

            is_bad_rep = False
            reason_msg = self.current_feedback

            if not self.is_side_view:
                reason_msg = "Bad rep: Stay in side view! Stand sideways and hinge at hips to reset."
                is_bad_rep = True
            elif not self.knee_bend_proper:
                reason_msg = "Bad rep: Do not lock knees! Soften knees and return to start to reset."
                is_bad_rep = True
            elif not self.feet_aligned:
                reason_msg = "Bad rep: Align feet parallel! Return to start to reset."
                is_bad_rep = True
            elif not self.shin_angle_proper:
                reason_msg = "Bad rep: Keep shins near vertical! Return to start to reset."
                is_bad_rep = True
            elif not self.torso_angle_proper:
                reason_msg = "Bad rep: Keep torso hinged low! Return to start to reset."
                is_bad_rep = True
            elif not self.neutral_spine:
                reason_msg = "Bad rep: Back rounded! Keep spine flat and return to start to reset."
                is_bad_rep = True
            elif not self.forearm_path_correct:
                reason_msg = "Bad rep: Do not curl the bar! Drive elbows and return to start."
                is_bad_rep = True
            elif not self.controlled_descent:
                reason_msg = "Bad rep: Control the negative! Do not drop the bar."
                is_bad_rep = True
            elif not self.full_extension_bottom:
                reason_msg = "Bad rep: Incomplete extension! Lower bar back to extended position."
                is_bad_rep = True
            elif not self.pull_reached:
                reason_msg = "Bad rep: Incomplete row! Pull elbows level with torso to reset."
                is_bad_rep = True

            if not is_bad_rep and not self.ml_posture_maintained:
                reason_msg = "Bad rep: AI flagged poor spinal mechanics! Return to start."
                is_bad_rep = True

            rebound_data = (
                (side_key, facing_sign, elbow_angle, active_wrist.y, landmarks)
                if (rebounded_without_return and is_side and elbow_angle < PULL_START_ELBOW_ANGLE)
                else None
            )
            return self._finalize_rep(
                is_bad_rep,
                reason_msg,
                elbow_angle,
                raw_knee_angle,
                torso_angle_horizontal,
                shin_angle_horizontal,
                thigh_angle_horizontal,
                return_to_extended_direct=(self.complete_frames >= DEBOUNCE_COMPLETE and is_in_hinge),
                rebound_restart_data=rebound_data,
            )

        form_score = max(0, min(100, int(((150 - elbow_angle) / 60) * 100))) if self.state != "EXTENDED" else 100
        if not self.is_side_view: form_score -= 35
        if not self.knee_bend_proper: form_score -= 25
        if not self.feet_aligned: form_score -= 15
        if not self.shin_angle_proper: form_score -= 15
        if not self.torso_angle_proper: form_score -= 25
        if not self.neutral_spine: form_score -= 30
        if not self.forearm_path_correct: form_score -= 20
        if not self.controlled_descent: form_score -= 20
        if not self.ml_posture_maintained: form_score -= 25
        if not self.pull_reached and self.rep_started: form_score -= 25
        form_score = max(0, form_score)

        return {
            "exercise": "Barbell Row",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "elbow_angle": round(elbow_angle, 1),
            "knee_angle": round(raw_knee_angle, 1),
            "hip_angle": round(torso_angle_horizontal, 1),
            "shin_angle": round(shin_angle_horizontal, 1),
            "thigh_angle": round(thigh_angle_horizontal, 1),
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }