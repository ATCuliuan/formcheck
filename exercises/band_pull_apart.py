import os
import sys
import traceback
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# =====================================================================
# TRACKER TUNING CONFIGURATION (BAND PULL APART - FRONT VIEW + ST-GCN)
# =====================================================================

# 1. Setup & Starting Guard Parameters
SETUP_MIN_SHOULDER_SPAN_RATIO = 0.100 # Must face camera directly (shoulder X-span / torso height >= 0.55; side view < 0.55 flags fault)
SETUP_MAX_WRIST_RATIO = 1.20         # Hands must start narrow (< 1.2x shoulder width)
SETUP_MAX_WRIST_Y_DIFF = 0.08        # Maximum vertical height difference between wrists at setup
SETUP_WRIST_HIP_MARGIN = 0.06        # Hands must stay comfortably above waistline
SETUP_WRIST_SHOULDER_MARGIN = 0.16   # Hands must stay below shoulders at chest level
SETUP_MIN_READY_FRAMES = 6           # Frames held in setup to transition to READY
UNLOCK_RESET_FRAMES = 15             # Frames held steadily in setup to clear LOCKED_FAULT (~0.5s)
EAR_VISIBILITY_THRESHOLD = 0.35      # Only check neck/shrug when ear visibility is >= threshold
MIN_LANDMARK_VISIBILITY = 0.35       # Minimum active upper-body landmark visibility before counting out-of-view frames
OUT_OF_VIEW_RESET_FRAMES = 15        # Frames out of view before full state reset (survives brief blinks)
REST_EXIT_FRAMES = 14                # Frames out of setup while resting before returning to WAITING
BASELINE_EXPONENTIAL_ALPHA = 0.85    # Moving average weight for neck baseline
BASELINE_NEW_SAMPLE_WEIGHT = 0.15    # Sample update weight for neck baseline

# 2. Strict Kinematic & Form Thresholds
MIN_ELBOW_ANGLE_THRESHOLD = 125.0    # Elbow angle threshold (below this = bent elbow cheat)
SHRUG_NECK_DROP_RATIO = 0.85         # Neck ratio drop limit before flagging shrug
ARM_HEIGHT_TOLERANCE = 0.10          # Strict vertical corridor around chest/shoulder height
MAX_PULL_WRIST_Y_DIFF = 0.10         # Max vertical difference between hands during the pull (strict horizontal path)
MIN_SHOULDER_WIDTH = 0.25            # Fallback minimum shoulder width in normalized units
DEFAULT_TORSO_HEIGHT = 0.40          # Fallback torso height

# 3. Pull Depth, Half-Rep & Return / Completion Thresholds
PULL_START_RATIO = 1.30              # Must expand past this to enter PULLING state
FULL_ROM_PULL_RATIO = 1.70           # Must expand past this for rep completion credit
RETURN_START_RATIO = 1.45            # Moving inward below this transitions to RETURNING
EARLY_RETURN_DELTA = 0.15            # Inward drift allowed before full pull flags incomplete rep
MIN_VALID_REP_PULL_RATIO = 1.38      # Minimum pull ratio to count as a real rep attempt
REBOUND_MIN_PEAK_RATIO = 1.45        # Minimum peak ratio for partial-return rebound guard
REBOUND_DELTA_RATIO = 0.14           # Outward rebound delta during return phase
STALL_FRAMES_LIMIT = 24              # Frames stalled during incomplete return before flagging
STALL_PROGRESS_RATIO = 0.04          # Inward progress required to reset return stall counter
RECOVERY_MIN_RETURN_DELTA = 0.08     # Minimum return progress before evaluating rebound/stall

# 4. Debounce Frame Thresholds
DEBOUNCE_PROFILE = 2                 # Fast trigger when rotating into side view (must stay front view)
DEBOUNCE_ELBOW_BEND = 4              # Frames before flagging bent elbows
DEBOUNCE_SHRUG = 3                   # Frames before flagging shrugging
DEBOUNCE_HEIGHT_FAULT = 5            # Frames before flagging hands too high/low
DEBOUNCE_TILT_FAULT = 5              # Frames before flagging uneven/tilted hands
EARLY_RETURN_DEBOUNCE = 3            # Consecutive frames confirming early inward reversal
DEBOUNCE_COMPLETE = 2                # Consecutive frames in starting position to finish rep
REBOUND_DEBOUNCE = 3                 # Consecutive frames confirming partial rebound

# 5. Full-Rep ST-GCN Settings (Matches upper_body_exercises mask & normalization)
# ST-GCN already ends in Dense(2, activation="softmax") - read probabilities directly (no double softmax)
ML_FAULT_CONFIDENCE_THRESHOLD = 0.82
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
MAX_REP_FRAMES = 600
BAND_PULL_APART_MASKED_JOINTS = (0, 12, 13, 14, 15, 16, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40

# =====================================================================


class BandPullTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = 0
        self.bad_reps = 0
        self.half_reps = 0

        self.rep_started = False
        self.pull_reached = False
        self.max_wrist_dist = 0.0
        self.max_pull_ratio = 0.0
        self.prev_pull_ratio = None
        self.min_elbow_seen = 180.0
        self.min_return_ratio = 999.0
        self.return_base_ratio = 0.0
        self.stall_trough_ratio = 999.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.incomplete_return_flag = False
        self.early_return_frames = 0
        self.complete_frames = 0

        # Tripwires (FRONTAL VIEW)
        self.is_front_view = True
        self.arms_straight = True
        self.shoulders_shrugged = False
        self.arm_height_valid = True
        self.hands_horizontal = True
        self.ml_posture_maintained = True

        # Advisory / Reminder Flags & Baselines
        self.mild_shrug_reminder = False
        self.mild_elbow_reminder = False
        self.baseline_neck_ratio = None

        # Last ST-GCN rep evaluation telemetry
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None

        # Debounce & Lifecycle counters
        self.profile_frames = 0
        self.elbow_bend_frames = 0
        self.shrug_frames = 0
        self.height_fault_frames = 0
        self.tilt_fault_frames = 0
        self.out_of_view_frames = 0
        self.rest_exit_frames = 0
        self.post_rep_timer = 0
        self.is_ready = False
        self.ready_frames = 0
        self.unlock_frames = 0

        self.current_feedback = "Face camera and bring hands together in front of your chest"
        self.mp_pose = mp.solutions.pose

        # Full-rep NTU-25 skeleton collector (resampled to 30 frames at rep completion)
        self.sequence_length = SEQUENCE_LENGTH
        self.frame_buffer = []

        # Load TFLite model
        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_band_pull_aparts.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(
                    f"[BAND PULL APART ST-GCN] Loaded {model_path} | "
                    f"input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}",
                    flush=True,
                )
            except Exception as exc:
                self._log_error("__init__", exc)
                self.interpreter = None
        else:
            print(f"[BAND PULL APART ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _log_error(self, func_name, exc):
        _, _, tb = sys.exc_info()
        frames = traceback.extract_tb(tb) if tb else []
        deepest = frames[-1] if frames else None
        line_no = deepest.lineno if deepest else -1
        src_line = deepest.line if deepest else ""
        print(
            f"[BAND PULL APART ERROR] {func_name} line={line_no} ({type(exc).__name__}): {exc} | code: {src_line}",
            flush=True,
        )

    def _extract_body_keypoints(self, landmarks):
        """Maps MediaPipe 33 landmarks into a (25, 3) float32 NTU RGB+D skeleton array."""
        ntu = np.zeros((25, 3), dtype=np.float32)

        def xyz(idx):
            lm = landmarks[idx]
            return np.array([lm.x, lm.y, lm.z], dtype=np.float32)

        ntu[3] = xyz(0)
        ntu[4] = xyz(11)
        ntu[5] = xyz(13)
        ntu[6] = xyz(15)
        ntu[7] = xyz(19)
        ntu[8] = xyz(12)
        ntu[9] = xyz(14)
        ntu[10] = xyz(16)
        ntu[11] = xyz(20)
        ntu[12] = xyz(23)
        ntu[13] = xyz(25)
        ntu[14] = xyz(27)
        ntu[15] = xyz(31)
        ntu[16] = xyz(24)
        ntu[17] = xyz(26)
        ntu[18] = xyz(28)
        ntu[19] = xyz(32)

        ntu[0] = (ntu[12] + ntu[16]) / 2.0
        ntu[2] = (ntu[4] + ntu[8]) / 2.0
        ntu[1] = (ntu[0] + ntu[2]) / 2.0
        ntu[20] = ntu[2]

        ntu[21] = xyz(17)
        ntu[22] = xyz(21)
        ntu[23] = xyz(18)
        ntu[24] = xyz(22)
        return ntu

    def _prepare_stgcn_sequence(self, rep_frames):
        """Resamples rep to 30 frames (nearest index), applies upper_body mask, and normalizes."""
        n = len(rep_frames)
        indices = np.linspace(0, n - 1, self.sequence_length, dtype=int)
        seq = np.array([rep_frames[i] for i in indices], dtype=np.float32)

        for j in BAND_PULL_APART_MASKED_JOINTS:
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
                f"[BAND PULL APART ST-GCN] Shape mismatch: expected={tuple(expected_shape)} actual={tuple(tensor.shape)}",
                flush=True,
            )
        return tensor

    def _evaluate_rep_with_stgcn(self, rep_num):
        """Runs ST-GCN once at rep completion using direct softmax output probabilities."""
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None
        frame_count = len(self.frame_buffer)

        if self.interpreter is None or frame_count < MIN_STGCN_REP_FRAMES:
            print(f"[BAND PULL APART ST-GCN] stgcn=skipped(<{MIN_STGCN_REP_FRAMES} frames)", flush=True)
            return None, None

        try:
            tensor_input = self._prepare_stgcn_sequence(self.frame_buffer)
            self.interpreter.set_tensor(self.input_details[0]["index"], tensor_input)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
            print(f"[DEBUG ST-GCN] out_shape={self.output_details[0]['shape']} out_dtype={self.output_details[0]['dtype']} output_data={output_data}", flush=True)

            if len(output_data) < 2 or not (np.isfinite(output_data[0]) and np.isfinite(output_data[1])):
                print("[BAND PULL APART ST-GCN] stgcn=ERROR", flush=True)
                return None, None

            p_bad = float(output_data[0])
            p_good = float(output_data[1])
            self.last_ml_bad_prob = p_bad
            self.last_ml_good_prob = p_good

            if p_bad >= ML_FAULT_CONFIDENCE_THRESHOLD:
                self.ml_posture_maintained = False
                print(
                    f"[BAND PULL APART ST-GCN] Flagged BAD FORM on full rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[BAND PULL APART ST-GCN] Approved rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            return p_bad, p_good
        except Exception as exc:
            self._log_error("_evaluate_rep_with_stgcn", exc)
            print("[BAND PULL APART ST-GCN] stgcn=ERROR", flush=True)
            return None, None

    def _reset_rep_tracking(self):
        self.rep_started = False
        self.pull_reached = False
        self.max_wrist_dist = 0.0
        self.max_pull_ratio = 0.0
        self.prev_pull_ratio = None
        self.min_elbow_seen = 180.0
        self.min_return_ratio = 999.0
        self.return_base_ratio = 0.0
        self.stall_trough_ratio = 999.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.incomplete_return_flag = False
        self.early_return_frames = 0
        self.complete_frames = 0

        self.is_front_view = True
        self.arms_straight = True
        self.shoulders_shrugged = False
        self.arm_height_valid = True
        self.hands_horizontal = True
        self.ml_posture_maintained = True

        self.mild_shrug_reminder = False
        self.mild_elbow_reminder = False

        self.profile_frames = 0
        self.elbow_bend_frames = 0
        self.shrug_frames = 0
        self.height_fault_frames = 0
        self.tilt_fault_frames = 0

        self.frame_buffer = []

    def _start_new_pull(self, pull_ratio, wrist_distance, landmarks):
        """Cleanly initializes a new PULLING rep strictly from RESTING or LOCKED_FAULT."""
        self._reset_rep_tracking()
        self.state = "PULLING"
        self.rep_started = True
        self.max_wrist_dist = wrist_distance
        self.max_pull_ratio = pull_ratio
        self.prev_pull_ratio = pull_ratio
        if len(self.frame_buffer) < MAX_REP_FRAMES:
            self.frame_buffer.append(self._extract_body_keypoints(landmarks))

    def _finalize_rep(
        self,
        is_bad_rep,
        reason_msg,
        min_elbow_angle,
        shoulder_width,
        return_to_resting_direct=False,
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
            reason_msg = "Bad rep: Poor posture flagged by AI! Return to start to reset."

        max_pull_ratio = (self.max_wrist_dist / shoulder_width) if shoulder_width else self.max_pull_ratio

        if is_bad_rep:
            self.bad_reps += 1
            self.current_feedback = reason_msg
            print(
                f"[BAND PULL APART REP #{rep_num} -> BAD REP] reason={self.current_feedback} | "
                f"{ml_str} | max_pull_ratio={max_pull_ratio:.2f}, min_elbow={self.min_elbow_seen:.1f}",
                flush=True,
            )
            if rebound_restart_data is not None:
                restart_ratio, restart_wrist_dist, restart_landmarks = rebound_restart_data
                self._start_new_pull(restart_ratio, restart_wrist_dist, restart_landmarks)
                self.unlock_frames = 0
            else:
                self._reset_rep_tracking()
                if force_waiting:
                    self.state = "WAITING"
                    self.is_ready = False
                    self.ready_frames = 0
                elif return_to_resting_direct:
                    self.state = "RESTING"
                    self.unlock_frames = 0
                else:
                    self.state = "LOCKED_FAULT"
                    self.unlock_frames = 0
        else:
            self.good_reps += 1
            if self.mild_shrug_reminder:
                self.current_feedback = "Good rep! Reminder: Keep shoulders relaxed away from ears."
            elif self.mild_elbow_reminder:
                self.current_feedback = "Good rep! Reminder: Keep elbows extended through the pull."
            else:
                self.current_feedback = "Excellent rep! Perfect form."
            print(
                f"[BAND PULL APART REP #{rep_num} -> GOOD REP] reason={self.current_feedback} | "
                f"{ml_str} | max_pull_ratio={max_pull_ratio:.2f}, min_elbow={self.min_elbow_seen:.1f}",
                flush=True,
            )
            self.state = "RESTING"
            self._reset_rep_tracking()

        self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
        total_reps = self.good_reps + self.bad_reps + self.half_reps
        form_score = 100 if self.state == "RESTING" else 0
        return {
            "exercise": "Band Pull Apart",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "knee_angle": round(min_elbow_angle, 1),
            "hip_angle": 0.0,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        try:
            return self._process_frame_inner(landmarks)
        except Exception as exc:
            self._log_error("process_frame", exc)
            total_reps = self.good_reps + self.bad_reps + self.half_reps
            form_score = 100 if self.state == "RESTING" else 0
            return {
                "exercise": "Band Pull Apart",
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
            self.prev_pull_ratio = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self.max_pull_ratio >= MIN_VALID_REP_PULL_RATIO:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Moved out of view mid-rep! Return to start to reset.",
                        0.0,
                        MIN_SHOULDER_WIDTH,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.ready_frames = 0
            form_score = 100 if self.state == "RESTING" else 0
            return {
                "exercise": "Band Pull Apart",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Face camera and bring hands together in front of your chest",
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
        l_ear = landmarks[self.mp_pose.PoseLandmark.LEFT_EAR.value]
        r_ear = landmarks[self.mp_pose.PoseLandmark.RIGHT_EAR.value]

        # Active upper-body joints (mask excludes hip/leg indices 0, 12-19)
        active_vis = [
            l_shoulder.visibility, r_shoulder.visibility,
            l_elbow.visibility, r_elbow.visibility,
            l_wrist.visibility, r_wrist.visibility,
        ]
        if min(active_vis) < MIN_LANDMARK_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_pull_ratio = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self.max_pull_ratio >= MIN_VALID_REP_PULL_RATIO:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Left camera view mid-rep! Return to start to reset.",
                        0.0,
                        MIN_SHOULDER_WIDTH,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.ready_frames = 0
            form_score = 100 if self.state == "RESTING" else 0
            return {
                "exercise": "Band Pull Apart",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Face camera and bring hands together in front of your chest",
                "knee_angle": 0.0,
                "hip_angle": 0.0,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        self.out_of_view_frames = 0

        # Elbow straightness
        l_elbow_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
        r_elbow_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)
        min_elbow_angle = min(l_elbow_angle, r_elbow_angle)

        wrist_distance = abs(l_wrist.x - r_wrist.x)
        raw_shoulder_span = abs(l_shoulder.x - r_shoulder.x)
        shoulder_width = max(raw_shoulder_span, MIN_SHOULDER_WIDTH)

        avg_shoulder_y = (l_shoulder.y + r_shoulder.y) / 2.0
        avg_hip_y = (l_hip.y + r_hip.y) / 2.0
        avg_wrist_y = (l_wrist.y + r_wrist.y) / 2.0

        # Torso-normalized neck metric (guarded by ear visibility >= 0.35)
        torso_height = abs(avg_shoulder_y - avg_hip_y)
        if torso_height == 0:
            torso_height = DEFAULT_TORSO_HEIGHT

        ear_vis_ok = (l_ear.visibility >= EAR_VISIBILITY_THRESHOLD) and (r_ear.visibility >= EAR_VISIBILITY_THRESHOLD)
        if ear_vis_ok:
            ear_shoulder_dist = (abs(l_ear.y - l_shoulder.y) + abs(r_ear.y - r_shoulder.y)) / 2.0
            neck_ratio = ear_shoulder_dist / torso_height
        else:
            neck_ratio = None

        # Strict Front View Check (rejects side-view posture)
        is_front = (raw_shoulder_span / torso_height) >= SETUP_MIN_SHOULDER_SPAN_RATIO
        pull_ratio = wrist_distance / shoulder_width

        # ---------------------------------------------------------
        # 1. SETUP GUARD
        # ---------------------------------------------------------
        hands_inside_body = wrist_distance < (shoulder_width * SETUP_MAX_WRIST_RATIO)
        hands_aligned = abs(l_wrist.y - r_wrist.y) < SETUP_MAX_WRIST_Y_DIFF
        hands_at_chest_level = (
            (avg_wrist_y < (avg_hip_y - SETUP_WRIST_HIP_MARGIN))
            and (avg_wrist_y > (avg_shoulder_y - SETUP_WRIST_SHOULDER_MARGIN))
        )
        setup_valid = is_front and hands_inside_body and hands_aligned and hands_at_chest_level

        if setup_valid:
            self.ready_frames += 1
            self.rest_exit_frames = 0
            if neck_ratio is not None:
                if self.baseline_neck_ratio is None:
                    self.baseline_neck_ratio = neck_ratio
                elif self.ready_frames < 10:
                    self.baseline_neck_ratio = (
                        BASELINE_EXPONENTIAL_ALPHA * self.baseline_neck_ratio
                        + BASELINE_NEW_SAMPLE_WEIGHT * neck_ratio
                    )
        else:
            self.ready_frames = max(0, self.ready_frames - 1)

        if self.ready_frames > SETUP_MIN_READY_FRAMES:
            self.is_ready = True

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer = []
            feedback_msg = (
                "Face the camera directly (front view)"
                if not is_front
                else "Hold hands together in front of your chest"
            )
            return {
                "exercise": "Band Pull Apart",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": 0,
                "feedback": feedback_msg,
                "knee_angle": round(min_elbow_angle, 1),
                "hip_angle": 0.0,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        if self.state == "RESTING" and not setup_valid:
            self.rest_exit_frames += 1
            if self.rest_exit_frames >= REST_EXIT_FRAMES:
                self.state = "WAITING"
                self.is_ready = False
                self.ready_frames = 0
                self.rest_exit_frames = 0
                self._reset_rep_tracking()
                return {
                    "exercise": "Band Pull Apart",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": "Face camera and bring hands together in front of your chest",
                    "knee_angle": round(min_elbow_angle, 1),
                    "hip_angle": 0.0,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        # ---------------------------------------------------------
        # 2. KINEMATIC TRIPWIRES & ADVISORY REMINDERS
        # ---------------------------------------------------------
        confirmed_peak_ratio = (
            min(pull_ratio, self.prev_pull_ratio)
            if (self.rep_started and self.prev_pull_ratio is not None)
            else pull_ratio
        )

        if self.state in ["PULLING", "TOP", "RETURNING"]:
            if min_elbow_angle < (MIN_ELBOW_ANGLE_THRESHOLD + 8.0):
                self.mild_elbow_reminder = True
            if neck_ratio is not None and self.baseline_neck_ratio is not None and neck_ratio < (self.baseline_neck_ratio * 0.92):
                self.mild_shrug_reminder = True

            # 0. Strict Front View Check (Flags side view rotation as bad rep)
            if not is_front:
                self.profile_frames += 1
                if self.profile_frames >= DEBOUNCE_PROFILE:
                    if self.is_front_view:
                        print(
                            f"[BAND PULL APART FAULT] Lost front view: shoulder_span_ratio={(raw_shoulder_span / torso_height):.2f} "
                            f"(min={SETUP_MIN_SHOULDER_SPAN_RATIO})",
                            flush=True,
                        )
                    self.is_front_view = False
            else:
                self.profile_frames = max(0, self.profile_frames - 1)

            # A. Elbow Bend Check
            if min_elbow_angle < MIN_ELBOW_ANGLE_THRESHOLD:
                self.elbow_bend_frames += 1
                if self.elbow_bend_frames >= DEBOUNCE_ELBOW_BEND:
                    if self.arms_straight:
                        print(
                            f"[BAND PULL APART FAULT] Bent elbow: min_elbow_angle={min_elbow_angle:.1f} "
                            f"(min={MIN_ELBOW_ANGLE_THRESHOLD})",
                            flush=True,
                        )
                    self.arms_straight = False
            else:
                self.elbow_bend_frames = max(0, self.elbow_bend_frames - 1)

            # B. Responsive Shrug Check
            if neck_ratio is not None and self.baseline_neck_ratio and neck_ratio < (self.baseline_neck_ratio * SHRUG_NECK_DROP_RATIO):
                self.shrug_frames += 1
                if self.shrug_frames >= DEBOUNCE_SHRUG:
                    if not self.shoulders_shrugged:
                        print(
                            f"[BAND PULL APART FAULT] Shoulders shrugged: neck_ratio={neck_ratio:.2f} "
                            f"(min={(self.baseline_neck_ratio * SHRUG_NECK_DROP_RATIO):.2f})",
                            flush=True,
                        )
                    self.shoulders_shrugged = True
            else:
                self.shrug_frames = max(0, self.shrug_frames - 1)

            # C. Arm Height Corridor (Elevation)
            too_low = avg_wrist_y > (avg_shoulder_y + ARM_HEIGHT_TOLERANCE)
            too_high = avg_wrist_y < (avg_shoulder_y - ARM_HEIGHT_TOLERANCE)

            if too_low or too_high:
                self.height_fault_frames += 1
                if self.height_fault_frames >= DEBOUNCE_HEIGHT_FAULT:
                    if self.arm_height_valid:
                        print(
                            f"[BAND PULL APART FAULT] Arm height out of corridor: avg_wrist_y={avg_wrist_y:.2f}, "
                            f"avg_shoulder_y={avg_shoulder_y:.2f} (tol={ARM_HEIGHT_TOLERANCE})",
                            flush=True,
                        )
                    self.arm_height_valid = False
                    if too_low:
                        self.current_feedback = "Hands too low! Raise arms higher"
                    else:
                        self.current_feedback = "Hands too high! Lower hands slightly"
            else:
                self.height_fault_frames = max(0, self.height_fault_frames - 1)

            # D. Hand Horizontal Plane Check (Tilt)
            wrist_y_gap = abs(l_wrist.y - r_wrist.y)
            if wrist_y_gap > MAX_PULL_WRIST_Y_DIFF:
                self.tilt_fault_frames += 1
                if self.tilt_fault_frames >= DEBOUNCE_TILT_FAULT:
                    if self.hands_horizontal:
                        print(
                            f"[BAND PULL APART FAULT] Hands not horizontal: wrist_y_gap={wrist_y_gap:.2f} "
                            f"(max={MAX_PULL_WRIST_Y_DIFF})",
                            flush=True,
                        )
                    self.hands_horizontal = False
            else:
                self.tilt_fault_frames = max(0, self.tilt_fault_frames - 1)

            self.max_wrist_dist = max(self.max_wrist_dist, wrist_distance)
            self.max_pull_ratio = max(self.max_pull_ratio, confirmed_peak_ratio)
            self.min_elbow_seen = min(self.min_elbow_seen, min_elbow_angle)

        # ---------------------------------------------------------
        # 3. STATE MACHINE (STRICT RESTING START + REBOUND/STALL/RECOVERY)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if setup_valid:
                self.unlock_frames += 1
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.unlock_frames = 0
                    if pull_ratio > PULL_START_RATIO:
                        self._start_new_pull(pull_ratio, wrist_distance, landmarks)
                        started_this_frame = True
                        if self.post_rep_timer == 0:
                            self.current_feedback = "Pull wide, keep arms extended..."
                    else:
                        self.state = "RESTING"
                        self._reset_rep_tracking()
                        if self.post_rep_timer == 0:
                            self.current_feedback = "Reset complete! Pull band apart outward."
            else:
                self.unlock_frames = 0

            if not started_this_frame:
                return {
                    "exercise": "Band Pull Apart",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": self.current_feedback,
                    "knee_angle": round(min_elbow_angle, 1),
                    "hip_angle": 0.0,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        if self.state == "WAITING" and self.is_ready:
            self.state = "RESTING"
            if self.post_rep_timer == 0:
                self.current_feedback = "Pull band apart outward!"

        # Pull initiated strictly from RESTING via _start_new_pull
        elif self.state == "RESTING" and wrist_distance > (shoulder_width * PULL_START_RATIO):
            self._start_new_pull(pull_ratio, wrist_distance, landmarks)
            started_this_frame = True
            if self.arm_height_valid and self.hands_horizontal and self.post_rep_timer == 0:
                self.current_feedback = "Pull wide, keep arms extended..."

        # Full ROM: Extension reached
        elif self.state == "PULLING" and not started_this_frame and wrist_distance >= (shoulder_width * FULL_ROM_PULL_RATIO):
            self.pull_reached = True
            self.state = "TOP"
            self.early_return_frames = 0
            if self.arm_height_valid and self.hands_horizontal and self.post_rep_timer == 0:
                self.current_feedback = "Squeeze upper back! Return under control."

        # Returning to starting position
        elif self.state == "TOP" and wrist_distance < (shoulder_width * RETURN_START_RATIO):
            self.state = "RETURNING"
            self.return_base_ratio = self.max_pull_ratio
            self.min_return_ratio = pull_ratio
            self.stall_trough_ratio = pull_ratio
            self.stall_frames = 0
            self.rebound_frames = 0
            if self.arm_height_valid and self.hands_horizontal and self.post_rep_timer == 0:
                self.current_feedback = "Control the band back to center..."

        # Incomplete rep: Early reversal
        elif self.state == "PULLING" and not started_this_frame and not self.pull_reached and (self.max_wrist_dist - wrist_distance) > (shoulder_width * EARLY_RETURN_DELTA):
            self.early_return_frames += 1
            if self.early_return_frames >= EARLY_RETURN_DEBOUNCE:
                self.state = "RETURNING"
                self.return_base_ratio = self.max_pull_ratio
                self.min_return_ratio = pull_ratio
                self.stall_trough_ratio = pull_ratio
                self.stall_frames = 0
                self.rebound_frames = 0
                if self.arm_height_valid and self.hands_horizontal and self.post_rep_timer == 0:
                    self.current_feedback = "Perform a full rep! Pull wide until band touches chest."
        else:
            self.early_return_frames = max(0, self.early_return_frames - 1)

        if self.state == "RETURNING":
            confirmed_low_ratio = (
                min(pull_ratio, self.prev_pull_ratio)
                if self.prev_pull_ratio is not None else pull_ratio
            )
            self.min_return_ratio = min(self.min_return_ratio, confirmed_low_ratio)
            returned_enough = (self.return_base_ratio - self.min_return_ratio) >= RECOVERY_MIN_RETURN_DELTA

            # Fatigue recovery back to TOP on brief hesitation before meaningful return
            if not self.pull_reached and not returned_enough and wrist_distance >= (shoulder_width * FULL_ROM_PULL_RATIO):
                self.pull_reached = True
                self.state = "TOP"
                self.rebound_frames = 0
                self.stall_frames = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Squeeze upper back! Return under control."
            else:
                # Partial rebound outward before returning to center
                rebounding_out = (
                    returned_enough
                    and self.min_return_ratio >= (SETUP_MAX_WRIST_RATIO * 0.90)
                    and (pull_ratio - self.min_return_ratio) > REBOUND_DELTA_RATIO
                )
                if rebounding_out:
                    self.rebound_frames += 1
                    if self.rebound_frames >= REBOUND_DEBOUNCE:
                        self.incomplete_return_flag = True
                else:
                    self.rebound_frames = max(0, self.rebound_frames - 1)

                # Bent/partial-return stall
                if returned_enough and not (hands_inside_body and hands_aligned):
                    if pull_ratio <= (self.stall_trough_ratio - STALL_PROGRESS_RATIO):
                        self.stall_trough_ratio = pull_ratio
                        self.stall_frames = 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= STALL_FRAMES_LIMIT:
                            self.incomplete_return_flag = True
                else:
                    self.stall_frames = 0
                    self.stall_trough_ratio = pull_ratio

        # Record NTU-25 skeleton frame during active rep for full-rep ST-GCN evaluation
        if self.rep_started and not started_this_frame and self.state in ["PULLING", "TOP", "RETURNING"]:
            if len(self.frame_buffer) < MAX_REP_FRAMES:
                self.frame_buffer.append(self._extract_body_keypoints(landmarks))

        self.prev_pull_ratio = pull_ratio

        # ---------------------------------------------------------
        # 4. REP COMPLETION & THREE-TIER EVALUATION
        # ---------------------------------------------------------
        returned_to_start = hands_inside_body and hands_aligned
        if self.rep_started and not started_this_frame and returned_to_start:
            self.complete_frames += 1
        else:
            self.complete_frames = 0

        rebounded_without_return = self.incomplete_return_flag and (self.rebound_frames >= REBOUND_DEBOUNCE)
        stalled_finish = self.incomplete_return_flag and (
            rebounded_without_return or self.stall_frames >= STALL_FRAMES_LIMIT
        )
        can_complete_phase = self.state in ["RETURNING", "TOP", "PULLING"]

        if self.rep_started and not started_this_frame and can_complete_phase and (self.complete_frames >= DEBOUNCE_COMPLETE or stalled_finish):
            if (
                self.max_pull_ratio < MIN_VALID_REP_PULL_RATIO
                and not self.pull_reached
                and self.is_front_view
                and self.arms_straight
                and not self.incomplete_return_flag
            ):
                self._reset_rep_tracking()
                self.state = "RESTING"
                total_reps = self.good_reps + self.bad_reps + self.half_reps
                return {
                    "exercise": "Band Pull Apart",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 100,
                    "feedback": self.current_feedback,
                    "knee_angle": round(min_elbow_angle, 1),
                    "hip_angle": 0.0,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

            is_bad_rep = False
            reason_msg = self.current_feedback

            # Tier 1: Identity & ROM
            if not self.is_front_view:
                reason_msg = "Bad rep: Face the camera directly! Do not turn sideways. Return to start to reset."
                is_bad_rep = True
            elif not self.arm_height_valid:
                reason_msg = "Bad rep: Keep arms level with chest! Bring hands to start to reset."
                is_bad_rep = True
            elif not self.hands_horizontal:
                reason_msg = "Bad rep: Keep hands level! Do not tilt or pull unevenly."
                is_bad_rep = True
            elif not self.arms_straight:
                reason_msg = "Bad rep: Elbows bent! Keep arms extended. Bring hands to start to reset."
                is_bad_rep = True
            elif self.shoulders_shrugged:
                reason_msg = "Bad rep: Shoulders shrugged! Relax traps and return to start."
                is_bad_rep = True
            elif self.incomplete_return_flag:
                reason_msg = "Bad rep: Incomplete return! Bring hands all the way back to center."
                is_bad_rep = True
            elif not self.pull_reached:
                reason_msg = "Bad rep: Incomplete pull! Return to start to reset."
                is_bad_rep = True

            if not is_bad_rep and not self.ml_posture_maintained:
                reason_msg = "Bad rep: Poor posture flagged by AI! Return to start to reset."
                is_bad_rep = True

            rebound_data = (
                (pull_ratio, wrist_distance, landmarks)
                if (rebounded_without_return and is_front and pull_ratio > PULL_START_RATIO)
                else None
            )
            clean_setup_return = setup_valid and self.is_front_view and self.arms_straight and not self.shoulders_shrugged
            return self._finalize_rep(
                is_bad_rep,
                reason_msg,
                min_elbow_angle,
                shoulder_width,
                return_to_resting_direct=clean_setup_return,
                rebound_restart_data=rebound_data,
            )

        # Dynamic Scoring (100% when RESTING; pull extension score otherwise)
        total_reps = self.good_reps + self.bad_reps + self.half_reps
        if self.state == "RESTING":
            form_score = 100
        else:
            form_score = max(0, min(100, int(100 - abs(pull_ratio - FULL_ROM_PULL_RATIO) * 40)))
        if not self.is_front_view: form_score -= 35
        if not self.arm_height_valid: form_score -= 25
        if not self.hands_horizontal: form_score -= 20
        if not self.pull_reached: form_score -= 25
        if not self.arms_straight: form_score -= 30
        if self.shoulders_shrugged: form_score -= 30
        if not self.ml_posture_maintained: form_score -= 20
        form_score = max(0, form_score)

        return {
            "exercise": "Band Pull Apart",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "knee_angle": round(min_elbow_angle, 1),
            "hip_angle": 0.0,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }