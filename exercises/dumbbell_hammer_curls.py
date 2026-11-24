import os
import sys
import traceback
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# =====================================================================
# TRACKER TUNING CONFIGURATION (DUMBBELL HAMMER CURLS - SIDE VIEW)
# =====================================================================

# 1. Setup & Starting Guard Parameters
SETUP_ELBOW_MIN_ANGLE = 130.0       # Arm must hang extended down (> 130°)
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.20 # Strict side profile ratio limit (shoulder X-span / torso height)
SETUP_MIN_READY_FRAMES = 6          # Consecutive frames hanging arm to become READY
UNLOCK_RESET_FRAMES = 15            # Consecutive frames with arm hanging to clear LOCKED_FAULT (~0.5s)
MIN_VISIBILITY_THRESHOLD = 1.8      # Cumulative visibility score across key profile joints
MIN_LANDMARK_VISIBILITY = 0.35      # Minimum active landmark visibility before counting out-of-view
OUT_OF_VIEW_RESET_FRAMES = 15       # Frames out of view before full state reset (survives brief blinks)
REST_EXIT_FRAMES = 15               # Frames turned away while resting to cleanly exit to WAITING
BASELINE_EXPONENTIAL_ALPHA = 0.85   # Weight for baseline exponential moving average
BASELINE_NEW_SAMPLE_WEIGHT = 0.15   # Weight for new incoming baseline measurement

# 2. Strict Kinematic & Form Thresholds
MAX_UPPER_ARM_ANGLE = 15.0          # Angle between torso and upper arm before flagging elbow flare/swing
MIN_VERTICAL_DROP_RATIO = 0.30      # Vertical drop of elbow below shoulder / upper arm length
SHRUG_EAR_DROP_RATIO = 0.85         # Ratio of baseline ear-to-shoulder height before flagging shrug
MAX_TORSO_SWAY = 0.75               # Horizontal shoulder-hip displacement / upper arm length
KNEE_BOUNCE_MAX_DEFLECTION = 14.0   # Knee angle change threshold for momentum/leg drive warning
ECCENTRIC_DROP_SPEED_MAX = 30.0     # Angular descent speed (deg/frame) for fast negative warning
EARLY_REVERSAL_DELTA = 5.0          # Upward bounce in degrees while curling to catch premature reversal

# 3. Pull Depth, Half-Rep & Return / Completion Thresholds
FULL_CURL_PEAK_ANGLE = 75.0         # Maximum elbow angle required to credit a full contraction
HALF_CURL_THRESHOLD_ANGLE = 100.0   # If arm curls to <= 100° but misses 75°, it is flagged as half-rep failure
CURL_START_ELBOW_ANGLE = 125.0      # Moving below this angle transitions to CURLING
LOWERING_START_ELBOW_ANGLE = 80.0   # Moving above this angle transitions from TOP to LOWERING
REP_COMPLETE_ELBOW_ANGLE = 130.0    # Arm extension angle required to evaluate rep completion
MIN_VALID_REP_ELBOW_ANGLE = 116.0
MIN_DESCENT_FOR_PARTIAL_REP = 22.0
PARTIAL_BOTTOM_REBOUND_MIN_ANGLE = 88.0
PARTIAL_BOTTOM_REBOUND_DELTA = 15.0
PARTIAL_BOTTOM_REBOUND_RISE_MIN = 0.06
LOWERING_STALL_FRAMES = 26
LOWERING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_RECURL_DELTA = 14.0
RECOVERY_MIN_LOWERING_DELTA = 8.0

# 4. Debounce Frame Thresholds
DEBOUNCE_PROFILE = 2                # Fast trigger when rotating out of strict side view
DEBOUNCE_ELBOW_ELEVATION = 3        # Frames before flagging elbow forward swing/lift
DEBOUNCE_SHRUG = 3                  # Frames before flagging shoulder shrugging
DEBOUNCE_TORSO = 5                  # Frames before flagging torso lean-back / heave
DEBOUNCE_KNEE = 3                   # Frames before flagging knee momentum bounce
DEBOUNCE_DROP = 2                   # Frames before flagging fast/uncontrolled drop
DEBOUNCE_HALF_REP = 3
DEBOUNCE_ML_FAULT = 5
DEBOUNCE_COMPLETE = 2
REBOUND_DEBOUNCE = 3
DEBOUNCE_LOCKED_RECURL = 3

# 5. Full-Rep ST-GCN Settings (Matches plank_core_exercises mask & normalization)
# ST-GCN already ends in Dense(2, activation="softmax") - read probabilities directly (no double softmax)
ML_FAULT_CONFIDENCE_THRESHOLD = 0.82
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30                # ST-GCN temporal frame buffer size
MAX_REP_FRAMES = 600
DUMBBELL_HAMMER_CURLS_MASKED_JOINTS = (13, 14, 15, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40       # Feedback display duration post-rep

# =====================================================================


class DumbbellHammerCurlsTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = 0
        self.bad_reps = 0
        self.half_reps = 0

        self.rep_started = False
        self.peak_contraction_reached = False
        self.min_elbow_angle = 180.0
        self.max_lowering_elbow = 0.0
        self.max_lowering_wrist_y = 0.0
        self.stall_peak_elbow = 0.0
        self.stall_frames = 0
        self.reversal_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_extension_bottom = True
        self.active_side = None

        # Upper-Body Strict Tripwires (SIDE / SAGITTAL VIEW)
        self.is_side_view = True
        self.elbow_stayed_down = True
        self.shoulder_not_shrugged = True
        self.torso_stable = True
        self.ml_posture_maintained = True

        # Advisory / Warning Flags
        self.fast_descent_warning = False
        self.knee_bounce_warning = False

        self.baseline_ear_shoulder_dist = None
        self.baseline_shoulder_hip_dist = None
        self.baseline_knee_angle = None

        # Last ST-GCN rep evaluation telemetry
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None

        # Debounce & Lifecycle counters
        self.profile_frames = 0
        self.elevation_frames = 0
        self.shrug_frames = 0
        self.torso_frames = 0
        self.knee_frames = 0
        self.drop_frames = 0
        self.ml_fault_frames = 0
        self.out_of_view_frames = 0
        self.rest_exit_frames = 0

        self.prev_elbow_angle = None
        self.extended_frames = 0
        self.unlock_frames = 0
        self.locked_bent_anchor_elbow = None
        self.locked_recurl_frames = 0
        self.post_rep_timer = 0
        self.is_ready = False
        self.current_feedback = "Show body sideways, let arm hang"
        self.mp_pose = mp.solutions.pose

        # Full-rep NTU-25 skeleton collector (resampled to 30 frames at rep completion)
        self.sequence_length = SEQUENCE_LENGTH
        self.frame_buffer = []

        # Load TFLite model
        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_dumbbell_hammer_curls.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(
                    f"[HAMMER CURL ST-GCN] Loaded {model_path} | "
                    f"input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}",
                    flush=True,
                )
            except Exception as exc:
                self._log_error("__init__", exc)
                self.interpreter = None
        else:
            print(f"[HAMMER CURL ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _log_error(self, func_name, exc):
        _, _, tb = sys.exc_info()
        frames = traceback.extract_tb(tb) if tb else []
        deepest = frames[-1] if frames else None
        line_no = deepest.lineno if deepest else -1
        src_line = deepest.line if deepest else ""
        print(
            f"[HAMMER CURL ERROR] {func_name} line={line_no} ({type(exc).__name__}): {exc} | code: {src_line}",
            flush=True,
        )

    def _extract_body_keypoints(self, landmarks):
        """Maps MediaPipe 33 landmarks to the NTU-25 skeleton layout."""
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
        """Resamples full rep to 30 frames (nearest index), applies plank_core mask, and normalizes."""
        n = len(rep_frames)
        if n == 0:
            seq = np.zeros((self.sequence_length, 25, 3), dtype=np.float32)
        else:
            indices = np.linspace(0, n - 1, self.sequence_length, dtype=int)
            seq = np.array([rep_frames[i] for i in indices], dtype=np.float32)

        for j in DUMBBELL_HAMMER_CURLS_MASKED_JOINTS:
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
                f"[HAMMER CURL ST-GCN] Shape mismatch: expected={tuple(expected_shape)} actual={tuple(tensor.shape)}",
                flush=True,
            )
        return tensor

    def _evaluate_rep_with_stgcn(self, rep_num):
        """Runs ST-GCN once at rep completion using direct softmax output probabilities."""
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None
        frame_count = len(self.frame_buffer)

        if self.interpreter is None or frame_count < MIN_STGCN_REP_FRAMES:
            print(f"[HAMMER CURL ST-GCN] stgcn=skipped(<{MIN_STGCN_REP_FRAMES} frames)", flush=True)
            return None, None

        try:
            tensor_input = self._prepare_stgcn_sequence(self.frame_buffer)
            self.interpreter.set_tensor(self.input_details[0]["index"], tensor_input)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
            print(f"[DEBUG ST-GCN] out_shape={self.output_details[0]['shape']} out_dtype={self.output_details[0]['dtype']} output_data={output_data}", flush=True)

            if len(output_data) < 2 or not (np.isfinite(output_data[0]) and np.isfinite(output_data[1])):
                print("[HAMMER CURL ST-GCN] stgcn=ERROR", flush=True)
                return None, None

            p_bad = float(output_data[0])
            p_good = float(output_data[1])
            self.last_ml_bad_prob = p_bad
            self.last_ml_good_prob = p_good

            if p_bad >= ML_FAULT_CONFIDENCE_THRESHOLD:
                self.ml_posture_maintained = False
                print(
                    f"[HAMMER CURL ST-GCN] Flagged BAD FORM on full rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[HAMMER CURL ST-GCN] Approved rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            return p_bad, p_good
        except Exception as exc:
            self._log_error("_evaluate_rep_with_stgcn", exc)
            print("[HAMMER CURL ST-GCN] stgcn=ERROR", flush=True)
            return None, None

    def _reset_rep_tracking(self):
        self.rep_started = False
        self.peak_contraction_reached = False
        self.min_elbow_angle = 180.0
        self.max_lowering_elbow = 0.0
        self.max_lowering_wrist_y = 0.0
        self.stall_peak_elbow = 0.0
        self.stall_frames = 0
        self.reversal_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_extension_bottom = True
        self.active_side = None
        self.prev_elbow_angle = None

        self.is_side_view = True
        self.elbow_stayed_down = True
        self.shoulder_not_shrugged = True
        self.torso_stable = True
        self.ml_posture_maintained = True
        self.knee_bounce_warning = False
        self.fast_descent_warning = False

        self.profile_frames = 0
        self.elevation_frames = 0
        self.shrug_frames = 0
        self.torso_frames = 0
        self.knee_frames = 0
        self.drop_frames = 0
        self.ml_fault_frames = 0

        self.frame_buffer = []

    def _start_new_curl(self, elbow_angle, use_right, landmarks):
        """Cleanly initializes a new CURLING rep strictly from EXTENDED or LOCKED_FAULT."""
        self._reset_rep_tracking()
        self.state = "CURLING"
        self.rep_started = True
        self.active_side = "right" if use_right else "left"
        self.min_elbow_angle = elbow_angle
        self.prev_elbow_angle = elbow_angle
        if len(self.frame_buffer) < MAX_REP_FRAMES:
            self.frame_buffer.append(self._extract_body_keypoints(landmarks))

    def _finalize_rep(
        self,
        is_bad_rep,
        reason_msg,
        elbow_angle,
        ear_shoulder_dist,
        shoulder_hip_dist,
        is_half_rep=False,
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
            is_half_rep = False
            reason_msg = "Bad rep: AI detected arm mechanics breakdown."

        if is_bad_rep or is_half_rep:
            self.bad_reps += 1
            self.current_feedback = reason_msg
            print(
                f"[HAMMER CURL REP #{rep_num} -> BAD REP] "
                f"Reason: {self.current_feedback} | {ml_str} | min_elbow={self.min_elbow_angle:.1f}°",
                flush=True,
            )
            if rebound_restart_data is not None:
                r_angle, r_right, r_landmarks = rebound_restart_data
                self._start_new_curl(r_angle, r_right, r_landmarks)
                self.unlock_frames = 0
                self.locked_bent_anchor_elbow = None
            else:
                self._reset_rep_tracking()
                if force_waiting:
                    self.state = "WAITING"
                    self.is_ready = False
                    self.extended_frames = 0
                    self.locked_bent_anchor_elbow = None
                elif return_to_extended_direct:
                    self.state = "EXTENDED"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = None
                else:
                    self.state = "LOCKED_FAULT"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = elbow_angle
                    self.locked_recurl_frames = 0
        else:
            self.good_reps += 1
            if self.knee_bounce_warning:
                self.current_feedback = "Good rep! Reminder: Keep knees steady, avoid leg drive."
            elif self.fast_descent_warning:
                self.current_feedback = "Good rep! Reminder: Lower slower for muscle control."
            else:
                self.current_feedback = "Great curl! Clean rep."
            print(
                f"[HAMMER CURL REP #{rep_num} -> GOOD REP] "
                f"Reason: {self.current_feedback} | {ml_str} | min_elbow={self.min_elbow_angle:.1f}°",
                flush=True,
            )
            self.state = "EXTENDED"
            self.locked_bent_anchor_elbow = None
            self._reset_rep_tracking()

        if self.baseline_ear_shoulder_dist is not None:
            self.baseline_ear_shoulder_dist = (
                BASELINE_EXPONENTIAL_ALPHA * self.baseline_ear_shoulder_dist
                + BASELINE_NEW_SAMPLE_WEIGHT * ear_shoulder_dist
            )
        if self.baseline_shoulder_hip_dist is not None:
            self.baseline_shoulder_hip_dist = (
                BASELINE_EXPONENTIAL_ALPHA * self.baseline_shoulder_hip_dist
                + BASELINE_NEW_SAMPLE_WEIGHT * shoulder_hip_dist
            )

        self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
        total_reps = self.good_reps + self.bad_reps + self.half_reps
        form_score = 100 if self.state == "EXTENDED" else 0
        return {
            "exercise": "Dumbbell Hammer Curls",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "elbow_angle": round(elbow_angle, 1),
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
                "exercise": "Dumbbell Hammer Curls",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback,
                "elbow_angle": 0.0,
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
                        "Bad rep: Moved out of camera frame mid-rep! Return arm down to reset.",
                        0.0,
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.extended_frames = 0
            form_score = 100 if self.state == "EXTENDED" else 0
            return {
                "exercise": "Dumbbell Hammer Curls",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Show your arm and torso (side view)",
                "elbow_angle": 0.0,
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

        # Profile visibility check
        l_vis = sum([l_shoulder.visibility, l_elbow.visibility, l_wrist.visibility, l_hip.visibility])
        r_vis = sum([r_shoulder.visibility, r_elbow.visibility, r_wrist.visibility, r_hip.visibility])

        if max(l_vis, r_vis) < MIN_VISIBILITY_THRESHOLD:
            self.out_of_view_frames += 1
            self.prev_elbow_angle = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self.min_elbow_angle <= MIN_VALID_REP_ELBOW_ANGLE:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Left camera view mid-rep! Return arm down to reset.",
                        0.0,
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.extended_frames = 0
            form_score = 100 if self.state == "EXTENDED" else 0
            return {
                "exercise": "Dumbbell Hammer Curls",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Show your arm and torso (side view)",
                "elbow_angle": 0.0,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        self.out_of_view_frames = 0

        if self.rep_started and self.active_side in ("left", "right"):
            use_right = (self.active_side == "right")
        else:
            use_right = (r_vis > l_vis)

        active_ear = r_ear if use_right else l_ear
        active_shoulder = r_shoulder if use_right else l_shoulder
        active_elbow = r_elbow if use_right else l_elbow
        active_wrist = r_wrist if use_right else l_wrist
        active_hip = r_hip if use_right else l_hip
        active_knee = r_knee if use_right else l_knee
        active_ankle = r_ankle if use_right else l_ankle

        # Joint angle calculations
        elbow_angle = calculate_angle(active_shoulder, active_elbow, active_wrist)
        upper_arm_angle = calculate_angle(active_hip, active_shoulder, active_elbow)
        knee_angle = calculate_angle(active_hip, active_knee, active_ankle)

        upper_arm_len = np.sqrt((active_shoulder.x - active_elbow.x)**2 + (active_shoulder.y - active_elbow.y)**2)
        if upper_arm_len == 0:
            upper_arm_len = 0.25

        ear_shoulder_dist = abs(active_shoulder.y - active_ear.y)
        shoulder_hip_dist = abs(active_hip.y - active_shoulder.y)

        # Strict Side Profile Check (shoulder horizontal span vs torso vertical height) - untouched original logic
        shoulder_span_x = abs(l_shoulder.x - r_shoulder.x)
        torso_height = shoulder_hip_dist if shoulder_hip_dist > 0 else 0.40
        is_side = (shoulder_span_x / torso_height) < SETUP_MAX_SHOULDER_SPAN_RATIO

        # ---------------------------------------------------------
        # 1. SETUP GUARD
        # ---------------------------------------------------------
        arm_extended = (elbow_angle > SETUP_ELBOW_MIN_ANGLE) and is_side

        if arm_extended:
            self.extended_frames += 1
            self.rest_exit_frames = 0
            if self.extended_frames > SETUP_MIN_READY_FRAMES:
                self.is_ready = True
                if self.baseline_ear_shoulder_dist is None:
                    self.baseline_ear_shoulder_dist = ear_shoulder_dist
                if self.baseline_shoulder_hip_dist is None:
                    self.baseline_shoulder_hip_dist = shoulder_hip_dist
                if self.baseline_knee_angle is None:
                    self.baseline_knee_angle = knee_angle
                elif not self.rep_started:
                    self.baseline_knee_angle = (
                        BASELINE_EXPONENTIAL_ALPHA * self.baseline_knee_angle
                        + BASELINE_NEW_SAMPLE_WEIGHT * knee_angle
                    )
        else:
            self.extended_frames = max(0, self.extended_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer = []
            feedback_msg = "Turn sideways to camera (side view)" if not is_side else "Let arm hang down to start"
            return {
                "exercise": "Dumbbell Hammer Curls",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": 0,
                "feedback": feedback_msg,
                "elbow_angle": round(elbow_angle, 1),
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        if self.state == "EXTENDED" and not arm_extended:
            self.rest_exit_frames += 1
            if self.rest_exit_frames >= REST_EXIT_FRAMES:
                self.state = "WAITING"
                self.is_ready = False
                self.extended_frames = 0
                self.rest_exit_frames = 0
                self._reset_rep_tracking()
                return {
                    "exercise": "Dumbbell Hammer Curls",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": "Show body sideways, let arm hang",
                    "elbow_angle": round(elbow_angle, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        # ---------------------------------------------------------
        # 2. KINEMATIC TRIPWIRES (2-FRAME CONFIRMED MIN ELBOW)
        # ---------------------------------------------------------
        confirmed_low_elbow = (
            min(elbow_angle, self.prev_elbow_angle)
            if (self.rep_started and self.prev_elbow_angle is not None)
            else elbow_angle
        )

        if self.rep_started and self.state in ["CURLING", "TOP", "LOWERING"]:
            # 0. Strict Side View Profile Check (untouched original logic)
            if not is_side:
                self.profile_frames += 1
                if self.profile_frames >= DEBOUNCE_PROFILE:
                    self.is_side_view = False
            else:
                self.profile_frames = max(0, self.profile_frames - 1)

            # A. Shoulder-to-Elbow Elevation & Forward Upper Arm Swing
            vertical_drop_ratio = (active_elbow.y - active_shoulder.y) / upper_arm_len
            is_elevating = (upper_arm_angle > MAX_UPPER_ARM_ANGLE) or (vertical_drop_ratio < MIN_VERTICAL_DROP_RATIO)

            if is_elevating:
                self.elevation_frames += 1
                if self.elevation_frames >= DEBOUNCE_ELBOW_ELEVATION:
                    self.elbow_stayed_down = False
            else:
                self.elevation_frames = max(0, self.elevation_frames - 1)

            # B. Shoulder Shrug Check
            if self.baseline_ear_shoulder_dist is not None:
                ear_compressed = ear_shoulder_dist < (self.baseline_ear_shoulder_dist * SHRUG_EAR_DROP_RATIO)
                if ear_compressed:
                    self.shrug_frames += 1
                    if self.shrug_frames >= DEBOUNCE_SHRUG:
                        self.shoulder_not_shrugged = False
                else:
                    self.shrug_frames = max(0, self.shrug_frames - 1)

            # C. Torso Lean-Back / Spine Heave
            torso_sway = abs(active_shoulder.x - active_hip.x) / upper_arm_len
            if torso_sway > MAX_TORSO_SWAY:
                self.torso_frames += 1
                if self.torso_frames >= DEBOUNCE_TORSO:
                    self.torso_stable = False
            else:
                self.torso_frames = max(0, self.torso_frames - 1)

            # D. Knee Bounce / Leg-Drive Momentum (Advisory)
            if self.baseline_knee_angle is not None:
                knee_deflection = abs(knee_angle - self.baseline_knee_angle)
                if knee_deflection > KNEE_BOUNCE_MAX_DEFLECTION:
                    self.knee_frames += 1
                    if self.knee_frames >= DEBOUNCE_KNEE:
                        self.knee_bounce_warning = True
                else:
                    self.knee_frames = max(0, self.knee_frames - 1)

            self.min_elbow_angle = min(self.min_elbow_angle, confirmed_low_elbow)

        # ---------------------------------------------------------
        # 3. STATE MACHINE (STRICT EXTENDED START + REBOUND/STALL/RECOVERY)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if arm_extended:
                self.unlock_frames += 1
                self.locked_recurl_frames = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state = "EXTENDED"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = None
                    self._reset_rep_tracking()
                    self.current_feedback = "Reset complete! Curl the weight up."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor_elbow is not None and is_side:
                    self.locked_bent_anchor_elbow = max(self.locked_bent_anchor_elbow, elbow_angle)
                    if (
                        (self.locked_bent_anchor_elbow - elbow_angle) >= LOCKED_BENT_RECURL_DELTA
                        and elbow_angle < CURL_START_ELBOW_ANGLE
                    ):
                        self.locked_recurl_frames += 1
                        if self.locked_recurl_frames >= DEBOUNCE_LOCKED_RECURL:
                            self.locked_bent_anchor_elbow = None
                            self.locked_recurl_frames = 0
                            self._start_new_curl(elbow_angle, use_right, landmarks)
                            started_this_frame = True
                    else:
                        self.locked_recurl_frames = max(0, self.locked_recurl_frames - 1)

            if not started_this_frame:
                return {
                    "exercise": "Dumbbell Hammer Curls",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": self.current_feedback,
                    "elbow_angle": round(elbow_angle, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        # Setup to Initial Extended Transition
        if self.state == "WAITING" and self.is_ready:
            self.state = "EXTENDED"
            if self.post_rep_timer == 0:
                self.current_feedback = "Curl the weight up!"

        # Curl initiation strictly from EXTENDED
        elif self.state == "EXTENDED" and elbow_angle < CURL_START_ELBOW_ANGLE:
            self._start_new_curl(elbow_angle, use_right, landmarks)
            started_this_frame = True
            if self.post_rep_timer == 0:
                self.current_feedback = "Curl up to your chest..."

        # Full peak contraction reached (<= 75°)
        elif self.state == "CURLING" and not started_this_frame and confirmed_low_elbow <= FULL_CURL_PEAK_ANGLE:
            self.state = "TOP"
            self.peak_contraction_reached = True
            self.reversal_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Good squeeze! Lower the weight."

        # Premature reversal detection while curling: arm stopped before 75° and reversed downward
        elif (
            self.state == "CURLING"
            and not started_this_frame
            and not self.peak_contraction_reached
            and (elbow_angle - self.min_elbow_angle) > EARLY_REVERSAL_DELTA
        ):
            self.reversal_frames += 1
            if self.reversal_frames >= DEBOUNCE_HALF_REP:
                self.state = "LOWERING"
                self.max_lowering_elbow = elbow_angle
                self.max_lowering_wrist_y = active_wrist.y
                self.stall_peak_elbow = elbow_angle
                self.stall_frames = 0
                self.rebound_frames = 0
                self.current_feedback = "Incomplete curl! Lowering arm early..."

        # Normal descent transition from TOP
        elif self.state == "TOP" and elbow_angle > LOWERING_START_ELBOW_ANGLE:
            self.state = "LOWERING"
            self.max_lowering_elbow = elbow_angle
            self.max_lowering_wrist_y = active_wrist.y
            self.stall_peak_elbow = elbow_angle
            self.stall_frames = 0
            self.rebound_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower arm down..."

        if self.state == "CURLING" and not ((elbow_angle - self.min_elbow_angle) > EARLY_REVERSAL_DELTA):
            self.reversal_frames = max(0, self.reversal_frames - 1)

        if self.state == "LOWERING":
            self.max_lowering_elbow = max(self.max_lowering_elbow, elbow_angle)
            self.max_lowering_wrist_y = max(self.max_lowering_wrist_y, active_wrist.y)
            lowered_enough = (self.max_lowering_elbow - self.min_elbow_angle) >= MIN_DESCENT_FOR_PARTIAL_REP
            if not self.peak_contraction_reached and not lowered_enough and confirmed_low_elbow <= FULL_CURL_PEAK_ANGLE:
                self.peak_contraction_reached = True
                self.state = "TOP"
                self.rebound_frames = 0
                self.stall_frames = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Good squeeze! Lower the weight."
            else:
                rebounding_up = (
                    lowered_enough
                    and self.max_lowering_elbow >= PARTIAL_BOTTOM_REBOUND_MIN_ANGLE
                    and (self.max_lowering_elbow - elbow_angle) > PARTIAL_BOTTOM_REBOUND_DELTA
                )
                if rebounding_up:
                    self.rebound_frames += 1
                    if self.rebound_frames >= REBOUND_DEBOUNCE:
                        self.full_extension_bottom = False
                else:
                    self.rebound_frames = max(0, self.rebound_frames - 1)

                if lowered_enough and elbow_angle < REP_COMPLETE_ELBOW_ANGLE:
                    if elbow_angle >= (self.stall_peak_elbow + LOWERING_STALL_PROGRESS_DEG):
                        self.stall_peak_elbow = elbow_angle
                        self.stall_frames = 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= LOWERING_STALL_FRAMES:
                            self.full_extension_bottom = False
                else:
                    self.stall_frames = 0
                    self.stall_peak_elbow = elbow_angle

        # Record NTU-25 skeleton frame during active rep for full-rep ST-GCN evaluation
        if self.rep_started and not started_this_frame and self.state in ["CURLING", "TOP", "LOWERING"]:
            if len(self.frame_buffer) < MAX_REP_FRAMES:
                self.frame_buffer.append(self._extract_body_keypoints(landmarks))

        # Eccentric Free-Fall Monitor (Advisory)
        if self.rep_started and not started_this_frame and self.state in ["LOWERING", "CURLING"]:
            if self.prev_elbow_angle is not None:
                drop_speed = elbow_angle - self.prev_elbow_angle
                if drop_speed > ECCENTRIC_DROP_SPEED_MAX:
                    self.drop_frames += 1
                    if self.drop_frames >= DEBOUNCE_DROP:
                        self.fast_descent_warning = True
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

        rebounded_without_stretch = (not self.full_extension_bottom) and (self.rebound_frames >= REBOUND_DEBOUNCE)
        stalled_finish = (not self.full_extension_bottom) and (self.stall_frames >= LOWERING_STALL_FRAMES)
        can_complete_phase = self.state in ["LOWERING", "TOP", "CURLING"]

        if self.rep_started and not started_this_frame and can_complete_phase and (
            self.complete_frames >= DEBOUNCE_COMPLETE or rebounded_without_stretch or stalled_finish
        ):
            if (
                self.min_elbow_angle > MIN_VALID_REP_ELBOW_ANGLE
                and not self.peak_contraction_reached
                and self.is_side_view
                and self.elbow_stayed_down
                and self.shoulder_not_shrugged
                and self.torso_stable
                and self.full_extension_bottom
            ):
                self._reset_rep_tracking()
                self.state = "EXTENDED"
                return {
                    "exercise": "Dumbbell Hammer Curls",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 100,
                    "feedback": self.current_feedback,
                    "elbow_angle": round(elbow_angle, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

            is_bad_rep = False
            is_half_rep = False
            reason_msg = self.current_feedback

            # Strict Form Tripwires (Side view & Form faults first)
            if not self.is_side_view:
                reason_msg = "Bad rep: Stay in side view! Stand sideways and let arm hang to reset."
                is_bad_rep = True
            elif not self.elbow_stayed_down:
                reason_msg = "Bad rep: Keep elbows pinned down! Return arm down to reset."
                is_bad_rep = True
            elif not self.shoulder_not_shrugged:
                reason_msg = "Bad rep: Relax your traps! Return arm down to reset."
                is_bad_rep = True
            elif not self.torso_stable:
                reason_msg = "Bad rep: Do not heave or lean back! Return arm down to reset."
                is_bad_rep = True
            elif not self.full_extension_bottom:
                reason_msg = "Bad rep: Extend your arm all the way down into a full stretch!"
                is_bad_rep = True
            elif not self.peak_contraction_reached:
                if self.min_elbow_angle <= HALF_CURL_THRESHOLD_ANGLE:
                    reason_msg = "Bad rep: Half rep! Curled to ~100°, squeeze to under 75°. Return arm down to reset."
                    is_half_rep = True
                else:
                    reason_msg = "Bad rep: Movement was too shallow! Return arm down to reset."
                    is_bad_rep = True

            if not is_bad_rep and not self.ml_posture_maintained:
                is_half_rep = False
                reason_msg = "Bad rep: AI detected arm mechanics breakdown."
                is_bad_rep = True

            rebound_data = (
                (elbow_angle, use_right, landmarks)
                if (rebounded_without_stretch and is_side and elbow_angle < CURL_START_ELBOW_ANGLE)
                else None
            )
            return self._finalize_rep(
                is_bad_rep,
                reason_msg,
                elbow_angle,
                ear_shoulder_dist,
                shoulder_hip_dist,
                is_half_rep=is_half_rep,
                return_to_extended_direct=(self.complete_frames >= DEBOUNCE_COMPLETE and arm_extended),
                rebound_restart_data=rebound_data,
            )

        # Dynamic Scoring
        form_score = max(0, min(100, int(((150 - elbow_angle) / 80) * 100)))
        if not self.is_side_view:
            form_score -= 35
        if not self.elbow_stayed_down:
            form_score -= 30
        if not self.shoulder_not_shrugged:
            form_score -= 20
        if not self.torso_stable:
            form_score -= 20
        if not self.ml_posture_maintained:
            form_score -= 25
        if self.knee_bounce_warning:
            form_score -= 10
        if not self.fast_descent_warning:
            form_score -= 8
        if not self.peak_contraction_reached and self.rep_started:
            form_score -= 20
        form_score = max(0, form_score)

        return {
            "exercise": "Dumbbell Hammer Curls",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "elbow_angle": round(elbow_angle, 1),
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }