import os
import sys
import traceback
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# =====================================================================
# TRACKER TUNING CONFIGURATION (SIDE LATERAL RAISE - BALANCED FRONT VIEW)
# =====================================================================

# 1. Setup & Starting Guard Parameters
SETUP_MIN_SHOULDER_SPAN_RATIO = 0.23 # Enforces front-facing view (slightly looser)
SETUP_MAX_ABDUCTION_ANGLE = 34.0     # Arms hanging down by thighs at start
SETUP_MIN_ELBOW_ANGLE = 110.0        # Arms extended with comfortable soft bend at start
SETUP_MIN_READY_FRAMES = 6           # Consecutive frames to confirm READY
UNLOCK_RESET_FRAMES = 10             # Frames held at sides to clear LOCKED_FAULT
MIN_VISIBILITY_THRESHOLD = 0.35      # Minimum upper-body landmark visibility
MIN_LANDMARK_VISIBILITY = 0.35       # Minimum active landmark visibility before counting out-of-view
OUT_OF_VIEW_RESET_FRAMES = 15        # Frames out of view before full state reset (survives brief blinks)
REST_EXIT_FRAMES = 14                # Frames leaving resting setup before returning to WAITING
BASELINE_EXPONENTIAL_ALPHA = 0.90    # Moving average weight for baseline
BASELINE_NEW_SAMPLE_WEIGHT = 0.10    # Sample update weight for baseline

# 2. Strict Kinematic & Form Thresholds
MIN_ELBOW_BEND_ANGLE = 105.0         # Comfortable bend allowed (~105°+), catches deep L-bend curling
MAX_TORSO_SWING_OFFSET = 0.15        # Max horizontal shoulder-to-hip lean
SHRUG_NECK_RATIO_FACTOR = 0.60       # Ear-to-shoulder distance shrink ratio catching heavy trap shrugs
WRIST_HIKE_MARGIN = 0.11             # Wrists hiking significantly higher than elbows
MAX_ARM_ASYMMETRY_DEG = 28.0         # Max left vs right abduction difference (catches single-arm raise!)
SINGLE_ARM_LIFT_TRIGGER_DEG = 42.0   # If one arm passes 42° while the other stays < 30°, flags single-arm fault
MAX_OVER_RAISE_ANGLE = 110.0         # Raising weights way above shoulder level (>110°)
OVER_RAISE_WRIST_MARGIN = 0.12       # Wrists rising way above shoulder landmarks
ECCENTRIC_DROP_SPEED_MAX = 32.0      # Free-fall descent speed cutoff (deg/frame)

# 3. Pull Depth, Half-Rep & Return / Completion Thresholds
ASCENDING_START_ANGLE = 32.0         # Lifting either arm past 32° initiates ASCENDING
MIN_VALID_REP_PEAK_ANGLE = 40.0      # Ignore minor resting twitches (< 40°)
FULL_RAISE_MIN_ANGLE = 68.0          # BOTH arms reaching shoulder height (~68°–105°) confirms full ROM
DESCENDING_START_ANGLE = 60.0        # Lowering arms from TOP
EARLY_REVERSAL_DELTA = 10.0          # Dropping > 10° before reaching shoulder height flags Half Rep
REP_COMPLETE_ANGLE = 35.0            # Returning both dumbbells to sides completes rep
MIN_DESCENT_FOR_PARTIAL_REP = 16.0
PARTIAL_BOTTOM_REBOUND_MIN_ANGLE = 45.0
PARTIAL_BOTTOM_REBOUND_DELTA = 12.0
LOWERING_STALL_FRAMES = 24
LOWERING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_RECURL_DELTA = 14.0
RECOVERY_MIN_DESCENT_DELTA = 8.0

# 4. Debounce Frame Thresholds
DEBOUNCE_FRONT = 4
DEBOUNCE_ELBOW = 6
DEBOUNCE_TORSO = 6
DEBOUNCE_SHRUG = 6
DEBOUNCE_WRIST = 5
DEBOUNCE_BOTH_ARMS = 4               # Frames before flagging single-arm / uneven arm raise
DEBOUNCE_OVER_RAISE = 4
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 4
DEBOUNCE_ML_FAULT = 6
DEBOUNCE_COMPLETE = 2
REBOUND_DEBOUNCE = 3
DEBOUNCE_LOCKED_REPULL = 3

# 5. Full-Rep ST-GCN Settings (Matches plank_core_exercises mask & normalization)
# ST-GCN already ends in Dense(2, activation="softmax") - read probabilities directly (no double softmax)
ML_FAULT_CONFIDENCE_THRESHOLD = 0.82
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
MAX_REP_FRAMES = 600
SIDE_LATERAL_RAISE_MASKED_JOINTS = (13, 14, 15, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40

# =====================================================================


class LateralRaiseTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = 0
        self.bad_reps = 0
        self.half_reps = 0

        self.rep_started = False
        self.target_height_reached = False
        self.half_raise_reached = False
        self.start_abduction = 20.0
        self.max_abduction = 0.0           # Tracks highest bilateral (min_abduction) peak
        self.max_single_arm_abduction = 0.0# Tracks highest single-arm (max_abduction) peak
        self.min_descent_abduction = 180.0
        self.descent_base_abduction = 180.0
        self.stall_trough_abduction = 180.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_return_resting = True
        self.active_side = None
        self.reversal_frames = 0

        # Instructor Tripwires (FRONT VIEW)
        self.is_front_view = True
        self.both_arms_raised = True       # Enforces BOTH arms raising together!
        self.arms_straight_enough = True
        self.torso_stable = True
        self.shoulders_down = True
        self.elbows_lead_wrists = True
        self.controlled_descent = True
        self.not_over_raised = True
        self.ml_posture_maintained = True

        # Advisory / Warning Flags
        self.knee_bounce_warning = False
        self.baseline_knee_angle = None
        self.baseline_hip_y = None
        self.baseline_neck_ratio = None

        # Last ST-GCN rep evaluation telemetry
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None

        # Debounce counters
        self.front_frames = 0
        self.standing_frames = 0
        self.unlock_frames = 0
        self.knee_frames = 0
        self.over_raise_frames = 0
        self.straight_frames = 0
        self.torso_frames = 0
        self.shrug_frames = 0
        self.wrist_frames = 0
        self.balance_frames = 0
        self.drop_frames = 0
        self.ml_bad_frames = 0
        self.out_of_view_frames = 0
        self.rest_exit_frames = 0
        self.locked_bent_anchor_angle = None
        self.locked_repull_frames = 0
        self.post_rep_timer = 0

        self.is_ready = False
        self.prev_abduction = None

        self.current_feedback = "Face camera directly and let both arms hang down"
        self.mp_pose = mp.solutions.pose

        # Full-rep NTU-25 skeleton collector (resampled to 30 frames at rep completion)
        self.sequence_length = SEQUENCE_LENGTH
        self.frame_buffer = []

        # Load TFLite model
        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_side_lateral_raise.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(
                    f"[LATERAL RAISE ST-GCN] Loaded {model_path} | "
                    f"input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}",
                    flush=True,
                )
            except Exception as exc:
                self._log_error("__init__", exc)
                self.interpreter = None
        else:
            print(f"[LATERAL RAISE ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _log_error(self, func_name, exc):
        _, _, tb = sys.exc_info()
        frames = traceback.extract_tb(tb) if tb else []
        deepest = frames[-1] if frames else None
        line_no = deepest.lineno if deepest else -1
        src_line = deepest.line if deepest else ""
        print(
            f"[LATERAL RAISE ERROR] {func_name} line={line_no} ({type(exc).__name__}): {exc} | code: {src_line}",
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

        for j in SIDE_LATERAL_RAISE_MASKED_JOINTS:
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
                f"[LATERAL RAISE ST-GCN] Shape mismatch: expected={tuple(expected_shape)} actual={tuple(tensor.shape)}",
                flush=True,
            )
        return tensor

    def _evaluate_rep_with_stgcn(self, rep_num):
        """Runs ST-GCN once at rep completion using direct softmax output probabilities."""
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None
        frame_count = len(self.frame_buffer)

        if self.interpreter is None or frame_count < MIN_STGCN_REP_FRAMES:
            print(f"[LATERAL RAISE ST-GCN] stgcn=skipped(<{MIN_STGCN_REP_FRAMES} frames)", flush=True)
            return None, None

        try:
            tensor_input = self._prepare_stgcn_sequence(self.frame_buffer)
            self.interpreter.set_tensor(self.input_details[0]["index"], tensor_input)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
            print(f"[DEBUG ST-GCN] out_shape={self.output_details[0]['shape']} out_dtype={self.output_details[0]['dtype']} output_data={output_data}", flush=True)

            if len(output_data) < 2 or not (np.isfinite(output_data[0]) and np.isfinite(output_data[1])):
                print("[LATERAL RAISE ST-GCN] stgcn=ERROR", flush=True)
                return None, None

            p_bad = float(output_data[0])
            p_good = float(output_data[1])
            self.last_ml_bad_prob = p_bad
            self.last_ml_good_prob = p_good

            if p_bad >= ML_FAULT_CONFIDENCE_THRESHOLD:
                self.ml_posture_maintained = False
                print(
                    f"[LATERAL RAISE ST-GCN] Flagged BAD FORM on full rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[LATERAL RAISE ST-GCN] Approved rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            return p_bad, p_good
        except Exception as exc:
            self._log_error("_evaluate_rep_with_stgcn", exc)
            print("[LATERAL RAISE ST-GCN] stgcn=ERROR", flush=True)
            return None, None

    def _reset_rep_tracking(self):
        self.rep_started = False
        self.target_height_reached = False
        self.half_raise_reached = False
        self.start_abduction = 20.0
        self.max_abduction = 0.0
        self.max_single_arm_abduction = 0.0
        self.min_descent_abduction = 180.0
        self.descent_base_abduction = 180.0
        self.stall_trough_abduction = 180.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_return_resting = True
        self.active_side = None
        self.reversal_frames = 0
        self.prev_abduction = None

        self.is_front_view = True
        self.both_arms_raised = True
        self.arms_straight_enough = True
        self.torso_stable = True
        self.shoulders_down = True
        self.elbows_lead_wrists = True
        self.controlled_descent = True
        self.not_over_raised = True
        self.knee_bounce_warning = False
        self.ml_posture_maintained = True

        self.front_frames = 0
        self.knee_frames = 0
        self.over_raise_frames = 0
        self.straight_frames = 0
        self.torso_frames = 0
        self.shrug_frames = 0
        self.wrist_frames = 0
        self.balance_frames = 0
        self.drop_frames = 0
        self.ml_bad_frames = 0

        self.frame_buffer = []

    def _start_new_raise(self, min_abd, max_abd, landmarks):
        """Cleanly initializes a new ASCENDING lateral raise strictly from RESTING or LOCKED_FAULT."""
        self._reset_rep_tracking()
        self.state = "ASCENDING"
        self.rep_started = True
        self.start_abduction = max_abd
        self.max_abduction = min_abd
        self.max_single_arm_abduction = max_abd
        self.prev_abduction = max_abd
        if len(self.frame_buffer) < MAX_REP_FRAMES:
            self.frame_buffer.append(self._extract_body_keypoints(landmarks))

    def _finalize_rep(
        self,
        is_bad_rep,
        reason_msg,
        elbow_bend,
        abduction_angle,
        is_half_rep=False,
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
            is_half_rep = False
            reason_msg = "Bad rep: AI flagged poor posture/mechanics."

        if is_bad_rep or is_half_rep:
            self.bad_reps += 1
            self.current_feedback = reason_msg
            print(
                f"[LATERAL RAISE REP #{rep_num} -> BAD REP] "
                f"Reason: {self.current_feedback} | {ml_str} | min_peak={self.max_abduction:.1f}°, "
                f"max_peak={self.max_single_arm_abduction:.1f}°",
                flush=True,
            )
            if rebound_restart_data is not None:
                r_min_abd, r_max_abd, r_landmarks = rebound_restart_data
                self._start_new_raise(r_min_abd, r_max_abd, r_landmarks)
                self.unlock_frames = 0
                self.locked_bent_anchor_angle = None
            else:
                self._reset_rep_tracking()
                if force_waiting:
                    self.state = "WAITING"
                    self.is_ready = False
                    self.standing_frames = 0
                    self.locked_bent_anchor_angle = None
                elif return_to_resting_direct:
                    self.state = "RESTING"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_angle = None
                else:
                    self.state = "LOCKED_FAULT"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_angle = abduction_angle
                    self.locked_repull_frames = 0
        else:
            self.good_reps += 1
            if self.knee_bounce_warning:
                self.current_feedback = "Good rep! Reminder: Strict raise only, avoid leg bounce."
            else:
                self.current_feedback = "Clean Lateral Raise! Great bilateral shoulder isolation."
            print(
                f"[LATERAL RAISE REP #{rep_num} -> GOOD REP] "
                f"Reason: {self.current_feedback} | {ml_str} | max_abd={self.max_abduction:.1f}°",
                flush=True,
            )
            self.state = "RESTING"
            self.locked_bent_anchor_angle = None
            self._reset_rep_tracking()

        self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
        total_reps = self.good_reps + self.bad_reps + self.half_reps
        form_score = 100 if self.state == "RESTING" else 0
        return {
            "exercise": "Lateral Raise", "state": self.state,
            "good_reps": self.good_reps, "bad_reps": self.bad_reps,
            "half_reps": self.half_reps, "total_reps": total_reps,
            "form_score": form_score, "feedback": self.current_feedback,
            "elbow_bend": round(elbow_bend, 1), "abduction_angle": round(abduction_angle, 1),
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
                "exercise": "Lateral Raise", "state": self.state,
                "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                "half_reps": self.half_reps, "total_reps": total_reps,
                "form_score": form_score, "feedback": self.current_feedback,
                "elbow_bend": 0.0, "abduction_angle": 0.0,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

    def _process_frame_inner(self, landmarks):
        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        total_reps = self.good_reps + self.bad_reps + self.half_reps

        if landmarks is None or len(landmarks) < 33:
            self.out_of_view_frames += 1
            self.prev_abduction = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self.max_single_arm_abduction >= MIN_VALID_REP_PEAK_ANGLE:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Moved out of camera frame mid-rep! Return arms to sides to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.standing_frames = 0
            form_score = 100 if self.state == "RESTING" else 0
            return {
                "exercise": "Lateral Raise", "state": self.state,
                "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                "half_reps": self.half_reps, "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Step back to show full torso and both arms",
                "elbow_bend": 0.0, "abduction_angle": 0.0,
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
        l_ear = landmarks[self.mp_pose.PoseLandmark.LEFT_EAR.value]
        r_ear = landmarks[self.mp_pose.PoseLandmark.RIGHT_EAR.value]

        vis_all = [
            l_shoulder.visibility, r_shoulder.visibility,
            l_elbow.visibility, r_elbow.visibility,
            l_wrist.visibility, r_wrist.visibility,
            l_hip.visibility, r_hip.visibility
        ]

        if min(vis_all) < MIN_VISIBILITY_THRESHOLD:
            self.out_of_view_frames += 1
            self.prev_abduction = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self.max_single_arm_abduction >= MIN_VALID_REP_PEAK_ANGLE:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Left camera view mid-rep! Return arms to sides to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.standing_frames = 0
            form_score = 100 if self.state == "RESTING" else 0
            return {
                "exercise": "Lateral Raise", "state": self.state,
                "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                "half_reps": self.half_reps, "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Step back to show full torso and both arms",
                "elbow_bend": 0.0, "abduction_angle": 0.0,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        self.out_of_view_frames = 0

        # Bilateral Kinematics
        l_abduction = calculate_angle(l_hip, l_shoulder, l_elbow)
        r_abduction = calculate_angle(r_hip, r_shoulder, r_elbow)
        min_abduction = min(l_abduction, r_abduction)
        max_abduction = max(l_abduction, r_abduction)
        arm_diff = abs(l_abduction - r_abduction)

        l_elbow_bend = calculate_angle(l_shoulder, l_elbow, l_wrist)
        r_elbow_bend = calculate_angle(r_shoulder, r_elbow, r_wrist)
        min_elbow_bend = min(l_elbow_bend, r_elbow_bend)

        # Front View Verification (untouched original logic)
        torso_height = max(abs(((l_shoulder.y + r_shoulder.y) / 2.0) - ((l_hip.y + r_hip.y) / 2.0)), 0.30)
        raw_shoulder_span = abs(l_shoulder.x - r_shoulder.x)
        shoulder_span_ratio = raw_shoulder_span / torso_height
        is_facing_front = shoulder_span_ratio >= SETUP_MIN_SHOULDER_SPAN_RATIO

        shoulder_width = max(raw_shoulder_span, 0.30)
        current_hip_y = (l_hip.y + r_hip.y) / 2.0

        ear_shoulder_dist = (abs(l_ear.y - l_shoulder.y) + abs(r_ear.y - r_shoulder.y)) / 2.0
        neck_ratio = ear_shoulder_dist / torso_height

        has_legs = (l_knee.visibility > 0.35 and l_ankle.visibility > 0.35) or (r_knee.visibility > 0.35 and r_ankle.visibility > 0.35)
        current_knee_angle = None
        if has_legs:
            l_knee_angle = calculate_angle(l_hip, l_knee, l_ankle)
            r_knee_angle = calculate_angle(r_hip, r_knee, r_ankle)
            current_knee_angle = min(l_knee_angle, r_knee_angle)

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Front View + Both Arms Resting at Sides)
        # ---------------------------------------------------------
        is_resting_setup = (
            is_facing_front
            and (max_abduction < SETUP_MAX_ABDUCTION_ANGLE)
            and (min_elbow_bend >= SETUP_MIN_ELBOW_ANGLE)
        )

        if is_resting_setup:
            self.standing_frames += 1
            self.rest_exit_frames = 0
            if self.baseline_neck_ratio is None:
                self.baseline_neck_ratio = neck_ratio
            elif not self.rep_started:
                self.baseline_neck_ratio = (
                    BASELINE_EXPONENTIAL_ALPHA * self.baseline_neck_ratio
                    + BASELINE_NEW_SAMPLE_WEIGHT * neck_ratio
                )

            if self.baseline_hip_y is None:
                self.baseline_hip_y = current_hip_y
            elif not self.rep_started:
                self.baseline_hip_y = (
                    BASELINE_EXPONENTIAL_ALPHA * self.baseline_hip_y
                    + BASELINE_NEW_SAMPLE_WEIGHT * current_hip_y
                )

            if current_knee_angle is not None:
                if self.baseline_knee_angle is None:
                    self.baseline_knee_angle = current_knee_angle
                elif not self.rep_started:
                    self.baseline_knee_angle = (
                        BASELINE_EXPONENTIAL_ALPHA * self.baseline_knee_angle
                        + BASELINE_NEW_SAMPLE_WEIGHT * current_knee_angle
                    )

            if self.standing_frames > SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.standing_frames = max(0, self.standing_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer = []
            if not is_facing_front:
                feedback_msg = "Face the camera directly (front view required)"
            else:
                feedback_msg = "Let both arms hang down by your sides to begin"
            return {
                "exercise": "Lateral Raise", "state": self.state,
                "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                "half_reps": self.half_reps, "total_reps": total_reps,
                "form_score": 0, "feedback": feedback_msg,
                "elbow_bend": round(min_elbow_bend, 1), "abduction_angle": round(min_abduction, 1),
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        if self.state == "RESTING" and not is_resting_setup:
            self.rest_exit_frames += 1
            if self.rest_exit_frames >= REST_EXIT_FRAMES:
                self.state = "WAITING"
                self.is_ready = False
                self.standing_frames = 0
                self.rest_exit_frames = 0
                self._reset_rep_tracking()
                return {
                    "exercise": "Lateral Raise", "state": self.state,
                    "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps, "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": "Face camera directly and let both arms hang down",
                    "elbow_bend": round(min_elbow_bend, 1), "abduction_angle": round(min_abduction, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        # ---------------------------------------------------------
        # 2. KINEMATIC TRIPWIRES (2-FRAME CONFIRMED PEAK ABDUCTION)
        # ---------------------------------------------------------
        confirmed_high_abd = (
            max(max_abduction, self.prev_abduction)
            if (self.rep_started and self.prev_abduction is not None)
            else max_abduction
        )

        if self.rep_started and self.state in ["ASCENDING", "TOP", "DESCENDING"]:
            self.max_abduction = max(self.max_abduction, min_abduction)
            self.max_single_arm_abduction = max(self.max_single_arm_abduction, confirmed_high_abd)

            if not is_facing_front:
                self.front_frames += 1
                if self.front_frames >= DEBOUNCE_FRONT:
                    if self.is_front_view:
                        print(f"[LATERAL RAISE FAULT] Lost front view: ratio={shoulder_span_ratio:.2f}", flush=True)
                    self.is_front_view = False
            else:
                self.front_frames = max(0, self.front_frames - 1)

            # A. Both Arms Must Raise Together (Catches single-arm raises or large left/right asymmetry!)
            is_single_arm_or_uneven = (
                (max_abduction >= SINGLE_ARM_LIFT_TRIGGER_DEG and min_abduction < ASCENDING_START_ANGLE)
                or (arm_diff > MAX_ARM_ASYMMETRY_DEG)
            )
            if is_single_arm_or_uneven:
                self.balance_frames += 1
                if self.balance_frames >= DEBOUNCE_BOTH_ARMS:
                    if self.both_arms_raised:
                        print(
                            f"[LATERAL RAISE FAULT] Single-arm or uneven raise! L={l_abduction:.1f}°, R={r_abduction:.1f}°",
                            flush=True,
                        )
                    self.both_arms_raised = False
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Raise BOTH arms together at the same time!"
            else:
                self.balance_frames = max(0, self.balance_frames - 1)

            # B. Elbow Bend (Loosened to 105° so a comfortable soft bend is always allowed)
            if min_elbow_bend < MIN_ELBOW_BEND_ANGLE:
                self.straight_frames += 1
                if self.straight_frames >= DEBOUNCE_ELBOW:
                    if self.arms_straight_enough:
                        print(f"[LATERAL RAISE FAULT] Excessive elbow bend: angle={min_elbow_bend:.1f}°", flush=True)
                    self.arms_straight_enough = False
            else:
                self.straight_frames = max(0, self.straight_frames - 1)

            # C. Momentum Swing
            mid_shoulder_x = (l_shoulder.x + r_shoulder.x) / 2.0
            mid_hip_x = (l_hip.x + r_hip.x) / 2.0
            if abs(mid_shoulder_x - mid_hip_x) > MAX_TORSO_SWING_OFFSET:
                self.torso_frames += 1
                if self.torso_frames >= DEBOUNCE_TORSO:
                    if self.torso_stable:
                        print("[LATERAL RAISE FAULT] Torso swung/leaned!", flush=True)
                    self.torso_stable = False
            else:
                self.torso_frames = max(0, self.torso_frames - 1)

            # D. Shoulder Shrug
            if self.baseline_neck_ratio and neck_ratio < (self.baseline_neck_ratio * SHRUG_NECK_RATIO_FACTOR):
                self.shrug_frames += 1
                if self.shrug_frames >= DEBOUNCE_SHRUG:
                    if self.shoulders_down:
                        print("[LATERAL RAISE FAULT] Shoulders shrugged upward!", flush=True)
                    self.shoulders_down = False
            else:
                self.shrug_frames = max(0, self.shrug_frames - 1)

            # E. Wrist Hiking
            if (l_wrist.y < (l_elbow.y - WRIST_HIKE_MARGIN)) or (r_wrist.y < (r_elbow.y - WRIST_HIKE_MARGIN)):
                self.wrist_frames += 1
                if self.wrist_frames >= DEBOUNCE_WRIST:
                    if self.elbows_lead_wrists:
                        print("[LATERAL RAISE FAULT] Wrists hiked above elbows!", flush=True)
                    self.elbows_lead_wrists = False
            else:
                self.wrist_frames = max(0, self.wrist_frames - 1)

            # F. Over-Raise (> 110° abduction or hands way above shoulders)
            wrist_over_shoulder = (
                (l_wrist.y < l_shoulder.y - OVER_RAISE_WRIST_MARGIN)
                or (r_wrist.y < r_shoulder.y - OVER_RAISE_WRIST_MARGIN)
            )
            if max_abduction > MAX_OVER_RAISE_ANGLE or wrist_over_shoulder:
                self.over_raise_frames += 1
                if self.over_raise_frames >= DEBOUNCE_OVER_RAISE:
                    if self.not_over_raised:
                        print(f"[LATERAL RAISE FAULT] Over-raised above shoulder height: max_abd={max_abduction:.1f}°", flush=True)
                    self.not_over_raised = False
            else:
                self.over_raise_frames = max(0, self.over_raise_frames - 1)

            # G. Knee Bounce Warning
            hip_drop_normalized = (current_hip_y - self.baseline_hip_y) / shoulder_width if self.baseline_hip_y else 0.0
            knee_deflection = (
                abs(current_knee_angle - self.baseline_knee_angle)
                if (self.baseline_knee_angle is not None and current_knee_angle is not None) else 0.0
            )
            if (hip_drop_normalized > 0.07 or knee_deflection > 8.0) and self.state == "ASCENDING":
                self.knee_frames += 1
                if self.knee_frames >= 3:
                    self.knee_bounce_warning = True
            else:
                self.knee_frames = max(0, self.knee_frames - 1)

        # ---------------------------------------------------------
        # 3. STATE MACHINE (STRICT RESTING START + REBOUND/STALL/RECOVERY)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_resting_setup:
                self.unlock_frames += 1
                self.locked_repull_frames = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state = "RESTING"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_angle = None
                    self._reset_rep_tracking()
                    self.current_feedback = "Reset complete! Raise BOTH arms out to shoulder height."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor_angle is not None and is_facing_front:
                    self.locked_bent_anchor_angle = max(self.locked_bent_anchor_angle, max_abduction)
                    if (
                        (max_abduction - self.locked_bent_anchor_angle) >= LOCKED_BENT_RECURL_DELTA
                        and max_abduction > ASCENDING_START_ANGLE
                    ):
                        self.locked_repull_frames += 1
                        if self.locked_repull_frames >= DEBOUNCE_LOCKED_REPULL:
                            self.locked_bent_anchor_angle = None
                            self.locked_repull_frames = 0
                            self._start_new_raise(min_abduction, max_abduction, landmarks)
                            started_this_frame = True
                    else:
                        self.locked_repull_frames = max(0, self.locked_repull_frames - 1)

            if not started_this_frame:
                return {
                    "exercise": "Lateral Raise", "state": self.state,
                    "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps, "total_reps": total_reps,
                    "form_score": 0, "feedback": self.current_feedback,
                    "elbow_bend": round(min_elbow_bend, 1), "abduction_angle": round(min_abduction, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        if self.state == "WAITING" and self.is_ready:
            self.state = "RESTING"
            if self.post_rep_timer == 0:
                self.current_feedback = "Raise BOTH arms out to shoulder height!"

        # Initiates ASCENDING strictly from RESTING when max_abduction > 32°
        elif self.state == "RESTING" and max_abduction > ASCENDING_START_ANGLE:
            self._start_new_raise(min_abduction, max_abduction, landmarks)
            started_this_frame = True
            if self.post_rep_timer == 0:
                self.current_feedback = "Raise both dumbbells evenly to shoulder height..."

        # Full ROM requires BOTH arms (min_abduction) to reach shoulder height (>= 68°)
        elif self.state == "ASCENDING" and not started_this_frame and min_abduction >= FULL_RAISE_MIN_ANGLE and self.both_arms_raised:
            self.target_height_reached = True
            self.state = "TOP"
            self.reversal_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Shoulder height reached! Lower slowly under control."

        # Early downward reversal (works for both 2-arm half-reps and 1-arm raises returning down)
        elif (
            self.state == "ASCENDING"
            and not started_this_frame
            and not self.target_height_reached
            and (self.max_single_arm_abduction - max_abduction) > EARLY_REVERSAL_DELTA
        ):
            self.reversal_frames += 1
            if self.reversal_frames >= DEBOUNCE_HALF_REP:
                self.half_raise_reached = True
                self.state = "DESCENDING"
                self.descent_base_abduction = self.max_single_arm_abduction
                self.min_descent_abduction = max_abduction
                self.stall_trough_abduction = max_abduction
                self.stall_frames = 0
                self.rebound_frames = 0
                if not self.both_arms_raised:
                    self.current_feedback = "One arm stayed down! Raise both arms together."
                else:
                    self.current_feedback = "Half rep: Lowering arms early..."
                print(
                    f"[LATERAL RAISE FAULT] Early reversal: min_peak={self.max_abduction:.1f}°, "
                    f"max_peak={self.max_single_arm_abduction:.1f}°",
                    flush=True,
                )

        elif self.state == "TOP" and max_abduction < DESCENDING_START_ANGLE:
            self.state = "DESCENDING"
            self.descent_base_abduction = self.max_single_arm_abduction
            self.min_descent_abduction = max_abduction
            self.stall_trough_abduction = max_abduction
            self.stall_frames = 0
            self.rebound_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Control the weight down..."

        if self.state == "ASCENDING" and not ((self.max_single_arm_abduction - max_abduction) > EARLY_REVERSAL_DELTA):
            self.reversal_frames = max(0, self.reversal_frames - 1)

        if self.state == "DESCENDING":
            self.min_descent_abduction = min(self.min_descent_abduction, max_abduction)
            descended_enough = (self.descent_base_abduction - self.min_descent_abduction) >= RECOVERY_MIN_DESCENT_DELTA
            if not self.target_height_reached and not descended_enough and min_abduction >= FULL_RAISE_MIN_ANGLE and self.both_arms_raised:
                self.target_height_reached = True
                self.state = "TOP"
                self.rebound_frames = 0
                self.stall_frames = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Shoulder height reached! Lower slowly under control."
            else:
                rebounding_up = (
                    (self.descent_base_abduction - self.min_descent_abduction) >= MIN_DESCENT_FOR_PARTIAL_REP
                    and self.min_descent_abduction >= PARTIAL_BOTTOM_REBOUND_MIN_ANGLE
                    and (max_abduction - self.min_descent_abduction) > PARTIAL_BOTTOM_REBOUND_DELTA
                )
                if rebounding_up:
                    self.rebound_frames += 1
                    if self.rebound_frames >= REBOUND_DEBOUNCE:
                        self.full_return_resting = False
                else:
                    self.rebound_frames = max(0, self.rebound_frames - 1)

                if (self.descent_base_abduction - self.min_descent_abduction) >= MIN_DESCENT_FOR_PARTIAL_REP and max_abduction > REP_COMPLETE_ANGLE:
                    if max_abduction <= (self.stall_trough_abduction - LOWERING_STALL_PROGRESS_DEG):
                        self.stall_trough_abduction = max_abduction
                        self.stall_frames = 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= LOWERING_STALL_FRAMES:
                            self.full_return_resting = False
                else:
                    self.stall_frames = 0
                    self.stall_trough_abduction = max_abduction

        # Record NTU-25 skeleton frame during active rep for full-rep ST-GCN evaluation
        if self.rep_started and not started_this_frame and self.state in ["ASCENDING", "TOP", "DESCENDING"]:
            if len(self.frame_buffer) < MAX_REP_FRAMES:
                self.frame_buffer.append(self._extract_body_keypoints(landmarks))

        # Debounced Eccentric Free-Fall Monitor
        if self.rep_started and not started_this_frame and self.state in ["DESCENDING", "ASCENDING"]:
            if self.prev_abduction is not None:
                drop_speed = self.prev_abduction - max_abduction
                if drop_speed > ECCENTRIC_DROP_SPEED_MAX:
                    self.drop_frames += 1
                    if self.drop_frames >= DEBOUNCE_DROP:
                        if self.controlled_descent:
                            print(f"[LATERAL RAISE FAULT] Uncontrolled drop speed: {drop_speed:.1f} deg/frame", flush=True)
                        self.controlled_descent = False
                else:
                    self.drop_frames = max(0, self.drop_frames - 1)
            self.prev_abduction = max_abduction
        elif not started_this_frame:
            self.prev_abduction = None
        else:
            self.prev_abduction = max_abduction

        # ---------------------------------------------------------
        # 4. REP COMPLETION & THREE-TIER EVALUATION
        # ---------------------------------------------------------
        if self.rep_started and not started_this_frame and max_abduction <= REP_COMPLETE_ANGLE:
            self.complete_frames += 1
        else:
            self.complete_frames = 0

        rebounded_without_return = (not self.full_return_resting) and (self.rebound_frames >= REBOUND_DEBOUNCE)
        stalled_finish = (not self.full_return_resting) and (self.stall_frames >= LOWERING_STALL_FRAMES)
        can_complete_phase = self.state in ["DESCENDING", "TOP", "ASCENDING"]

        if self.rep_started and not started_this_frame and can_complete_phase and (
            self.complete_frames >= DEBOUNCE_COMPLETE or rebounded_without_return or stalled_finish
        ):
            if (
                self.max_single_arm_abduction < MIN_VALID_REP_PEAK_ANGLE
                and not self.target_height_reached
                and not self.half_raise_reached
                and self.is_front_view
                and self.full_return_resting
            ):
                self._reset_rep_tracking()
                self.state = "RESTING"
                return {
                    "exercise": "Lateral Raise", "state": self.state,
                    "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps, "total_reps": total_reps,
                    "form_score": 100, "feedback": self.current_feedback,
                    "elbow_bend": round(min_elbow_bend, 1), "abduction_angle": round(min_abduction, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

            is_bad_rep = False
            is_half_rep = False
            reason_msg = self.current_feedback

            if not self.is_front_view:
                reason_msg = "Bad rep: Face the camera directly! Return arms to sides to reset."
                is_bad_rep = True
            elif not self.both_arms_raised:
                reason_msg = "Bad rep: Raise BOTH arms together! Do not lift only one arm."
                is_bad_rep = True
            elif not self.not_over_raised:
                reason_msg = "Bad rep: Raised too high! Stop at shoulder height (90°)."
                is_bad_rep = True
            elif not self.arms_straight_enough:
                reason_msg = "Bad rep: Arms bent too much! Keep a soft bend, do not curl."
                is_bad_rep = True
            elif not self.torso_stable:
                reason_msg = "Bad rep: Do not swing your torso! Keep body steady."
                is_bad_rep = True
            elif not self.shoulders_down:
                reason_msg = "Bad rep: Keep traps relaxed! Do not shrug your shoulders up."
                is_bad_rep = True
            elif not self.elbows_lead_wrists:
                reason_msg = "Bad rep: Lead with your elbows! Do not hike wrists above elbows."
                is_bad_rep = True
            elif not self.controlled_descent:
                reason_msg = "Bad rep: Control the negative! Lower weights slowly."
                is_bad_rep = True
            elif not self.full_return_resting:
                reason_msg = "Bad rep: Incomplete return! Lower both dumbbells back to your sides."
                is_bad_rep = True
            elif not self.target_height_reached:
                reason_msg = "Bad rep: Half rep! Lift both arms all the way to shoulder height."
                is_half_rep = True

            if not is_bad_rep and not self.ml_posture_maintained:
                is_half_rep = False
                reason_msg = "Bad rep: AI flagged poor posture/mechanics."
                is_bad_rep = True

            rebound_data = (
                (min_abduction, max_abduction, landmarks)
                if (rebounded_without_return and is_facing_front and max_abduction > ASCENDING_START_ANGLE)
                else None
            )
            return self._finalize_rep(
                is_bad_rep,
                reason_msg,
                min_elbow_bend,
                min_abduction,
                is_half_rep=is_half_rep,
                return_to_resting_direct=(self.complete_frames >= DEBOUNCE_COMPLETE and is_resting_setup),
                rebound_restart_data=rebound_data,
            )

        # Dynamic Scoring
        form_score = 100 if self.state == "RESTING" else max(0, min(100, int((min_abduction / 70) * 100)))
        if not self.is_front_view: form_score -= 35
        if not self.both_arms_raised: form_score -= 40
        if not self.arms_straight_enough: form_score -= 20
        if not self.torso_stable: form_score -= 20
        if not self.shoulders_down: form_score -= 20
        if not self.elbows_lead_wrists: form_score -= 15
        if not self.controlled_descent: form_score -= 15
        if not self.not_over_raised: form_score -= 20
        if not self.ml_posture_maintained: form_score -= 25
        if self.knee_bounce_warning: form_score -= 10
        if not self.target_height_reached and self.state == "DESCENDING": form_score -= 25
        form_score = max(0, form_score)

        return {
            "exercise": "Lateral Raise", "state": self.state,
            "good_reps": self.good_reps, "bad_reps": self.bad_reps,
            "half_reps": self.half_reps, "total_reps": total_reps,
            "form_score": form_score, "feedback": self.current_feedback,
            "elbow_bend": round(min_elbow_bend, 1), "abduction_angle": round(min_abduction, 1),
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }