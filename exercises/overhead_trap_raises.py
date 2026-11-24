import os
import sys
import traceback
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# =====================================================================
# TRACKER TUNING CONFIGURATION (OVERHEAD TRAP RAISE - FRONT VIEW)
# =====================================================================

# 1. Setup & Starting Guard Parameters
SETUP_MAX_RAISE_ANGLE = 55.0         # Arms/plate resting near hips/thighs in front view[cite: 20]
SETUP_MIN_ELBOW_ANGLE = 125.0        # Arms straight or with a very soft bend at elbows[cite: 20]
SETUP_MIN_FRONT_SHOULDER_SPAN = 0.22 # Minimum normalized shoulder width to confirm facing camera (front view)
SETUP_MIN_READY_FRAMES = 6           # Consecutive frames to confirm READY[cite: 20]
UNLOCK_RESET_FRAMES = 15             # Frames held with plate at hips to clear LOCKED_FAULT (~0.5s)[cite: 20]
MIN_VISIBILITY_THRESHOLD = 1.8       # Minimum upper-body keypoint visibility[cite: 20]
MIN_LANDMARK_VISIBILITY = 0.35       # Minimum active landmark visibility before counting out-of-view
OUT_OF_VIEW_RESET_FRAMES = 15        # Frames out of view before full state reset (survives brief blinks)
REST_EXIT_FRAMES = 14                # Frames leaving resting stance before returning to WAITING
BASELINE_EXPONENTIAL_ALPHA = 0.90    # Moving average weight for baseline
BASELINE_NEW_SAMPLE_WEIGHT = 0.10    # Sample update weight for baseline

# 2. Strict Kinematic & Form Thresholds
MIN_ARM_STRAIGHT_ANGLE = 120.0       # Catches elbow curling/bending cheat while allowing soft elbow bend[cite: 20]
MAX_TORSO_LEAN_DELTA = 5.0           # Max degrees spine can lean/heave sideways or forward from baseline[cite: 20]
ECCENTRIC_DROP_SPEED_MAX = 28.0      # Angular drop speed cutoff (deg/frame) to enforce controlled negative[cite: 20]
EARLY_REVERSAL_DELTA = 12.0          # Drop from max peak to transition into DESCENDING / early reversal[cite: 20]
MAX_WRIST_ASYMMETRY = 0.16           # Max vertical height difference between left and right wrists in front view

# 3. Pull Depth, Half-Rep & Return / Completion Thresholds
ASCENDING_START_ANGLE = 52.0         # Lifting plate away from hips initiates ASCENDING[cite: 20]
MIN_VALID_REP_PEAK_ANGLE = 65.0      # Below 65° is ignored as minor hip/setup adjustment[cite: 20]
HALF_RAISE_MIN_ANGLE = 75.0          # Stopping between 75° and 142° flags Half Rep (Bad Rep)[cite: 20]
FULL_OVERHEAD_MIN_ANGLE = 142.0      # Reaching overhead (>= 142°) confirms full lower-trap lockout[cite: 20]
DESCENDING_TRIGGER_DELTA = 12.0      # Drop from max peak to transition into DESCENDING[cite: 20]
REP_COMPLETE_ANGLE = 55.0            # Returning plate to hip level completes the rep[cite: 20]
MIN_DESCENT_FOR_PARTIAL_REP = 16.0
PARTIAL_BOTTOM_REBOUND_MIN_ANGLE = 65.0
PARTIAL_BOTTOM_REBOUND_DELTA = 12.0
LOWERING_STALL_FRAMES = 24
LOWERING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_RECURL_DELTA = 14.0
RECOVERY_MIN_DESCENT_DELTA = 8.0

# 4. Debounce Frame Thresholds
DEBOUNCE_CURL = 4                    # Frames before flagging bent elbows / arm curling[cite: 20]
DEBOUNCE_VIEW = 3                    # Frames before flagging turned sideways instead of front view
DEBOUNCE_TORSO = 2                   # Frames before flagging spinal sway/lean[cite: 20]
DEBOUNCE_DROP = 2                    # Frames before flagging uncontrolled drop[cite: 20]
DEBOUNCE_HALF_REP = 4                # Consecutive frames dropping before confirming early reversal[cite: 20]
DEBOUNCE_ML_FAULT = 5                # Consecutive frames for ST-GCN fault[cite: 20]
DEBOUNCE_COMPLETE = 2
REBOUND_DEBOUNCE = 3
DEBOUNCE_LOCKED_REPULL = 3

# 5. Full-Rep ST-GCN Settings (Matches plank_core_exercises mask & normalization)
# ST-GCN already ends in Dense(2, activation="softmax") - read probabilities directly (no double softmax)
ML_FAULT_CONFIDENCE_THRESHOLD = 0.82
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30                 # ST-GCN temporal window[cite: 20]
MAX_REP_FRAMES = 600
OVERHEAD_TRAP_RAISES_MASKED_JOINTS = (13, 14, 15, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40        # Post-rep feedback hold frames[cite: 20]

# =====================================================================


class OverheadTrapRaiseTracker:
    def __init__(self):
        self.state = "WAITING"[cite: 20]
        self.good_reps = 0[cite: 20]
        self.bad_reps = 0[cite: 20]
        self.half_reps = 0[cite: 20]

        self.rep_started = False[cite: 20]
        self.overhead_reached = False[cite: 20]
        self.half_raise_reached = False[cite: 20]
        self.start_raise_angle = 45.0
        self.max_raise_angle = 0.0[cite: 20]
        self.min_descent_angle = 180.0
        self.descent_base_angle = 180.0
        self.stall_trough_angle = 180.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_return_resting = True
        self.active_side = None
        self.prev_raise_angle = None[cite: 20]
        self.reversal_frames = 0[cite: 20]

        # Instructor Tripwires (FRONT VIEW - UPPER BODY)
        self.is_front_view = True
        self.arms_straight = True          # Catches bicep curling / excessive elbow bend[cite: 20]
        self.torso_upright = True          # Catches leaning/swaying to heave the plate[cite: 20]
        self.controlled_descent = True     # Catches dropping the plate on the negative[cite: 20]
        self.ml_posture_maintained = True  # ST-GCN posture check (catches shrugging/rounding)[cite: 20]

        self.baseline_torso_angle = None[cite: 20]

        # Last ST-GCN rep evaluation telemetry
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None

        # Debounce counters
        self.curl_frames = 0[cite: 20]
        self.view_frames = 0
        self.torso_frames = 0[cite: 20]
        self.drop_frames = 0[cite: 20]
        self.ml_fault_frames = 0[cite: 20]
        self.out_of_view_frames = 0
        self.rest_exit_frames = 0
        self.ready_frames = 0[cite: 20]
        self.unlock_frames = 0[cite: 20]
        self.locked_bent_anchor_angle = None
        self.locked_repull_frames = 0
        self.post_rep_timer = 0[cite: 20]
        self.is_ready = False[cite: 20]

        self.current_feedback = "Face the camera directly: hold plate at hip level"
        self.mp_pose = mp.solutions.pose[cite: 20]

        # Full-rep NTU-25 skeleton collector (resampled to 30 frames at rep completion)
        self.sequence_length = SEQUENCE_LENGTH[cite: 20]
        self.frame_buffer = []

        # Load TFLite model
        self.interpreter = None[cite: 20]
        model_path = os.path.join("models", "tflite", "st_gcn_overhead_trap_raises.tflite")[cite: 20]
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(
                    f"[TRAP RAISE ST-GCN] Loaded {model_path} | "
                    f"input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}",
                    flush=True,
                )
            except Exception as exc:
                self._log_error("__init__", exc)
                self.interpreter = None
        else:
            print(f"[TRAP RAISE ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _log_error(self, func_name, exc):
        _, _, tb = sys.exc_info()
        frames = traceback.extract_tb(tb) if tb else []
        deepest = frames[-1] if frames else None
        line_no = deepest.lineno if deepest else -1
        src_line = deepest.line if deepest else ""
        print(
            f"[TRAP RAISE ERROR] {func_name} line={line_no} ({type(exc).__name__}): {exc} | code: {src_line}",
            flush=True,
        )

    def _extract_body_keypoints(self, landmarks):
        """Maps MediaPipe 33 landmarks to the NTU-25 skeleton layout."""[cite: 20]
        ntu = np.zeros((25, 3), dtype=np.float32)[cite: 20]

        def xyz(idx):
            lm = landmarks[idx]
            return np.array([lm.x, lm.y, lm.z], dtype=np.float32)[cite: 20]

        ntu[3] = xyz(0)    # Nose[cite: 20]
        ntu[4] = xyz(11)   # Left Shoulder[cite: 20]
        ntu[5] = xyz(13)   # Left Elbow[cite: 20]
        ntu[6] = xyz(15)   # Left Wrist[cite: 20]
        ntu[7] = xyz(19)   # Left Hand/Index[cite: 20]
        ntu[8] = xyz(12)   # Right Shoulder[cite: 20]
        ntu[9] = xyz(14)   # Right Elbow[cite: 20]
        ntu[10] = xyz(16)  # Right Wrist[cite: 20]
        ntu[11] = xyz(20)  # Right Hand/Index[cite: 20]
        ntu[12] = xyz(23)  # Left Hip[cite: 20]
        ntu[13] = xyz(25)  # Left Knee[cite: 20]
        ntu[14] = xyz(27)  # Left Ankle[cite: 20]
        ntu[15] = xyz(31)  # Left Foot[cite: 20]
        ntu[16] = xyz(24)  # Right Hip[cite: 20]
        ntu[17] = xyz(26)  # Right Knee[cite: 20]
        ntu[18] = xyz(28)  # Right Ankle[cite: 20]
        ntu[19] = xyz(32)  # Right Foot[cite: 20]

        ntu[0] = (ntu[12] + ntu[16]) / 2.0  # Base Spine (Mid-Hip)[cite: 20]
        ntu[2] = (ntu[4] + ntu[8]) / 2.0    # Spine Shoulder / Neck (Mid-Shoulder)[cite: 20]
        ntu[1] = (ntu[0] + ntu[2]) / 2.0    # Mid Spine[cite: 20]
        ntu[20] = ntu[2]                    # Chest[cite: 20]

        ntu[21] = xyz(17)  # Left Pinky[cite: 20]
        ntu[22] = xyz(21)  # Left Thumb[cite: 20]
        ntu[23] = xyz(18)  # Right Pinky[cite: 20]
        ntu[24] = xyz(22)  # Right Thumb[cite: 20]
        return ntu[cite: 20]

    def _prepare_stgcn_sequence(self, rep_frames):
        """Resamples full rep to 30 frames (nearest index), applies plank_core mask, and normalizes."""
        n = len(rep_frames)
        if n == 0:
            seq = np.zeros((self.sequence_length, 25, 3), dtype=np.float32)
        else:
            indices = np.linspace(0, n - 1, self.sequence_length, dtype=int)
            seq = np.array([rep_frames[i] for i in indices], dtype=np.float32)

        for j in OVERHEAD_TRAP_RAISES_MASKED_JOINTS:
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
                f"[TRAP RAISE ST-GCN] Shape mismatch: expected={tuple(expected_shape)} actual={tuple(tensor.shape)}",
                flush=True,
            )
        return tensor

    def _evaluate_rep_with_stgcn(self, rep_num):
        """Runs ST-GCN once at rep completion using direct softmax output probabilities."""
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None
        frame_count = len(self.frame_buffer)

        if self.interpreter is None or frame_count < MIN_STGCN_REP_FRAMES:
            print(f"[TRAP RAISE ST-GCN] stgcn=skipped(<{MIN_STGCN_REP_FRAMES} frames)", flush=True)
            return None, None

        try:
            tensor_input = self._prepare_stgcn_sequence(self.frame_buffer)
            self.interpreter.set_tensor(self.input_details[0]["index"], tensor_input)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
            print(f"[DEBUG ST-GCN] out_shape={self.output_details[0]['shape']} out_dtype={self.output_details[0]['dtype']} output_data={output_data}", flush=True)

            if len(output_data) < 2 or not (np.isfinite(output_data[0]) and np.isfinite(output_data[1])):
                print("[TRAP RAISE ST-GCN] stgcn=ERROR", flush=True)
                return None, None

            p_bad = float(output_data[0])
            p_good = float(output_data[1])
            self.last_ml_bad_prob = p_bad
            self.last_ml_good_prob = p_good

            if p_bad >= ML_FAULT_CONFIDENCE_THRESHOLD:
                self.ml_posture_maintained = False
                print(
                    f"[TRAP RAISE ST-GCN] Flagged BAD FORM on full rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[TRAP RAISE ST-GCN] Approved rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            return p_bad, p_good
        except Exception as exc:
            self._log_error("_evaluate_rep_with_stgcn", exc)
            print("[TRAP RAISE ST-GCN] stgcn=ERROR", flush=True)
            return None, None

    def _reset_rep_tracking(self):
        self.rep_started = False
        self.overhead_reached = False
        self.half_raise_reached = False
        self.start_raise_angle = 45.0
        self.max_raise_angle = 0.0
        self.min_descent_angle = 180.0
        self.descent_base_angle = 180.0
        self.stall_trough_angle = 180.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_return_resting = True
        self.active_side = None
        self.prev_raise_angle = None
        self.reversal_frames = 0

        self.is_front_view = True
        self.arms_straight = True
        self.torso_upright = True
        self.controlled_descent = True
        self.ml_posture_maintained = True

        self.curl_frames = 0
        self.view_frames = 0
        self.torso_frames = 0
        self.drop_frames = 0
        self.ml_fault_frames = 0

        self.frame_buffer = []

    def _start_new_raise(self, side_key, raise_angle, landmarks):
        """Cleanly initializes a new ASCENDING trap raise strictly from RESTING or LOCKED_FAULT."""
        self._reset_rep_tracking()
        self.state = "ASCENDING"
        self.rep_started = True
        self.active_side = side_key
        self.start_raise_angle = raise_angle
        self.max_raise_angle = raise_angle
        self.prev_raise_angle = raise_angle
        if len(self.frame_buffer) < MAX_REP_FRAMES:
            self.frame_buffer.append(self._extract_body_keypoints(landmarks))

    def _finalize_rep(
        self,
        is_bad_rep,
        reason_msg,
        elbow_angle,
        raise_angle,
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
            reason_msg = "Bad rep: AI flagged shoulder shrugging or posture breakdown."

        if is_bad_rep or is_half_rep:
            self.bad_reps += 1
            self.current_feedback = reason_msg
            print(
                f"[TRAP RAISE REP #{rep_num} -> BAD REP] "
                f"Reason: {self.current_feedback} | {ml_str} | "
                f"max_raise={self.max_raise_angle:.1f}°, elbow={elbow_angle:.1f}°",
                flush=True,
            )
            if rebound_restart_data is not None:
                r_side, r_raise, r_landmarks = rebound_restart_data
                self._start_new_raise(r_side, r_raise, r_landmarks)
                self.unlock_frames = 0
                self.locked_bent_anchor_angle = None
            else:
                self._reset_rep_tracking()
                if force_waiting:
                    self.state = "WAITING"
                    self.is_ready = False
                    self.ready_frames = 0
                    self.locked_bent_anchor_angle = None
                elif return_to_resting_direct:
                    self.state = "RESTING"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_angle = None
                else:
                    self.state = "LOCKED_FAULT"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_angle = raise_angle
                    self.locked_repull_frames = 0
        else:
            self.good_reps += 1
            self.current_feedback = "Excellent Overhead Trap Raise! Great overhead arc and trap control."
            print(
                f"[TRAP RAISE REP #{rep_num} -> GOOD REP] "
                f"Reason: {self.current_feedback} | {ml_str} | "
                f"max_raise={self.max_raise_angle:.1f}°, elbow={elbow_angle:.1f}°",
                flush=True,
            )
            self.state = "RESTING"
            self.locked_bent_anchor_angle = None
            self._reset_rep_tracking()

        self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
        total_reps = self.good_reps + self.bad_reps + self.half_reps
        form_score = 100 if self.state == "RESTING" else 0
        return {
            "exercise": "Overhead Trap Raise", "state": self.state,
            "good_reps": self.good_reps, "bad_reps": self.bad_reps,
            "half_reps": self.half_reps, "total_reps": total_reps,
            "form_score": form_score, "feedback": self.current_feedback,
            "elbow_angle": round(elbow_angle, 1), "raise_angle": round(raise_angle, 1),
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
                "exercise": "Overhead Trap Raise", "state": self.state,
                "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                "half_reps": self.half_reps, "total_reps": total_reps,
                "form_score": form_score, "feedback": self.current_feedback,
                "elbow_angle": 0.0, "raise_angle": 0.0,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

    def _process_frame_inner(self, landmarks):
        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        total_reps = self.good_reps + self.bad_reps + self.half_reps

        if landmarks is None or len(landmarks) < 33:
            self.out_of_view_frames += 1
            self.prev_raise_angle = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self.max_raise_angle >= MIN_VALID_REP_PEAK_ANGLE:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Moved out of camera frame mid-rep! Hold plate at hip level to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.ready_frames = 0
            form_score = 100 if self.state == "RESTING" else 0
            return {
                "exercise": "Overhead Trap Raise", "state": self.state,
                "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                "half_reps": self.half_reps, "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Face the camera directly: show full upper body and hips",
                "elbow_angle": 0.0, "raise_angle": 0.0,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        l_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value][cite: 20]
        r_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value][cite: 20]
        l_elbow = landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value][cite: 20]
        r_elbow = landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW.value][cite: 20]
        l_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value][cite: 20]
        r_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value][cite: 20]
        l_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value][cite: 20]
        r_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value][cite: 20]

        l_vis = sum([l_shoulder.visibility, l_elbow.visibility, l_wrist.visibility, l_hip.visibility])[cite: 20]
        r_vis = sum([r_shoulder.visibility, r_elbow.visibility, r_wrist.visibility, r_hip.visibility])[cite: 20]

        if max(l_vis, r_vis) < MIN_VISIBILITY_THRESHOLD:
            self.out_of_view_frames += 1
            self.prev_raise_angle = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self.max_raise_angle >= MIN_VALID_REP_PEAK_ANGLE:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Left camera view mid-rep! Hold plate at hip level to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.ready_frames = 0
            form_score = 100 if self.state == "RESTING" else 0
            return {
                "exercise": "Overhead Trap Raise", "state": self.state,
                "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                "half_reps": self.half_reps, "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Face the camera directly: show full upper body and hips",
                "elbow_angle": 0.0, "raise_angle": 0.0,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        self.out_of_view_frames = 0

        if self.rep_started and self.active_side in ("left", "right"):
            use_right = (self.active_side == "right")
        else:
            use_right = (r_vis > l_vis)
        side_key = "right" if use_right else "left"

        active_shoulder = r_shoulder if use_right else l_shoulder
        active_elbow = r_elbow if use_right else l_elbow
        active_wrist = r_wrist if use_right else l_wrist
        active_hip = r_hip if use_right else l_hip

        # Front-view joint angles (both arms tracked for bilateral front-view check)
        l_raise_angle = calculate_angle(l_hip, l_shoulder, l_elbow)
        r_raise_angle = calculate_angle(r_hip, r_shoulder, r_elbow)
        l_elbow_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
        r_elbow_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)

        raise_angle = max(l_raise_angle, r_raise_angle)
        elbow_angle = min(l_elbow_angle, r_elbow_angle)

        # Front-view camera facing check (wide normalized shoulder span = facing camera)
        torso_len = np.hypot(active_shoulder.x - active_hip.x, active_shoulder.y - active_hip.y) or 0.40
        shoulder_span_x = abs(l_shoulder.x - r_shoulder.x)
        shoulder_span_ratio = shoulder_span_x / torso_len
        is_front = shoulder_span_ratio >= SETUP_MIN_FRONT_SHOULDER_SPAN

        # Frontal / lateral spine sway angle (0° = vertical upright)
        mid_shoulder_x = 0.5 * (l_shoulder.x + r_shoulder.x)
        mid_hip_x = 0.5 * (l_hip.x + r_hip.x)
        dx_spine = abs(mid_shoulder_x - mid_hip_x)
        dy_spine = max(abs(0.5 * (l_shoulder.y + r_shoulder.y) - 0.5 * (l_hip.y + r_hip.y)), 0.10)
        spine_tilt_deg = float(np.degrees(np.arctan2(dx_spine, dy_spine)))

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Front View, Plate at Hips, Arms Extended)
        # ---------------------------------------------------------
        is_resting_arms = (
            is_front
            and (raise_angle < SETUP_MAX_RAISE_ANGLE)
            and (elbow_angle > SETUP_MIN_ELBOW_ANGLE)
        )

        if is_resting_arms:
            self.ready_frames += 1
            self.rest_exit_frames = 0
            if self.baseline_torso_angle is None:
                self.baseline_torso_angle = spine_tilt_deg
            elif not self.rep_started:
                self.baseline_torso_angle = (
                    BASELINE_EXPONENTIAL_ALPHA * self.baseline_torso_angle
                    + BASELINE_NEW_SAMPLE_WEIGHT * spine_tilt_deg
                )

            if self.ready_frames > SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.ready_frames = max(0, self.ready_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer = []
            if not is_front:
                feedback_msg = "Face the camera directly (front view required)"
            elif elbow_angle <= SETUP_MIN_ELBOW_ANGLE:
                feedback_msg = "Extend your arms (keep only a soft bend in elbows)"
            else:
                feedback_msg = "Hold weight at hip level to start"

            return {
                "exercise": "Overhead Trap Raise", "state": self.state,
                "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                "half_reps": self.half_reps, "total_reps": total_reps,
                "form_score": 0, "feedback": feedback_msg,
                "elbow_angle": round(elbow_angle, 1), "raise_angle": round(raise_angle, 1),
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        if self.state == "RESTING" and not is_resting_arms:
            self.rest_exit_frames += 1
            if self.rest_exit_frames >= REST_EXIT_FRAMES:
                self.state = "WAITING"
                self.is_ready = False
                self.ready_frames = 0
                self.rest_exit_frames = 0
                self._reset_rep_tracking()
                return {
                    "exercise": "Overhead Trap Raise", "state": self.state,
                    "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps, "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": "Face the camera directly: hold plate at hip level",
                    "elbow_angle": round(elbow_angle, 1), "raise_angle": round(raise_angle, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        # ---------------------------------------------------------
        # 2. KINEMATIC TRIPWIRES (2-FRAME CONFIRMED MAX RAISE)
        # ---------------------------------------------------------
        confirmed_high_raise = (
            max(raise_angle, self.prev_raise_angle)
            if (self.rep_started and self.prev_raise_angle is not None)
            else raise_angle
        )

        if self.rep_started and self.state in ["ASCENDING", "TOP", "DESCENDING"]:
            # A. Elbow Bending / Bicep Curling Cheat
            if elbow_angle < MIN_ARM_STRAIGHT_ANGLE:
                self.curl_frames += 1
                if self.curl_frames >= DEBOUNCE_CURL:
                    if self.arms_straight:
                        print(
                            f"[TRAP RAISE FAULT] Excessive elbow bend / curl cheat: elbow_angle={elbow_angle:.1f}° "
                            f"(min={MIN_ARM_STRAIGHT_ANGLE}°)",
                            flush=True,
                        )
                    self.arms_straight = False
            else:
                self.curl_frames = max(0, self.curl_frames - 1)

            # B. Front View Profile Tripwire
            if not is_front:
                self.view_frames += 1
                if self.view_frames >= DEBOUNCE_VIEW:
                    if self.is_front_view:
                        print(
                            f"[TRAP RAISE FAULT] Lost front view: shoulder_span_ratio={shoulder_span_ratio:.2f} "
                            f"(min={SETUP_MIN_FRONT_SHOULDER_SPAN})",
                            flush=True,
                        )
                    self.is_front_view = False
            else:
                self.view_frames = max(0, self.view_frames - 1)

            # C. Lateral / Frontal Spine Lean & Heave Check
            if self.baseline_torso_angle is not None:
                spine_delta = abs(spine_tilt_deg - self.baseline_torso_angle)
                if spine_delta > MAX_TORSO_LEAN_DELTA:
                    self.torso_frames += 1
                    if self.torso_frames >= DEBOUNCE_TORSO:
                        if self.torso_upright:
                            print(
                                f"[TRAP RAISE FAULT] Torso leaned/heaved: spine_delta={spine_delta:.1f}° "
                                f"(max={MAX_TORSO_LEAN_DELTA}°)",
                                flush=True,
                            )
                        self.torso_upright = False
                else:
                    self.torso_frames = max(0, self.torso_frames - 1)

            self.max_raise_angle = max(self.max_raise_angle, confirmed_high_raise)

        # ---------------------------------------------------------
        # 3. STATE MACHINE (STRICT RESTING START + REBOUND/STALL/RECOVERY)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_resting_arms:
                self.unlock_frames += 1
                self.locked_repull_frames = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state = "RESTING"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_angle = None
                    self._reset_rep_tracking()
                    self.current_feedback = "Reset complete! Engage scapula and raise overhead."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor_angle is not None and is_front:
                    self.locked_bent_anchor_angle = max(self.locked_bent_anchor_angle, raise_angle)
                    if (
                        (raise_angle - self.locked_bent_anchor_angle) >= LOCKED_BENT_RECURL_DELTA
                        and raise_angle > ASCENDING_START_ANGLE
                    ):
                        self.locked_repull_frames += 1
                        if self.locked_repull_frames >= DEBOUNCE_LOCKED_REPULL:
                            self.locked_bent_anchor_angle = None
                            self.locked_repull_frames = 0
                            self._start_new_raise(side_key, raise_angle, landmarks)
                            started_this_frame = True
                    else:
                        self.locked_repull_frames = max(0, self.locked_repull_frames - 1)

            if not started_this_frame:
                return {
                    "exercise": "Overhead Trap Raise", "state": self.state,
                    "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps, "total_reps": total_reps,
                    "form_score": 0, "feedback": self.current_feedback,
                    "elbow_angle": round(elbow_angle, 1), "raise_angle": round(raise_angle, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        if self.state == "WAITING" and self.is_ready:
            self.state = "RESTING"
            if self.post_rep_timer == 0:
                self.current_feedback = "Pull shoulders down/back and raise plate overhead!"

        # Step 4: Initiate Smooth Overhead Arc strictly from RESTING
        elif self.state == "RESTING" and raise_angle > ASCENDING_START_ANGLE:
            self._start_new_raise(side_key, raise_angle, landmarks)
            started_this_frame = True
            if self.post_rep_timer == 0:
                self.current_feedback = "Lift plate in a smooth arc all the way overhead..."

        # Step 5: Full Overhead Lockout & Trap Squeeze (>= 142°)
        elif self.state == "ASCENDING" and not started_this_frame and confirmed_high_raise >= FULL_OVERHEAD_MIN_ANGLE:
            self.overhead_reached = True
            self.state = "TOP"
            self.reversal_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Squeeze lower/middle traps at the top! Lower slowly."

        # Premature Reversal (Half Rep Branch: Stopped before reaching overhead)
        elif (
            self.state == "ASCENDING"
            and not started_this_frame
            and not self.overhead_reached
            and (self.max_raise_angle - raise_angle) > DESCENDING_TRIGGER_DELTA
        ):
            self.reversal_frames += 1
            if self.reversal_frames >= DEBOUNCE_HALF_REP:
                if self.max_raise_angle >= HALF_RAISE_MIN_ANGLE:
                    self.half_raise_reached = True
                self.state = "DESCENDING"
                self.descent_base_angle = self.max_raise_angle
                self.min_descent_angle = raise_angle
                self.stall_trough_angle = raise_angle
                self.stall_frames = 0
                self.rebound_frames = 0
                self.current_feedback = "Incomplete overhead height! Lowering early..."
                print(
                    f"[TRAP RAISE FAULT] Early reversal before overhead lockout: max_raise={self.max_raise_angle:.1f}° "
                    f"(required={FULL_OVERHEAD_MIN_ANGLE}°)",
                    flush=True,
                )

        # Step 6: Lower Under Control from TOP
        elif self.state == "TOP" and (self.max_raise_angle - raise_angle) > DESCENDING_TRIGGER_DELTA:
            self.state = "DESCENDING"
            self.descent_base_angle = self.max_raise_angle
            self.min_descent_angle = raise_angle
            self.stall_trough_angle = raise_angle
            self.stall_frames = 0
            self.rebound_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Fight the weight on the way down to hip level..."

        if self.state == "ASCENDING" and not ((self.max_raise_angle - raise_angle) > DESCENDING_TRIGGER_DELTA):
            self.reversal_frames = max(0, self.reversal_frames - 1)

        if self.state == "DESCENDING":
            self.min_descent_angle = min(self.min_descent_angle, raise_angle)
            descended_enough = (self.descent_base_angle - self.min_descent_angle) >= RECOVERY_MIN_DESCENT_DELTA
            if not self.overhead_reached and not descended_enough and confirmed_high_raise >= FULL_OVERHEAD_MIN_ANGLE:
                self.overhead_reached = True
                self.state = "TOP"
                self.rebound_frames = 0
                self.stall_frames = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Squeeze lower/middle traps at the top! Lower slowly."
            else:
                rebounding_up = (
                    (self.descent_base_angle - self.min_descent_angle) >= MIN_DESCENT_FOR_PARTIAL_REP
                    and self.min_descent_angle >= PARTIAL_BOTTOM_REBOUND_MIN_ANGLE
                    and (raise_angle - self.min_descent_angle) > PARTIAL_BOTTOM_REBOUND_DELTA
                )
                if rebounding_up:
                    self.rebound_frames += 1
                    if self.rebound_frames >= REBOUND_DEBOUNCE:
                        self.full_return_resting = False
                else:
                    self.rebound_frames = max(0, self.rebound_frames - 1)

                if (self.descent_base_angle - self.min_descent_angle) >= MIN_DESCENT_FOR_PARTIAL_REP and raise_angle > REP_COMPLETE_ANGLE:
                    if raise_angle <= (self.stall_trough_angle - LOWERING_STALL_PROGRESS_DEG):
                        self.stall_trough_angle = raise_angle
                        self.stall_frames = 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= LOWERING_STALL_FRAMES:
                            self.full_return_resting = False
                else:
                    self.stall_frames = 0
                    self.stall_trough_angle = raise_angle

        # Record NTU-25 skeleton frame during active rep for full-rep ST-GCN evaluation
        if self.rep_started and not started_this_frame and self.state in ["ASCENDING", "TOP", "DESCENDING"]:
            if len(self.frame_buffer) < MAX_REP_FRAMES:
                self.frame_buffer.append(self._extract_body_keypoints(landmarks))

        # Eccentric drop speed monitor (Step 6: Lower under control)
        if self.rep_started and not started_this_frame and self.state in ["DESCENDING", "ASCENDING"]:
            if self.prev_raise_angle is not None:
                drop_speed = self.prev_raise_angle - raise_angle
                if drop_speed > ECCENTRIC_DROP_SPEED_MAX:
                    self.drop_frames += 1
                    if self.drop_frames >= DEBOUNCE_DROP:
                        if self.controlled_descent:
                            print(
                                f"[TRAP RAISE FAULT] Uncontrolled drop speed: {drop_speed:.1f} deg/frame "
                                f"(max={ECCENTRIC_DROP_SPEED_MAX})",
                                flush=True,
                            )
                        self.controlled_descent = False
                else:
                    self.drop_frames = max(0, self.drop_frames - 1)
            self.prev_raise_angle = raise_angle
        elif not started_this_frame:
            self.prev_raise_angle = None
        else:
            self.prev_raise_angle = raise_angle

        # ---------------------------------------------------------
        # 4. REP COMPLETION & THREE-TIER EVALUATION
        # ---------------------------------------------------------
        if self.rep_started and not started_this_frame and raise_angle <= REP_COMPLETE_ANGLE:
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
                self.max_raise_angle < MIN_VALID_REP_PEAK_ANGLE
                and not self.overhead_reached
                and not self.half_raise_reached
                and self.is_front_view
                and self.arms_straight
                and self.torso_upright
                and self.full_return_resting
            ):
                self._reset_rep_tracking()
                self.state = "RESTING"
                return {
                    "exercise": "Overhead Trap Raise", "state": self.state,
                    "good_reps": self.good_reps, "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps, "total_reps": total_reps,
                    "form_score": 100, "feedback": self.current_feedback,
                    "elbow_angle": round(elbow_angle, 1), "raise_angle": round(raise_angle, 1),
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

            is_bad_rep = False
            is_half_rep = False
            reason_msg = self.current_feedback

            if not self.is_front_view:
                reason_msg = "Bad rep: Face the camera directly! Do not turn sideways."
                is_bad_rep = True
            elif not self.arms_straight:
                reason_msg = "Bad rep: Keep arms straight (or soft bend only)! Do not curl weight."
                is_bad_rep = True
            elif not self.torso_upright:
                reason_msg = "Bad rep: Keep core braced and spine tall! Do not lean/sway."
                is_bad_rep = True
            elif not self.controlled_descent:
                reason_msg = "Bad rep: Control the negative! Lower the plate slowly to hips."
                is_bad_rep = True
            elif not self.full_return_resting:
                reason_msg = "Bad rep: Incomplete return! Lower the plate back to hip level."
                is_bad_rep = True
            elif not self.overhead_reached:
                if self.max_raise_angle >= HALF_RAISE_MIN_ANGLE or self.half_raise_reached:
                    reason_msg = "Bad rep: Half rep! Lift the plate all the way overhead."
                    is_half_rep = True
                else:
                    reason_msg = "Bad rep: Raise was too shallow! Lift plate all the way overhead."
                    is_bad_rep = True

            if not is_bad_rep and not self.ml_posture_maintained:
                is_half_rep = False
                reason_msg = "Bad rep: AI flagged shoulder shrugging or posture breakdown."
                is_bad_rep = True

            rebound_data = (
                (side_key, raise_angle, landmarks)
                if (rebounded_without_return and is_front and raise_angle > ASCENDING_START_ANGLE)
                else None
            )
            return self._finalize_rep(
                is_bad_rep,
                reason_msg,
                elbow_angle,
                raise_angle,
                is_half_rep=is_half_rep,
                return_to_resting_direct=(self.complete_frames >= DEBOUNCE_COMPLETE and is_resting_arms),
                rebound_restart_data=rebound_data,
            )

        # Dynamic Scoring
        form_score = 100 if self.state == "RESTING" else max(0, min(100, int((raise_angle / 145) * 100)))
        if not self.arms_straight: form_score -= 40
        if not self.is_front_view: form_score -= 40
        if not self.torso_upright: form_score -= 30
        if not self.controlled_descent: form_score -= 20
        if not self.ml_posture_maintained: form_score -= 30
        if not self.overhead_reached and self.state == "DESCENDING": form_score -= 30
        form_score = max(0, form_score)

        return {
            "exercise": "Overhead Trap Raise", "state": self.state,
            "good_reps": self.good_reps, "bad_reps": self.bad_reps,
            "half_reps": self.half_reps, "total_reps": total_reps,
            "form_score": form_score, "feedback": self.current_feedback,
            "elbow_angle": round(elbow_angle, 1), "raise_angle": round(raise_angle, 1),
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }