import os
import sys
import traceback
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# =====================================================================
# TRACKER TUNING CONFIGURATION (DEADLIFT - SAGITTAL VIEW, FLOOR START)
# =====================================================================

# 1. Setup & Starting Guard Parameters
SETUP_BOTTOM_MAX_HINGE_ANGLE = 125.0 # Hips & knees hinged down holding the bar at the bottom
SETUP_WRIST_KNEE_MARGIN = 0.03       # Wrists at or below knee level at setup
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.42 # Side profile ratio
SETUP_MIN_READY_FRAMES = 8           # Consecutive frames in bottom setup to confirm READY
UNLOCK_RESET_FRAMES = 15             # Frames held in bottom setup to clear LOCKED_FAULT (~0.5s)
MIN_VISIBILITY_THRESHOLD = 2.0       # Minimum keypoint visibility
MIN_LANDMARK_VISIBILITY = 0.35       # Minimum active landmark visibility before counting out-of-view
OUT_OF_VIEW_RESET_FRAMES = 15        # Frames out of view before full state reset (survives brief blinks)
REST_EXIT_FRAMES = 14                # Frames leaving bottom setup while resting before returning to WAITING

# 2. Strict Kinematic & Form Thresholds
MIN_SPINE_ANGLE = 130.0              # Lumbar/thoracic spinal rounding cutoff
MIN_KNEE_SQUAT_ANGLE = 85.0          # Dropping hips way below knees (squat cheat)
MAX_HINGE_KNEE_LOCKOUT_ANGLE = 162.0 # Stiff-leg fault: knees locked straight (>= 162°) while torso is hinged
HINGE_PHASE_MAX_HIP_ANGLE = 135.0    # Hip angle below which torso is considered hinged forward
MAX_LOCKOUT_TORSO_SLANT_DEG = 12.0   # Max torso slant from vertical (0° = straight vertical) at top lockout
MAX_BAR_DRIFT_RATIO = 0.65           # Wrist forward drift relative to ankle line / torso length
MAX_HEEL_LIFT_DELTA = 0.045          # Ankle lift off baseline indicating heel rise
ECCENTRIC_DROP_SPEED_MAX = 28.0      # Free-fall descent cutoff (deg/frame)
EARLY_REVERSAL_DELTA = 7.0           # Early downward drop before reaching standing lockout

# 3. Pull Depth, Half-Rep & Return / Completion Thresholds
ASCENDING_START_HINGE_ANGLE = 128.0  # Rising above this from bottom initiates ASCENDING (the pull)
HALF_LOCKOUT_MIN_HINGE_ANGLE = 138.0 # Pulling past 138° but short of 152° awards half rep
TOP_LOCKOUT_HINGE_ANGLE = 152.0      # Standing tall lockout angle required for full rep credit
TOP_KNEE_MIN_ANGLE = 158.0           # Knees extended at top lockout
TOP_HIP_MIN_ANGLE = 155.0            # Hips extended at top lockout
DESCENDING_START_HINGE_ANGLE = 145.0 # Hinging below this from TOP transitions to DESCENDING
REP_COMPLETE_HINGE_ANGLE = 125.0     # Returning bar to bottom position evaluates rep completion
MIN_VALID_REP_HINGE_DELTA = 14.0     # Minimum hinge rise above start to count as a real rep attempt
MIN_DESC_FOR_PARTIAL_REP = 16.0
PARTIAL_BOTTOM_REBOUND_MAX_HINGE = 142.0
PARTIAL_BOTTOM_REBOUND_DELTA = 10.0
DESCENDING_STALL_FRAMES = 24
DESCENDING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_REPULL_DELTA = 14.0
RECOVERY_MIN_DESC_DELTA = 8.0

# 4. Debounce Frame Thresholds
DEBOUNCE_PROFILE = 4
DEBOUNCE_BACK = 4
DEBOUNCE_SQUAT = 4
DEBOUNCE_KNEE_LOCK = 3               # Frames before flagging locked knees during hinged pull/descent
DEBOUNCE_SLANT = 3                   # Frames before flagging slanted/non-vertical torso at lockout
DEBOUNCE_DRIFT = 4
DEBOUNCE_HEEL = 3
DEBOUNCE_DROP = 2
DEBOUNCE_BOTTOM_COMPLETE = 2
DEBOUNCE_HALF_REP = 3
DEBOUNCE_ML_FAULT = 5
REBOUND_DEBOUNCE = 3
DEBOUNCE_LOCKED_REPULL = 3

# 5. Full-Rep ST-GCN Settings (Matches prepare_fit3d_data.py plank_core_exercises mask)
# ST-GCN already ends in Dense(2, activation="softmax") - read probabilities directly (no double softmax)
ML_FAULT_CONFIDENCE_THRESHOLD = 0.82
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
MAX_REP_FRAMES = 600
DEADLIFT_MASKED_JOINTS = (13, 14, 15, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40

# =====================================================================


class DeadliftTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = 0
        self.bad_reps = 0
        self.half_reps = 0

        self.rep_started = False
        self.lockout_reached = False
        self.half_lockout_reached = False
        self.start_hinge_angle = 125.0
        self.max_hinge_angle = 0.0
        self.max_descending_hinge = 0.0
        self.descending_base_hinge = 0.0
        self.stall_trough_hinge = 180.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.full_return_bottom = True
        self.active_side = None

        # Biomechanical Tripwires (SAGITTAL / SIDE VIEW)
        self.is_side_view = True
        self.back_neutral = True
        self.not_squatted = True
        self.not_stiff_legged = True
        self.vertical_lockout = True
        self.bar_path_close = True
        self.heels_flat = True
        self.controlled_descent = True
        self.ml_posture_maintained = True

        # Last ST-GCN rep evaluation telemetry
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None

        # Debounce & Lifecycle counters
        self.profile_frames = 0
        self.back_frames = 0
        self.squat_frames = 0
        self.knee_lock_frames = 0
        self.slant_frames = 0
        self.drift_frames = 0
        self.heel_frames = 0
        self.drop_frames = 0
        self.reversal_frames = 0
        self.ml_fault_frames = 0
        self.out_of_view_frames = 0
        self.rest_exit_frames = 0
        self.setup_frames = 0
        self.bottom_complete_frames = 0
        self.unlock_frames = 0
        self.locked_bent_anchor_hinge = None
        self.locked_repull_frames = 0
        self.post_rep_timer = 0

        self.prev_hinge_angle = None
        self.baseline_ankle_y = None
        self.is_ready = False

        self.current_feedback = "Stand sideways, hinge down with soft knees and grip the bar"
        self.mp_pose = mp.solutions.pose

        # Full-rep NTU-25 skeleton collector (resampled to 30 frames at rep completion)
        self.sequence_length = SEQUENCE_LENGTH
        self.frame_buffer = []

        # Load TFLite model
        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_deadlift.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(
                    f"[DEADLIFT ST-GCN] Loaded {model_path} | "
                    f"input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}",
                    flush=True,
                )
            except Exception as exc:
                self._log_error("__init__", exc)
                self.interpreter = None
        else:
            print(f"[DEADLIFT ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _log_error(self, func_name, exc):
        _, _, tb = sys.exc_info()
        frames = traceback.extract_tb(tb) if tb else []
        deepest = frames[-1] if frames else None
        line_no = deepest.lineno if deepest else -1
        src_line = deepest.line if deepest else ""
        print(
            f"[DEADLIFT ERROR] {func_name} line={line_no} ({type(exc).__name__}): {exc} | code: {src_line}",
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

        for j in DEADLIFT_MASKED_JOINTS:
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
                f"[DEADLIFT ST-GCN] Shape mismatch: expected={tuple(expected_shape)} actual={tuple(tensor.shape)}",
                flush=True,
            )
        return tensor

    def _evaluate_rep_with_stgcn(self, rep_num):
        """Runs ST-GCN once at rep completion using direct softmax output probabilities."""
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None
        frame_count = len(self.frame_buffer)

        if self.interpreter is None or frame_count < MIN_STGCN_REP_FRAMES:
            print(f"[DEADLIFT ST-GCN] stgcn=skipped(<{MIN_STGCN_REP_FRAMES} frames)", flush=True)
            return None, None

        try:
            tensor_input = self._prepare_stgcn_sequence(self.frame_buffer)
            self.interpreter.set_tensor(self.input_details[0]["index"], tensor_input)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
            print(f"[DEBUG ST-GCN] out_shape={self.output_details[0]['shape']} out_dtype={self.output_details[0]['dtype']} output_data={output_data}", flush=True)

            if len(output_data) < 2 or not (np.isfinite(output_data[0]) and np.isfinite(output_data[1])):
                print("[DEADLIFT ST-GCN] stgcn=ERROR", flush=True)
                return None, None

            p_bad = float(output_data[0])
            p_good = float(output_data[1])
            self.last_ml_bad_prob = p_bad
            self.last_ml_good_prob = p_good

            if p_bad >= ML_FAULT_CONFIDENCE_THRESHOLD:
                self.ml_posture_maintained = False
                print(
                    f"[DEADLIFT ST-GCN] Flagged BAD FORM on full rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[DEADLIFT ST-GCN] Approved rep ({frame_count} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            return p_bad, p_good
        except Exception as exc:
            self._log_error("_evaluate_rep_with_stgcn", exc)
            print("[DEADLIFT ST-GCN] stgcn=ERROR", flush=True)
            return None, None

    def _reset_rep_tracking(self):
        self.rep_started = False
        self.lockout_reached = False
        self.half_lockout_reached = False
        self.start_hinge_angle = 125.0
        self.max_hinge_angle = 0.0
        self.max_descending_hinge = 0.0
        self.descending_base_hinge = 0.0
        self.stall_trough_hinge = 180.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.full_return_bottom = True
        self.active_side = None
        self.bottom_complete_frames = 0
        self.reversal_frames = 0
        self.prev_hinge_angle = None

        self.is_side_view = True
        self.back_neutral = True
        self.not_squatted = True
        self.not_stiff_legged = True
        self.vertical_lockout = True
        self.bar_path_close = True
        self.heels_flat = True
        self.controlled_descent = True
        self.ml_posture_maintained = True

        self.profile_frames = 0
        self.back_frames = 0
        self.squat_frames = 0
        self.knee_lock_frames = 0
        self.slant_frames = 0
        self.drift_frames = 0
        self.heel_frames = 0
        self.drop_frames = 0
        self.ml_fault_frames = 0

        self.frame_buffer = []

    def _start_new_pull(self, side_key, hinge_angle, landmarks):
        """Cleanly initializes a new ASCENDING deadlift rep strictly from BOTTOM_SETUP or LOCKED_FAULT."""
        self._reset_rep_tracking()
        self.state = "ASCENDING"
        self.rep_started = True
        self.active_side = side_key
        self.start_hinge_angle = hinge_angle
        self.max_hinge_angle = hinge_angle
        self.prev_hinge_angle = hinge_angle
        if len(self.frame_buffer) < MAX_REP_FRAMES:
            self.frame_buffer.append(self._extract_body_keypoints(landmarks))

    def _finalize_rep(
        self,
        is_bad_rep,
        reason_msg,
        hip_angle,
        knee_angle,
        is_half_rep=False,
        return_to_bottom_direct=False,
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
            reason_msg = "Bad rep: AI flagged spinal curvature or kinetic breakdown."

        if is_bad_rep:
            self.bad_reps += 1
            self.current_feedback = reason_msg
            print(
                f"[DEADLIFT REP #{rep_num} -> BAD REP] reason={self.current_feedback} | "
                f"{ml_str} | max_hinge_angle={self.max_hinge_angle:.1f}°",
                flush=True,
            )
            if rebound_restart_data is not None:
                r_side, r_hinge, r_landmarks = rebound_restart_data
                self._start_new_pull(r_side, r_hinge, r_landmarks)
                self.unlock_frames = 0
                self.locked_bent_anchor_hinge = None
            else:
                self._reset_rep_tracking()
                if force_waiting:
                    self.state = "WAITING"
                    self.is_ready = False
                    self.setup_frames = 0
                    self.locked_bent_anchor_hinge = None
                elif return_to_bottom_direct:
                    self.state = "BOTTOM_SETUP"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_hinge = None
                else:
                    self.state = "LOCKED_FAULT"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_hinge = hinge_angle
                    self.locked_repull_frames = 0
        elif is_half_rep:
            self.half_reps += 1
            self.current_feedback = reason_msg
            print(
                f"[DEADLIFT REP #{rep_num} -> HALF REP] reason={self.current_feedback} | "
                f"{ml_str} | max_hinge_angle={self.max_hinge_angle:.1f}°",
                flush=True,
            )
            self.state = "BOTTOM_SETUP"
            self.locked_bent_anchor_hinge = None
            self._reset_rep_tracking()
        else:
            self.good_reps += 1
            self.current_feedback = "Great deadlift! Clean vertical lockout."
            print(
                f"[DEADLIFT REP #{rep_num} -> GOOD REP] reason={self.current_feedback} | "
                f"{ml_str} | max_hinge_angle={self.max_hinge_angle:.1f}°",
                flush=True,
            )
            self.state = "BOTTOM_SETUP"
            self.locked_bent_anchor_hinge = None
            self._reset_rep_tracking()

        self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
        total_reps = self.good_reps + self.bad_reps + self.half_reps
        form_score = 100 if self.state == "BOTTOM_SETUP" else 0
        return {
            "exercise": "Deadlift",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "hip_angle": round(hip_angle, 1),
            "knee_angle": round(knee_angle, 1),
            "depth_reached": self.lockout_reached,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        try:
            return self._process_frame_inner(landmarks)
        except Exception as exc:
            self._log_error("process_frame", exc)
            total_reps = self.good_reps + self.bad_reps + self.half_reps
            form_score = 100 if self.state == "BOTTOM_SETUP" else 0
            return {
                "exercise": "Deadlift",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback,
                "hip_angle": 0.0,
                "knee_angle": 0.0,
                "depth_reached": self.lockout_reached,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

    def _process_frame_inner(self, landmarks):
        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        total_reps = self.good_reps + self.bad_reps + self.half_reps

        if landmarks is None or len(landmarks) < 33:
            self.out_of_view_frames += 1
            self.prev_hinge_angle = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and (self.max_hinge_angle - self.start_hinge_angle) >= MIN_VALID_REP_HINGE_DELTA:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Moved out of camera frame mid-rep! Hold bottom setup to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.setup_frames = 0
            form_score = 100 if self.state == "BOTTOM_SETUP" else 0
            return {
                "exercise": "Deadlift",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Show full side profile of working body",
                "hip_angle": 0.0,
                "knee_angle": 0.0,
                "depth_reached": self.lockout_reached,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        l_ear = landmarks[self.mp_pose.PoseLandmark.LEFT_EAR.value]
        r_ear = landmarks[self.mp_pose.PoseLandmark.RIGHT_EAR.value]
        l_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        r_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        l_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value]
        r_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value]
        l_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value]
        r_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE.value]
        l_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value]
        r_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE.value]
        l_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value]
        r_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]

        l_vis = sum([l_shoulder.visibility, l_hip.visibility, l_knee.visibility, l_ankle.visibility])
        r_vis = sum([r_shoulder.visibility, r_hip.visibility, r_knee.visibility, r_ankle.visibility])

        if max(l_vis, r_vis) < MIN_VISIBILITY_THRESHOLD:
            self.out_of_view_frames += 1
            self.prev_hinge_angle = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and (self.max_hinge_angle - self.start_hinge_angle) >= MIN_VALID_REP_HINGE_DELTA:
                    return self._finalize_rep(
                        True,
                        "Bad rep: Left camera view mid-rep! Hold bottom setup to reset.",
                        0.0,
                        0.0,
                        force_waiting=True,
                    )
                self._reset_rep_tracking()
                self.state = "WAITING"
                self.is_ready = False
                self.setup_frames = 0
            form_score = 100 if self.state == "BOTTOM_SETUP" else 0
            return {
                "exercise": "Deadlift",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": form_score,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Show full side profile of working body",
                "hip_angle": 0.0,
                "knee_angle": 0.0,
                "depth_reached": self.lockout_reached,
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
        active_hip = r_hip if use_right else l_hip
        active_knee = r_knee if use_right else l_knee
        active_ankle = r_ankle if use_right else l_ankle
        active_wrist = r_wrist if use_right else l_wrist

        knee_angle = calculate_angle(active_hip, active_knee, active_ankle)
        hip_angle = calculate_angle(active_shoulder, active_hip, active_knee)
        spine_angle = calculate_angle(active_ear, active_shoulder, active_hip)
        hinge_angle = (hip_angle + knee_angle) / 2.0

        # Torso Vertical Tilt (0° = perfectly vertical upright, >12° = slanted forward or leaning/hyperextending back)
        dx_torso = abs(active_shoulder.x - active_hip.x)
        dy_torso = max(abs(active_hip.y - active_shoulder.y), 0.05)
        torso_vertical_tilt_deg = np.degrees(np.arctan2(dx_torso, dy_torso))
        is_torso_vertical = torso_vertical_tilt_deg <= MAX_LOCKOUT_TORSO_SLANT_DEG

        torso_len = np.hypot(active_shoulder.x - active_hip.x, active_shoulder.y - active_hip.y) or 0.40
        shoulder_span_x = abs(l_shoulder.x - r_shoulder.x)
        shoulder_span_ratio = shoulder_span_x / torso_len
        is_side = shoulder_span_ratio < SETUP_MAX_SHOULDER_SPAN_RATIO

        # Bottom Starting Position Check (Hinged down holding the bar, knees bent between 85° and 162°)
        is_at_bottom = (
            (hinge_angle <= SETUP_BOTTOM_MAX_HINGE_ANGLE)
            or (active_wrist.y >= (active_knee.y - SETUP_WRIST_KNEE_MARGIN) and hinge_angle < 140.0)
        )
        is_knee_locked_in_hinge = knee_angle >= MAX_HINGE_KNEE_LOCKOUT_ANGLE
        is_bottom_setup = (
            is_side
            and is_at_bottom
            and (knee_angle >= MIN_KNEE_SQUAT_ANGLE)
            and (not is_knee_locked_in_hinge)
        )

        # Top Standing Lockout Check (Must be fully extended AND vertical with no slant)
        is_joints_extended = (
            (hinge_angle >= TOP_LOCKOUT_HINGE_ANGLE)
            or ((knee_angle >= TOP_KNEE_MIN_ANGLE) and (hip_angle >= TOP_HIP_MIN_ANGLE))
        )
        is_top_locked = is_joints_extended and is_torso_vertical

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Hold Bottom Deadlift Position to Start)
        # ---------------------------------------------------------
        if is_bottom_setup:
            self.setup_frames += 1
            self.rest_exit_frames = 0
            if self.baseline_ankle_y is None:
                self.baseline_ankle_y = active_ankle.y
            else:
                self.baseline_ankle_y = 0.90 * self.baseline_ankle_y + 0.10 * active_ankle.y

            if self.setup_frames > SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.setup_frames = max(0, self.setup_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer = []
            if not is_side:
                feedback_msg = "Turn sideways to camera (side view)"
            elif knee_angle < MIN_KNEE_SQUAT_ANGLE:
                feedback_msg = "Raise hips slightly (do not deep-squat the setup)"
            elif is_at_bottom and is_knee_locked_in_hinge:
                feedback_msg = "Bend your knees slightly (do not lock knees in setup)"
            else:
                feedback_msg = "Hinge down with soft knees and hold the bar at the bottom to begin"
            return {
                "exercise": "Deadlift",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": 0,
                "feedback": feedback_msg,
                "hip_angle": round(hip_angle, 1),
                "knee_angle": round(knee_angle, 1),
                "depth_reached": False,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        if self.state == "BOTTOM_SETUP" and not is_bottom_setup:
            self.rest_exit_frames += 1
            if self.rest_exit_frames >= REST_EXIT_FRAMES:
                self.state = "WAITING"
                self.is_ready = False
                self.setup_frames = 0
                self.rest_exit_frames = 0
                self._reset_rep_tracking()
                return {
                    "exercise": "Deadlift",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": "Stand sideways, hinge down with soft knees and grip the bar",
                    "hip_angle": round(hip_angle, 1),
                    "knee_angle": round(knee_angle, 1),
                    "depth_reached": False,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        # ---------------------------------------------------------
        # 2. KINEMATIC FORM TRIPWIRES (2-FRAME CONFIRMED EXTREMA)
        # ---------------------------------------------------------
        confirmed_high_hinge = (
            max(hinge_angle, self.prev_hinge_angle)
            if (self.rep_started and self.prev_hinge_angle is not None)
            else hinge_angle
        )

        if self.rep_started and self.state in ["ASCENDING", "TOP", "DESCENDING"]:
            # 0. Side View Check
            if not is_side:
                self.profile_frames += 1
                if self.profile_frames >= DEBOUNCE_PROFILE:
                    if self.is_side_view:
                        print(
                            f"[DEADLIFT FAULT] Lost side view: shoulder_span_ratio={shoulder_span_ratio:.2f} "
                            f"(max={SETUP_MAX_SHOULDER_SPAN_RATIO}), frames={self.profile_frames}",
                            flush=True,
                        )
                    self.is_side_view = False
            else:
                self.profile_frames = max(0, self.profile_frames - 1)

            # A. Back Rounding Check
            if spine_angle < MIN_SPINE_ANGLE:
                self.back_frames += 1
                if self.back_frames >= DEBOUNCE_BACK:
                    if self.back_neutral:
                        print(
                            f"[DEADLIFT FAULT] Back rounded: spine_angle={spine_angle:.1f}° "
                            f"(min={MIN_SPINE_ANGLE}°), frames={self.back_frames}",
                            flush=True,
                        )
                    self.back_neutral = False
            else:
                self.back_frames = max(0, self.back_frames - 1)

            # B. Squat Cheat Check
            if knee_angle < MIN_KNEE_SQUAT_ANGLE:
                self.squat_frames += 1
                if self.squat_frames >= DEBOUNCE_SQUAT:
                    if self.not_squatted:
                        print(
                            f"[DEADLIFT FAULT] Squat cheat detected: knee_angle={knee_angle:.1f}° "
                            f"(min={MIN_KNEE_SQUAT_ANGLE}°), frames={self.squat_frames}",
                            flush=True,
                        )
                    self.not_squatted = False
            else:
                self.squat_frames = max(0, self.squat_frames - 1)

            # C. Stiff-Leg / Early Knee Lockout Fault
            if hip_angle < HINGE_PHASE_MAX_HIP_ANGLE and knee_angle >= MAX_HINGE_KNEE_LOCKOUT_ANGLE:
                self.knee_lock_frames += 1
                if self.knee_lock_frames >= DEBOUNCE_KNEE_LOCK:
                    if self.not_stiff_legged:
                        print(
                            f"[DEADLIFT FAULT] Knees locked out during hinge (stiff-leg pull): "
                            f"knee_angle={knee_angle:.1f}° (max={MAX_HINGE_KNEE_LOCKOUT_ANGLE}°) while hip_angle={hip_angle:.1f}°",
                            flush=True,
                        )
                    self.not_stiff_legged = False
            else:
                self.knee_lock_frames = max(0, self.knee_lock_frames - 1)

            # D. Non-Vertical / Slanted Lockout Fault
            if (hip_angle >= 150.0 and knee_angle >= 155.0) and not is_torso_vertical:
                self.slant_frames += 1
                if self.slant_frames >= DEBOUNCE_SLANT:
                    if self.vertical_lockout:
                        print(
                            f"[DEADLIFT FAULT] Slanted lockout (not vertical): "
                            f"torso_vertical_tilt={torso_vertical_tilt_deg:.1f}° (max={MAX_LOCKOUT_TORSO_SLANT_DEG}°), "
                            f"hip_angle={hip_angle:.1f}°, knee_angle={knee_angle:.1f}°",
                            flush=True,
                        )
                    self.vertical_lockout = False
            else:
                self.slant_frames = max(0, self.slant_frames - 1)

            # E. Bar Drift Check
            wrist_drift = abs(active_wrist.x - active_ankle.x) / torso_len
            if wrist_drift > MAX_BAR_DRIFT_RATIO:
                self.drift_frames += 1
                if self.drift_frames >= DEBOUNCE_DRIFT:
                    if self.bar_path_close:
                        print(
                            f"[DEADLIFT FAULT] Bar drifted forward: wrist_drift={wrist_drift:.2f} "
                            f"(max={MAX_BAR_DRIFT_RATIO}), frames={self.drift_frames}",
                            flush=True,
                        )
                    self.bar_path_close = False
            else:
                self.drift_frames = max(0, self.drift_frames - 1)

            # F. Heel Lift Check
            if self.baseline_ankle_y and (self.baseline_ankle_y - active_ankle.y) > MAX_HEEL_LIFT_DELTA:
                self.heel_frames += 1
                if self.heel_frames >= DEBOUNCE_HEEL:
                    if self.heels_flat:
                        heel_lift = self.baseline_ankle_y - active_ankle.y
                        print(
                            f"[DEADLIFT FAULT] Heels lifted off floor: heel_lift={heel_lift:.3f} "
                            f"(max={MAX_HEEL_LIFT_DELTA}), frames={self.heel_frames}",
                            flush=True,
                        )
                    self.heels_flat = False
            else:
                self.heel_frames = max(0, self.heel_frames - 1)

            self.max_hinge_angle = max(self.max_hinge_angle, confirmed_high_hinge)

        # ---------------------------------------------------------
        # 3. STATE MACHINE (STRICT BOTTOM_SETUP START + REBOUND/STALL/RECOVERY)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_bottom_setup:
                self.unlock_frames += 1
                self.locked_repull_frames = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state = "BOTTOM_SETUP"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_hinge = None
                    self._reset_rep_tracking()
                    self.current_feedback = "Reset complete! Drive through heels and stand tall."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor_hinge is not None and is_side:
                    self.locked_bent_anchor_hinge = max(self.locked_bent_anchor_hinge, hinge_angle)
                    if (
                        (hinge_angle - self.locked_bent_anchor_hinge) >= LOCKED_BENT_REPULL_DELTA
                        and hinge_angle > ASCENDING_START_HINGE_ANGLE
                    ):
                        self.locked_repull_frames += 1
                        if self.locked_repull_frames >= DEBOUNCE_LOCKED_REPULL:
                            self.locked_bent_anchor_hinge = None
                            self.locked_repull_frames = 0
                            self._start_new_pull(side_key, hinge_angle, landmarks)
                            started_this_frame = True
                    else:
                        self.locked_repull_frames = max(0, self.locked_repull_frames - 1)

            if not started_this_frame:
                return {
                    "exercise": "Deadlift",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": self.current_feedback,
                    "hip_angle": round(hip_angle, 1),
                    "knee_angle": round(knee_angle, 1),
                    "depth_reached": False,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        if self.state == "WAITING" and self.is_ready:
            self.state = "BOTTOM_SETUP"
            if self.post_rep_timer == 0:
                self.current_feedback = "Drive through heels and pull the bar up!"

        # Pull initiation strictly from BOTTOM_SETUP via _start_new_pull
        elif self.state == "BOTTOM_SETUP" and hinge_angle > ASCENDING_START_HINGE_ANGLE:
            self._start_new_pull(side_key, hinge_angle, landmarks)
            started_this_frame = True
            self.bottom_complete_frames = 0
            self.reversal_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Drive hips forward, keep bar close to shins..."

        # Full Standing Vertical Lockout Reached at Top
        elif self.state == "ASCENDING" and not started_this_frame and is_top_locked:
            self.lockout_reached = True
            self.state = "TOP"
            self.reversal_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Vertical lockout reached! Hinge hips back to lower the bar."

        # Early Downward Reversal before Lockout (Half Rep / Incomplete Lockout)
        elif self.state == "ASCENDING" and not started_this_frame and not self.lockout_reached and (self.max_hinge_angle - hinge_angle) > EARLY_REVERSAL_DELTA:
            self.reversal_frames += 1
            if self.reversal_frames >= DEBOUNCE_HALF_REP:
                if self.max_hinge_angle >= HALF_LOCKOUT_MIN_HINGE_ANGLE:
                    self.half_lockout_reached = True
                self.state = "DESCENDING"
                self.descending_base_hinge = self.max_hinge_angle
                self.max_descending_hinge = hinge_angle
                self.stall_trough_hinge = hinge_angle
                self.stall_frames = 0
                self.rebound_frames = 0
                self.current_feedback = "Incomplete lockout! Lowering before standing vertically..."
                print(
                    f"[DEADLIFT FAULT] Early downward reversal before vertical lockout: "
                    f"max_hinge_angle={self.max_hinge_angle:.1f}°, torso_tilt={torso_vertical_tilt_deg:.1f}°",
                    flush=True,
                )

        # Normal Descent from Top Lockout
        elif self.state == "TOP" and hinge_angle < DESCENDING_START_HINGE_ANGLE:
            self.state = "DESCENDING"
            self.descending_base_hinge = self.max_hinge_angle
            self.max_descending_hinge = hinge_angle
            self.stall_trough_hinge = hinge_angle
            self.stall_frames = 0
            self.rebound_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Control the bar back down past your knees..."

        if self.state == "ASCENDING" and not ((self.max_hinge_angle - hinge_angle) > EARLY_REVERSAL_DELTA):
            self.reversal_frames = max(0, self.reversal_frames - 1)

        if self.state == "DESCENDING":
            self.max_descending_hinge = max(self.max_descending_hinge, hinge_angle)
            descended_enough = (self.descending_base_hinge - hinge_angle) >= RECOVERY_MIN_DESC_DELTA
            if not self.lockout_reached and not descended_enough and is_top_locked:
                self.lockout_reached = True
                self.state = "TOP"
                self.rebound_frames = 0
                self.stall_frames = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Vertical lockout reached! Hinge hips back to lower the bar."
            else:
                rebounding_up = (
                    (self.descending_base_hinge - hinge_angle) >= MIN_DESC_FOR_PARTIAL_REP
                    and hinge_angle >= PARTIAL_BOTTOM_REBOUND_MAX_HINGE
                    and (hinge_angle - self.stall_trough_hinge) > PARTIAL_BOTTOM_REBOUND_DELTA
                )
                if rebounding_up:
                    self.rebound_frames += 1
                    if self.rebound_frames >= REBOUND_DEBOUNCE:
                        self.full_return_bottom = False
                else:
                    self.rebound_frames = max(0, self.rebound_frames - 1)

                if (self.descending_base_hinge - hinge_angle) >= MIN_DESC_FOR_PARTIAL_REP and not is_at_bottom:
                    if hinge_angle <= (self.stall_trough_hinge - DESCENDING_STALL_PROGRESS_DEG):
                        self.stall_trough_hinge = hinge_angle
                        self.stall_frames = 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= DESCENDING_STALL_FRAMES:
                            self.full_return_bottom = False
                else:
                    self.stall_frames = 0
                    self.stall_trough_hinge = hinge_angle

        # Record NTU-25 skeleton frame during active rep for full-rep ST-GCN evaluation
        if self.rep_started and not started_this_frame and self.state in ["DESCENDING", "TOP", "ASCENDING"]:
            if len(self.frame_buffer) < MAX_REP_FRAMES:
                self.frame_buffer.append(self._extract_body_keypoints(landmarks))

        # Eccentric drop detector (monitors lowering speed)
        if self.rep_started and not started_this_frame and self.state in ["DESCENDING", "TOP"]:
            if self.prev_hinge_angle is not None:
                drop_speed = self.prev_hinge_angle - hinge_angle
                if drop_speed > ECCENTRIC_DROP_SPEED_MAX:
                    self.drop_frames += 1
                    if self.drop_frames >= DEBOUNCE_DROP:
                        if self.controlled_descent:
                            print(
                                f"[DEADLIFT FAULT] Uncontrolled descent speed: {drop_speed:.1f} deg/frame "
                                f"(max={ECCENTRIC_DROP_SPEED_MAX})",
                                flush=True,
                            )
                        self.controlled_descent = False
                else:
                    self.drop_frames = max(0, self.drop_frames - 1)
            self.prev_hinge_angle = hinge_angle
        elif not started_this_frame:
            self.prev_hinge_angle = None
        else:
            self.prev_hinge_angle = hinge_angle

        # ---------------------------------------------------------
        # 4. REP COMPLETION & THREE-TIER EVALUATION
        # ---------------------------------------------------------
        if self.rep_started and not started_this_frame and is_at_bottom and hinge_angle <= REP_COMPLETE_HINGE_ANGLE:
            self.bottom_complete_frames += 1
        else:
            self.bottom_complete_frames = 0

        rebounded_without_return = (not self.full_return_bottom) and (self.rebound_frames >= REBOUND_DEBOUNCE)
        stalled_finish = (not self.full_return_bottom) and (self.stall_frames >= DESCENDING_STALL_FRAMES)
        can_complete_phase = self.state in ["DESCENDING", "TOP", "ASCENDING"]

        if self.rep_started and not started_this_frame and can_complete_phase and (
            self.bottom_complete_frames >= DEBOUNCE_BOTTOM_COMPLETE or rebounded_without_return or stalled_finish
        ):
            if (
                (self.max_hinge_angle - self.start_hinge_angle) < MIN_VALID_REP_HINGE_DELTA
                and not self.lockout_reached
                and not self.half_lockout_reached
                and self.is_side_view
                and self.full_return_bottom
            ):
                self._reset_rep_tracking()
                self.state = "BOTTOM_SETUP"
                return {
                    "exercise": "Deadlift",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 100,
                    "feedback": self.current_feedback,
                    "hip_angle": round(hip_angle, 1),
                    "knee_angle": round(knee_angle, 1),
                    "depth_reached": self.lockout_reached,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

            is_bad_rep = False
            is_half_rep = False
            reason_msg = self.current_feedback

            if not self.is_side_view:
                reason_msg = "Bad rep: Stand sideways to camera! Hold bottom setup to reset."
                is_bad_rep = True
            elif not self.not_stiff_legged:
                reason_msg = "Bad rep: Knees locked out early! Bend knees and drive legs & hips together."
                is_bad_rep = True
            elif not self.vertical_lockout:
                reason_msg = "Bad rep: Slanted lockout! Stand straight vertical at the top (do not lean back or slant)."
                is_bad_rep = True
            elif not self.back_neutral:
                reason_msg = "Bad rep: Back rounded! Keep spine flat and chest proud."
                is_bad_rep = True
            elif not self.not_squatted:
                reason_msg = "Bad rep: You squatted! Push hips back instead of dropping them."
                is_bad_rep = True
            elif not self.bar_path_close:
                reason_msg = "Bad rep: Bar drifted away! Keep weights close to shins."
                is_bad_rep = True
            elif not self.heels_flat:
                reason_msg = "Bad rep: Keep heels planted flat on floor."
                is_bad_rep = True
            elif not self.controlled_descent:
                reason_msg = "Bad rep: Control the negative! Lower weights with control."
                is_bad_rep = True
            elif not self.full_return_bottom:
                reason_msg = "Bad rep: Incomplete return! Lower weights all the way back to bottom setup."
                is_bad_rep = True
            elif not self.lockout_reached:
                if self.max_hinge_angle >= HALF_LOCKOUT_MIN_HINGE_ANGLE or self.half_lockout_reached:
                    reason_msg = "Half rep: Incomplete lockout! Stand all the way vertical at the top."
                    is_half_rep = True
                else:
                    reason_msg = "Bad rep: Pull was too shallow! Drive hips to full vertical lockout."
                    is_bad_rep = True

            if not is_bad_rep and not self.ml_posture_maintained:
                is_half_rep = False
                reason_msg = "Bad rep: AI flagged spinal curvature or kinetic breakdown."
                is_bad_rep = True

            rebound_data = (
                (side_key, hinge_angle, landmarks)
                if (rebounded_without_return and is_side and hinge_angle > ASCENDING_START_HINGE_ANGLE)
                else None
            )
            return self._finalize_rep(
                is_bad_rep,
                reason_msg,
                hip_angle,
                knee_angle,
                is_half_rep=is_half_rep,
                return_to_bottom_direct=(self.bottom_complete_frames >= DEBOUNCE_BOTTOM_COMPLETE and is_bottom_setup),
                rebound_restart_data=rebound_data,
            )

        # Dynamic Scoring (100% when BOTTOM_SETUP; hinge/fault score otherwise)
        if self.state == "BOTTOM_SETUP":
            form_score = 100
        else:
            form_score = max(0, min(100, int((hinge_angle - 105) / 47 * 100)))
        if not self.is_side_view: form_score -= 35
        if not self.not_stiff_legged: form_score -= 30
        if not self.vertical_lockout: form_score -= 30
        if not self.back_neutral: form_score -= 30
        if not self.not_squatted: form_score -= 25
        if not self.bar_path_close: form_score -= 20
        if not self.heels_flat: form_score -= 20
        if not self.controlled_descent: form_score -= 20
        if not self.ml_posture_maintained: form_score -= 25
        if not self.lockout_reached and self.state == "DESCENDING": form_score -= 30
        form_score = max(0, form_score)

        return {
            "exercise": "Deadlift",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "hip_angle": round(hip_angle, 1),
            "knee_angle": round(knee_angle, 1),
            "depth_reached": self.lockout_reached,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }