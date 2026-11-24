import os
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# =====================================================================
# TRACKER TUNING CONFIGURATION (CONCENTRATION CURL - FRONT VIEW + ST-GCN)
# =====================================================================
# Architecture Split:
#   - Kinematics: Setup guard (front view, seated with knees in frame),
#                 unilateral arm detection (auto-locks whichever extended arm
#                 curls while ignoring the static bracing arm on the other leg),
#                 masked-joint seated identity (ST-GCN masks hips/legs, so
#                 kinematics enforces staying seated), foreshortening-proof
#                 ROM (elbow angle + wrist height above elbow), and explainable
#                 elbow-lift / sway / outward-drift diagnostics.
#   - ST-GCN:     Primary Good Form vs. Bad Form judge on the full rep
#                 (elbow lifting off inner thigh, shoulder heave, curl breakdown).

# 1. Setup & Starting Guard (Front / Slight 3/4 View, Seated, Extended Working Arm)
SETUP_MIN_SHOULDER_SPAN_RATIO = 0.48     # Must face camera at setup (front / slight oblique >= 0.48)
ACTIVE_MIN_SHOULDER_SPAN_RATIO = 0.36    # Mid-rep hysteresis (allows natural torso angle without false side flags)
SETUP_MAX_SEATED_THIGH_DROP = 0.72       # Seated check at setup: (knee.y - hip.y) / torso_height (standing > 0.85)
ACTIVE_MAX_SEATED_THIGH_DROP = 0.80      # Mid-rep seated hysteresis
MAX_SEATED_KNEE_ANGLE = 138.0            # When ankle is visible, bent knee <= 138° confirms seated
SETUP_ELBOW_MIN_ANGLE = 130.0            # Working arm hanging extended down inside thigh (>= 130°)
SETUP_ARM_WRIST_BELOW_ELBOW = 0.15       # Working arm must hang downward (wrist.y - elbow.y >= 0.15 * upper_arm_len)
SETUP_MIN_READY_FRAMES = 5               # Consecutive frames seated with an armed hanging arm
UNLOCK_RESET_FRAMES = 4                  # Fast reset (~0.13s) with arm extended to clear LOCKED_FAULT
MIN_VISIBILITY_THRESHOLD = 1.8           # Minimum summed 4-joint visibility for an arm (shoulder, elbow, wrist, hip)
EAR_VISIBILITY_THRESHOLD = 0.35          # Only check trap shrug when ear is clearly visible
OUT_OF_VIEW_RESET_FRAMES = 15            # Frames out of view before full reset (survives 1-frame blinks)
REST_EXIT_FRAMES = 18                    # Frames standing up / turning away while resting to exit cleanly
BASELINE_EXPONENTIAL_ALPHA = 0.85
BASELINE_NEW_SAMPLE_WEIGHT = 0.15

# 2. Form Diagnostics & Extreme Safety Nets (Non-Muting: ST-GCN Leads Form!)
# Mild/moderate elbow lift, swing, outward drift, torso heave, shrug, or fast drop -> enriches ST-GCN or coaches
ADVISORY_ELBOW_LIFT_RATIO = 0.16         # Upward elbow unpinning from baseline / upper_arm_len
EXTREME_ELBOW_LIFT_RATIO = 0.36          # Severe elbow lifted off thigh safety net
ADVISORY_UPPER_ARM_SWING_DEG = 20.0      # Upper-arm tilt change from pinned baseline (deg)
EXTREME_UPPER_ARM_SWING_DEG = 38.0       # Severe elbow swing away from thigh safety net
EXTREME_MIN_VERTICAL_DROP_RATIO = 0.12   # Severe elbow raised to shoulder level safety net
ADVISORY_OUTWARD_WRIST_RATIO = 0.35      # Wrist drifting noticeably OUTWARD away from midline (fixed sign bug!)
EXTREME_OUTWARD_WRIST_RATIO = 0.65       # Severe lateral/outward curl cheat safety net
ADVISORY_TORSO_SWAY_DELTA = 0.22         # Torso lateral rock/heave change from seated baseline / torso_height
EXTREME_TORSO_SWAY_DELTA = 0.42          # Severe torso heave/rocking safety net
ADVISORY_SHRUG_EAR_RATIO = 0.72          # Scale-invariant ear-to-shoulder shrink reminder (trap shrug)
ADVISORY_ECCENTRIC_DROP_SPEED = 30.0     # Fast lowering speed (deg/frame) -> coaching reminder
ADVISORY_WRIST_DROP_MIN = 0.06           # Corroborates physical downward wrist drop / torso_height

# 3. Curl ROM, Foreshortening-Proof Peak & Incomplete-Extension Thresholds (Phase Logic)
CURL_START_ELBOW_ANGLE = 122.0           # Flexing below 122° initiates CURLING (8° hysteresis below 130°)
MIN_VALID_REP_FLEXION_ANGLE = 112.0      # Ignore minor resting arm twitches (> 112°)
FULL_CURL_PEAK_ANGLE = 72.0              # Peak elbow angle for full contraction (<= 72°)
MIN_TOP_WRIST_ABOVE_ELBOW_RATIO = 0.22   # Foreshortening guard: wrist must actually rise ABOVE elbow at peak!
HALF_CURL_THRESHOLD_ANGLE = 104.0        # Stopping <= 104° short of full contraction flags Half Rep (Bad Rep)
LOWERING_START_ELBOW_ANGLE = 82.0        # Opening past 82° transitions TOP -> LOWERING
LOWERING_MIN_RISE_DELTA = 8.0            # Must open >= 8° off min_elbow_angle before TOP -> LOWERING
EARLY_REVERSAL_DELTA = 12.0              # Sustained downward reversal before full contraction enters LOWERING
REP_COMPLETE_ELBOW_ANGLE = 130.0         # Full arm extension hanging inside thigh completes rep
DEBOUNCE_COMPLETE = 2                    # 2 consecutive extension frames prevent 1-frame jitter finish
MIN_DESCENT_FOR_PARTIAL_REP = 18.0       # Minimum downward elbow opening (deg) to count as a real lowering
PARTIAL_BOTTOM_REBOUND_MIN_ANGLE = 90.0  # Catches bouncy top-half curls without full bottom extension
PARTIAL_BOTTOM_REBOUND_DELTA = 14.0      # Sustained re-curl > 14° from confirmed lowering max
PARTIAL_BOTTOM_REBOUND_RISE_MIN = 0.05   # Wrist physically rising confirms re-curl
DEBOUNCE_BOTTOM_REBOUND = 3              # Consecutive frames to confirm partial-bottom re-curl
LOWERING_STALL_FRAMES = 26               # Holding half-bent (~0.85s) without extending -> BAD REP
LOWERING_STALL_PROGRESS_DEG = 4.0        # Extending >= 4° resets stall timer (safe for slow negatives)
LOCKED_BENT_RECURL_DELTA = 14.0          # Re-curling from bent-arm stall immediately starts next rep
DEBOUNCE_LOCKED_RECURL = 3               # Frames to confirm a new curl straight from bent-arm stall

# 4. Debounce Frame Thresholds
DEBOUNCE_PROFILE = 4                     # Frames before flagging lost front view
DEBOUNCE_SEATED = 4                      # Frames before flagging standing up (masked in ST-GCN!)
DEBOUNCE_DIAG = 4                        # Frames for mild elbow lift / outward drift / sway / shrug diagnostics
DEBOUNCE_EXTREME = 5                     # Frames for severe breakdown safety nets
DEBOUNCE_DROP = 3                        # Corroborated frames for fast-descent coaching reminder
DEBOUNCE_HALF_REP = 4                    # Frames before confirming early downward reversal

# 5. Full-Rep ST-GCN Settings (Matches prepare_raw_video.py upper_body_exercises)
# ST-GCN already ends in Dense(2, activation="softmax") — read probabilities directly (NO double softmax!)
ML_FAULT_CONFIDENCE_THRESHOLD = 0.82
MIN_STGCN_REP_FRAMES = 4
SEQUENCE_LENGTH = 30
# Matches prepare_raw_video.py upper_body_exercises mask (hips, knees, ankles, feet zeroed)
CONCENTRATION_CURL_MASKED_JOINTS = (0, 12, 13, 14, 15, 16, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40

# =====================================================================


class ConcentrationCurlTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = 0
        self.bad_reps = 0
        self.half_reps = 0                 # Kept at 0 for API compatibility (half reps count as bad reps)

        self.rep_started = False
        self.peak_contraction_reached = False
        self.half_curl_reached = False
        self.min_elbow_angle = 180.0
        self.max_elbow_lift_ratio = 0.0
        self.max_upper_arm_swing = 0.0
        self.max_torso_sway_delta = 0.0
        self.max_lowering_elbow = 0.0
        self.lowering_base_elbow = 180.0
        self.max_lowering_wrist_y = 0.0
        self.stall_peak_elbow = 0.0
        self.stall_frames = 0
        self.reversal_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_extension_bottom = True

        # Unilateral Front-View Arm Tracking: independently arms LEFT and RIGHT hanging arms
        # so the static bracing arm resting on the opposite thigh never steals tracking!
        self.active_side = None            # "LEFT" or "RIGHT" locked during an active rep
        self.last_active_side = None       # Remembered for display & LOCKED_FAULT recovery
        self.left_armed_frames = 0
        self.right_armed_frames = 0

        # Identity, Masked-Joint & Extreme Safety Tripwires
        self.is_front_view = True
        self.stayed_seated = True          # Required because ST-GCN masks hips, knees, ankles, feet!
        self.extreme_elbow_unpin = False   # Severe elbow lifted off thigh safety net
        self.extreme_outward_curl = False  # Severe lateral/outward curl cheat safety net
        self.extreme_torso_sway = False    # Severe torso heave safety net
        self.ml_posture_maintained = True  # Primary Good/Bad Form judge driven by ST-GCN

        # Diagnostic & Coaching Signals (enrich ST-GCN verdict OR coach on approved reps)
        self.mild_elbow_lift_warning = False
        self.mild_outward_path_warning = False
        self.mild_torso_sway_warning = False
        self.mild_shrug_warning = False
        self.fast_descent_warning = False

        # Last ST-GCN rep evaluation telemetry
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None

        # Per-Side Scale-Invariant Anatomical Baselines (calibrated at resting extended hang)
        self.baselines = {
            "LEFT": {"ear_ratio": None, "tilt": None, "elbow_drop": None, "torso_x": None},
            "RIGHT": {"ear_ratio": None, "tilt": None, "elbow_drop": None, "torso_x": None},
        }

        # Debounce & Lifecycle Counters
        self.profile_frames = 0
        self.seated_frames = 0
        self.elbow_diag_frames = 0
        self.extreme_elbow_frames = 0
        self.outward_diag_frames = 0
        self.extreme_outward_frames = 0
        self.torso_diag_frames = 0
        self.extreme_torso_frames = 0
        self.shrug_frames = 0
        self.drop_frames = 0

        self.prev_elbow_angle = None
        self.prev_wrist_y = None
        self.ready_frames = 0
        self.unlock_frames = 0
        self.locked_bent_anchor_elbow = None
        self.locked_recurl_frames = 0
        self.out_of_view_frames = 0
        self.rest_exit_frames = 0
        self.post_rep_timer = 0
        self.is_ready = False

        self.current_feedback = "Sit facing camera, brace elbow on inner thigh, let working arm hang down"
        self.mp_pose = mp.solutions.pose

        # Full-rep NTU-25 skeleton collector (resampled to 30 frames at rep completion)
        self.sequence_length = SEQUENCE_LENGTH
        self.frame_buffer = []

        # Load TFLite model
        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_concentration_curl.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(
                    f"[CONCENTRATION CURL ST-GCN] Loaded {model_path} | "
                    f"input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[CONCENTRATION CURL ERROR] __init__ model_path={model_path} | error={exc}",
                    flush=True,
                )
                self.interpreter = None
        else:
            print(f"[CONCENTRATION CURL ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _extract_body_keypoints(self, landmarks):
        """Maps MediaPipe 33 landmarks to the exact NTU-25 layout used in process_raw_video.py."""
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
        """Resamples full rep to 30 frames, applies upper_body mask, and normalizes like prepare_raw_video.py."""
        indices = np.linspace(0, len(rep_frames) - 1, self.sequence_length, dtype=int)
        seq = np.array([rep_frames[i] for i in indices], dtype=np.float32)

        # 1. Exact upper_body_exercises mask from prepare_raw_video.py (masks hips, knees, ankles, feet)
        for j in CONCENTRATION_CURL_MASKED_JOINTS:
            seq[:, j, :] = 0.0

        # 2. Exact skeleton normalization from prepare_raw_video.py:
        # Center on joint 2 (Spine Shoulder), scale by 3D distance between joint 4 and joint 8
        for i in range(self.sequence_length):
            frame = seq[i]
            center = np.copy(frame[2])
            shoulder_dist = float(np.linalg.norm(frame[4] - frame[8]))
            if shoulder_dist < 1e-5:
                shoulder_dist = 1.0
            for j in range(25):
                if np.all(frame[j] == 0.0):
                    seq[i, j] = 0.0
                else:
                    seq[i, j] = (frame[j] - center) / shoulder_dist

        expected_shape = self.input_details[0]["shape"]
        if len(expected_shape) == 5:
            return np.transpose(seq, (2, 0, 1))[None, :, :, :, None].astype(np.float32)
        if len(expected_shape) == 4 and tuple(expected_shape[1:]) == (seq.shape[2], seq.shape[0], seq.shape[1]):
            return np.transpose(seq, (2, 0, 1))[None, :, :, :].astype(np.float32)
        return np.expand_dims(seq, axis=0).astype(np.float32)

    def _evaluate_rep_with_stgcn(self):
        """Runs ST-GCN once on the completed rep using raw model softmax probabilities (NO double softmax)."""
        if self.interpreter is None or len(self.frame_buffer) < MIN_STGCN_REP_FRAMES:
            return None, None

        try:
            tensor_input = self._prepare_stgcn_sequence(self.frame_buffer)
            self.interpreter.set_tensor(self.input_details[0]["index"], tensor_input)
            self.interpreter.invoke()
            probs = self.interpreter.get_tensor(self.output_details[0]["index"])[0]

            # st_gcn_model.py ends with Dense(2, activation='softmax'), so probs is already [p_bad, p_good]
            p_bad = float(probs[0])
            p_good = float(probs[1])
            self.last_ml_bad_prob = p_bad
            self.last_ml_good_prob = p_good

            if p_bad >= ML_FAULT_CONFIDENCE_THRESHOLD:
                self.ml_posture_maintained = False
                print(
                    f"[CONCENTRATION CURL ST-GCN] Flagged BAD FORM on full rep ({len(self.frame_buffer)} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[CONCENTRATION CURL ST-GCN] Approved rep ({len(self.frame_buffer)} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            return p_bad, p_good
        except Exception as exc:
            expected_shape = self.input_details[0]["shape"] if hasattr(self, "input_details") else None
            print(
                f"[CONCENTRATION CURL ERROR] _evaluate_rep_with_stgcn: expected_shape={expected_shape} | error={exc}",
                flush=True,
            )
            return None, None

    def _reset_rep_tracking(self):
        self.rep_started = False
        self.peak_contraction_reached = False
        self.half_curl_reached = False
        self.min_elbow_angle = 180.0
        self.max_elbow_lift_ratio = 0.0
        self.max_upper_arm_swing = 0.0
        self.max_torso_sway_delta = 0.0
        self.max_lowering_elbow = 0.0
        self.lowering_base_elbow = 180.0
        self.max_lowering_wrist_y = 0.0
        self.stall_peak_elbow = 0.0
        self.stall_frames = 0
        self.reversal_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_extension_bottom = True
        self.active_side = None
        self.prev_elbow_angle = None
        self.prev_wrist_y = None

        self.is_front_view = True
        self.stayed_seated = True
        self.extreme_elbow_unpin = False
        self.extreme_outward_curl = False
        self.extreme_torso_sway = False
        self.ml_posture_maintained = True

        self.mild_elbow_lift_warning = False
        self.mild_outward_path_warning = False
        self.mild_torso_sway_warning = False
        self.mild_shrug_warning = False
        self.fast_descent_warning = False

        self.profile_frames = 0
        self.seated_frames = 0
        self.elbow_diag_frames = 0
        self.extreme_elbow_frames = 0
        self.outward_diag_frames = 0
        self.extreme_outward_frames = 0
        self.torso_diag_frames = 0
        self.extreme_torso_frames = 0
        self.shrug_frames = 0
        self.drop_frames = 0

        self.frame_buffer.clear()

    def _compute_arm_metrics(self, side, landmarks, torso_height, avg_shoulder_x, avg_hip_x):
        """Computes clean per-arm geometry so LEFT and RIGHT can be tracked independently in front view."""
        if side == "RIGHT":
            ear = landmarks[self.mp_pose.PoseLandmark.RIGHT_EAR.value]
            sh = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            opp_sh = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            el = landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW.value]
            wr = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]
            hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value]
        else:
            ear = landmarks[self.mp_pose.PoseLandmark.LEFT_EAR.value]
            sh = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            opp_sh = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            el = landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value]
            wr = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value]
            hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value]

        vis = sum([sh.visibility, el.visibility, wr.visibility, hip.visibility])
        elbow_angle = calculate_angle(sh, el, wr)
        upper_arm_len = max(float(np.hypot(sh.x - el.x, sh.y - el.y)), 0.12)
        dx_upper = sh.x - el.x
        dy_upper = max(abs(el.y - sh.y), 0.05)
        upper_arm_tilt = float(np.degrees(np.arctan2(dx_upper, dy_upper)))
        vertical_drop_ratio = (el.y - sh.y) / upper_arm_len
        elbow_drop_torso = (el.y - sh.y) / torso_height
        wrist_below_elbow_ratio = (wr.y - el.y) / upper_arm_len
        wrist_above_elbow_ratio = (el.y - wr.y) / upper_arm_len

        # Outward wrist drift away from body midline (> 0 means curling OUTWARD away from chest/opposite shoulder)
        inward_dir_x = 1.0 if (opp_sh.x - sh.x) >= 0 else -1.0
        outward_wrist_ratio = ((el.x - wr.x) * inward_dir_x) / upper_arm_len

        ear_visible = ear.visibility >= EAR_VISIBILITY_THRESHOLD
        ear_ratio = abs(sh.y - ear.y) / torso_height
        torso_lean_x = (avg_shoulder_x - avg_hip_x) / torso_height

        is_hanging_extended = (
            vis >= MIN_VISIBILITY_THRESHOLD
            and elbow_angle >= SETUP_ELBOW_MIN_ANGLE
            and wrist_below_elbow_ratio >= SETUP_ARM_WRIST_BELOW_ELBOW
            and vertical_drop_ratio >= 0.25
        )
        return {
            "side": side,
            "vis": vis,
            "elbow_angle": elbow_angle,
            "upper_arm_len": upper_arm_len,
            "upper_arm_tilt": upper_arm_tilt,
            "vertical_drop_ratio": vertical_drop_ratio,
            "elbow_drop_torso": elbow_drop_torso,
            "wrist_above_elbow_ratio": wrist_above_elbow_ratio,
            "outward_wrist_ratio": outward_wrist_ratio,
            "ear_visible": ear_visible,
            "ear_ratio": ear_ratio,
            "torso_lean_x": torso_lean_x,
            "wrist_y": wr.y,
            "is_hanging_extended": is_hanging_extended,
        }

    def _update_side_baseline(self, side, metrics):
        b = self.baselines[side]
        if metrics["ear_visible"]:
            b["ear_ratio"] = (
                metrics["ear_ratio"]
                if b["ear_ratio"] is None
                else BASELINE_EXPONENTIAL_ALPHA * b["ear_ratio"] + BASELINE_NEW_SAMPLE_WEIGHT * metrics["ear_ratio"]
            )
        b["tilt"] = (
            metrics["upper_arm_tilt"]
            if b["tilt"] is None
            else BASELINE_EXPONENTIAL_ALPHA * b["tilt"] + BASELINE_NEW_SAMPLE_WEIGHT * metrics["upper_arm_tilt"]
        )
        b["elbow_drop"] = (
            metrics["elbow_drop_torso"]
            if b["elbow_drop"] is None
            else BASELINE_EXPONENTIAL_ALPHA * b["elbow_drop"] + BASELINE_NEW_SAMPLE_WEIGHT * metrics["elbow_drop_torso"]
        )
        b["torso_x"] = (
            metrics["torso_lean_x"]
            if b["torso_x"] is None
            else BASELINE_EXPONENTIAL_ALPHA * b["torso_x"] + BASELINE_NEW_SAMPLE_WEIGHT * metrics["torso_lean_x"]
        )

    def _start_new_curl(self, side, landmarks):
        """Cleanly initializes a new CURLING rep locked onto the chosen unilateral working arm."""
        prior_elbow = self.prev_elbow_angle
        prior_wrist_y = self.prev_wrist_y
        self._reset_rep_tracking()
        self.prev_elbow_angle = prior_elbow
        self.prev_wrist_y = prior_wrist_y
        self.state = "CURLING"
        self.rep_started = True
        self.active_side = side
        self.last_active_side = side
        self.min_elbow_angle = 180.0  # Updated via 2-frame confirmed_low_elbow to ignore 1-frame start glitches
        self.frame_buffer.append(self._extract_body_keypoints(landmarks))

    def process_frame(self, landmarks):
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

        l_vis = sum([l_shoulder.visibility, l_elbow.visibility, l_wrist.visibility, l_hip.visibility])
        r_vis = sum([r_shoulder.visibility, r_elbow.visibility, r_wrist.visibility, r_hip.visibility])
        total_reps = self.good_reps + self.bad_reps + self.half_reps

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping the ST-GCN buffer!
        if max(l_vis, r_vis) < MIN_VISIBILITY_THRESHOLD:
            self.out_of_view_frames += 1
            self.prev_elbow_angle = None
            self.prev_wrist_y = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                had_real_attempt = (
                    self.rep_started
                    and (self.peak_contraction_reached or self.min_elbow_angle <= MIN_VALID_REP_FLEXION_ANGLE)
                )
                if had_real_attempt:
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Finish lowering your arm before stepping out of view!"
                    print(
                        f"[CONCENTRATION CURL REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | "
                        f"{ml_str} | min_elbow={self.min_elbow_angle:.1f}°",
                        flush=True,
                    )
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                    total_reps = self.good_reps + self.bad_reps + self.half_reps

                self.state = "WAITING"
                self.is_ready = False
                self.ready_frames = 0
                self.unlock_frames = 0
                self.left_armed_frames = 0
                self.right_armed_frames = 0
                self.locked_bent_anchor_elbow = None
                self.locked_recurl_frames = 0
                self.last_active_side = None
                for s in ("LEFT", "RIGHT"):
                    for k in self.baselines[s]:
                        self.baselines[s][k] = None
                self._reset_rep_tracking()

            return {
                "exercise": "Concentration Curl",
                "state": "WAITING",
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": 0,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Sit facing camera and show curling arm and knees clearly",
                "elbow_angle": 0.0,
                "depth_reached": False,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        self.out_of_view_frames = 0

        # 1. Front View & Seated Posture Verification (Strict Setup + Forgiving Active Hysteresis)
        avg_shoulder_x = (l_shoulder.x + r_shoulder.x) / 2.0
        avg_shoulder_y = (l_shoulder.y + r_shoulder.y) / 2.0
        avg_hip_x = (l_hip.x + r_hip.x) / 2.0
        avg_hip_y = (l_hip.y + r_hip.y) / 2.0
        torso_height = max(abs(avg_hip_y - avg_shoulder_y), 0.18)

        shoulder_span_x = abs(l_shoulder.x - r_shoulder.x)
        shoulder_span_ratio = shoulder_span_x / torso_height
        is_front_setup = shoulder_span_ratio >= SETUP_MIN_SHOULDER_SPAN_RATIO
        is_front_active = shoulder_span_ratio >= ACTIVE_MIN_SHOULDER_SPAN_RATIO

        # Seated Posture Check (ST-GCN masks hips & legs, so kinematics MUST enforce seated identity!)
        knees_in_frame = [
            (k, h, a)
            for (k, h, a) in ((l_knee, l_hip, l_ankle), (r_knee, r_hip, r_ankle))
            if k.visibility > 0.35 and 0.0 <= k.y <= 1.05
        ]
        if knees_in_frame:
            thigh_drops = [max(0.0, k.y - avg_hip_y) / torso_height for (k, _, _) in knees_in_frame]
            min_thigh_drop = min(thigh_drops)
            knee_angles = [
                calculate_angle(h, k, a)
                for (k, h, a) in knees_in_frame
                if a.visibility > 0.35 and 0.0 <= a.y <= 1.05
            ]
            bent_knee_seated = any(ka <= MAX_SEATED_KNEE_ANGLE for ka in knee_angles)
            is_seated_setup = (min_thigh_drop <= SETUP_MAX_SEATED_THIGH_DROP) or bent_knee_seated
            is_seated_active = (min_thigh_drop <= ACTIVE_MAX_SEATED_THIGH_DROP) or bent_knee_seated
        else:
            is_seated_setup = False
            is_seated_active = False

        # 2. Independent Bilateral Arm Metrics (Unilateral Working Arm vs. Static Bracing Arm!)
        arm_metrics = {
            "LEFT": self._compute_arm_metrics("LEFT", landmarks, torso_height, avg_shoulder_x, avg_hip_x),
            "RIGHT": self._compute_arm_metrics("RIGHT", landmarks, torso_height, avg_shoulder_x, avg_hip_x),
        }

        # Arm each side independently ONLY while resting/setup (never arm a static bent bracing arm!)
        if not self.rep_started:
            if is_front_setup and is_seated_setup and arm_metrics["LEFT"]["is_hanging_extended"]:
                self.left_armed_frames = min(self.left_armed_frames + 1, 30)
                self._update_side_baseline("LEFT", arm_metrics["LEFT"])
            else:
                self.left_armed_frames = max(0, self.left_armed_frames - 1)

            if is_front_setup and is_seated_setup and arm_metrics["RIGHT"]["is_hanging_extended"]:
                self.right_armed_frames = min(self.right_armed_frames + 1, 30)
                self._update_side_baseline("RIGHT", arm_metrics["RIGHT"])
            else:
                self.right_armed_frames = max(0, self.right_armed_frames - 1)

        left_armed = self.left_armed_frames >= 3
        right_armed = self.right_armed_frames >= 3
        any_arm_hanging = arm_metrics["LEFT"]["is_hanging_extended"] or arm_metrics["RIGHT"]["is_hanging_extended"]

        # Select display / active arm:
        if self.rep_started and self.active_side is not None:
            current_side = self.active_side
        elif self.state == "LOCKED_FAULT" and self.last_active_side is not None:
            current_side = self.last_active_side
        elif right_armed and not left_armed:
            current_side = "RIGHT"
        elif left_armed and not right_armed:
            current_side = "LEFT"
        elif self.last_active_side is not None:
            current_side = self.last_active_side
        else:
            current_side = "RIGHT" if arm_metrics["RIGHT"]["elbow_angle"] >= arm_metrics["LEFT"]["elbow_angle"] else "LEFT"

        m = arm_metrics[current_side]
        elbow_angle = m["elbow_angle"]
        base = self.baselines[current_side]

        # 2-frame confirmed low elbow prevents a 1-frame 2D foreshortening spike from granting free peak contraction
        confirmed_low_elbow = (
            max(elbow_angle, self.prev_elbow_angle)
            if (self.rep_started and self.prev_elbow_angle is not None)
            else elbow_angle
        )

        # ---------------------------------------------------------
        # 1. SETUP GUARD (FRONT VIEW + SEATED + HANGING WORKING ARM)
        # ---------------------------------------------------------
        is_setup_ready = is_front_setup and is_seated_setup and any_arm_hanging

        if is_setup_ready:
            self.ready_frames += 1
            if self.ready_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.ready_frames = max(0, self.ready_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_front_setup:
                feedback_msg = "Face the camera directly (front view required)"
            elif not is_seated_setup:
                feedback_msg = "Sit down on a bench or chair (keep knees visible) to start"
            else:
                feedback_msg = "Brace elbow on inner thigh and let working arm hang down to start"
            return {
                "exercise": "Concentration Curl",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": 0,
                "feedback": feedback_msg,
                "elbow_angle": round(elbow_angle, 1),
                "depth_reached": False,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        # ---------------------------------------------------------
        # 2. KINEMATIC IDENTITY GUARDS & NON-MUTING FORM DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("CURLING", "TOP", "LOWERING"):
            self.min_elbow_angle = min(self.min_elbow_angle, confirmed_low_elbow)

            # A. Front View Check (with mid-rep hysteresis)
            if not is_front_active:
                self.profile_frames += 1
                if self.profile_frames >= DEBOUNCE_PROFILE:
                    if self.is_front_view:
                        print(f"[CONCENTRATION CURL FAULT] Lost front view: ratio={shoulder_span_ratio:.2f}", flush=True)
                    self.is_front_view = False
            else:
                self.profile_frames = max(0, self.profile_frames - 1)

            # B. Masked-Joint Identity Guard: Seated Posture (ST-GCN masks hips & legs!)
            if not is_seated_active:
                self.seated_frames += 1
                if self.seated_frames >= DEBOUNCE_SEATED:
                    if self.stayed_seated:
                        print("[CONCENTRATION CURL FAULT] Stood up / left seated position!", flush=True)
                    self.stayed_seated = False
            else:
                self.seated_frames = max(0, self.seated_frames - 1)

            # C. Elbow Lift / Unpinning Diagnostic + Extreme Safety Net (Non-Muting: ST-GCN Leads Form!)
            elbow_lift_ratio = (
                max(0.0, base["elbow_drop"] - m["elbow_drop_torso"])
                if base["elbow_drop"] is not None else 0.0
            )
            swing_delta = (
                abs(m["upper_arm_tilt"] - base["tilt"])
                if base["tilt"] is not None else 0.0
            )
            self.max_elbow_lift_ratio = max(self.max_elbow_lift_ratio, elbow_lift_ratio)
            self.max_upper_arm_swing = max(self.max_upper_arm_swing, swing_delta)

            is_mild_unpin = (
                (elbow_lift_ratio > ADVISORY_ELBOW_LIFT_RATIO)
                or (swing_delta > ADVISORY_UPPER_ARM_SWING_DEG)
            )
            if is_mild_unpin:
                self.elbow_diag_frames += 1
                if self.elbow_diag_frames >= DEBOUNCE_DIAG:
                    self.mild_elbow_lift_warning = True
            else:
                self.elbow_diag_frames = max(0, self.elbow_diag_frames - 1)

            is_extreme_unpin = (
                (elbow_lift_ratio > EXTREME_ELBOW_LIFT_RATIO)
                or (swing_delta > EXTREME_UPPER_ARM_SWING_DEG)
                or (m["vertical_drop_ratio"] < EXTREME_MIN_VERTICAL_DROP_RATIO)
            )
            if is_extreme_unpin:
                self.extreme_elbow_frames += 1
                if self.extreme_elbow_frames >= DEBOUNCE_EXTREME:
                    if not self.extreme_elbow_unpin:
                        print(
                            f"[CONCENTRATION CURL FAULT] Severe elbow unpinning off thigh! "
                            f"lift={elbow_lift_ratio:.2f}, swing={swing_delta:.1f}°, drop={m['vertical_drop_ratio']:.2f}",
                            flush=True,
                        )
                    self.extreme_elbow_unpin = True
            else:
                self.extreme_elbow_frames = max(0, self.extreme_elbow_frames - 1)

            # D. Outward Curl Path Diagnostic + Extreme Safety Net (Fixed Sign Bug! Straight-up curl = 0.0 is clean!)
            if m["outward_wrist_ratio"] > ADVISORY_OUTWARD_WRIST_RATIO:
                self.outward_diag_frames += 1
                if self.outward_diag_frames >= DEBOUNCE_DIAG:
                    self.mild_outward_path_warning = True
            else:
                self.outward_diag_frames = max(0, self.outward_diag_frames - 1)

            if m["outward_wrist_ratio"] > EXTREME_OUTWARD_WRIST_RATIO:
                self.extreme_outward_frames += 1
                if self.extreme_outward_frames >= DEBOUNCE_EXTREME:
                    if not self.extreme_outward_curl:
                        print(
                            f"[CONCENTRATION CURL FAULT] Severe outward curl away from chest: "
                            f"outward_ratio={m['outward_wrist_ratio']:.2f}",
                            flush=True,
                        )
                    self.extreme_outward_curl = True
            else:
                self.extreme_outward_frames = max(0, self.extreme_outward_frames - 1)

            # E. Baseline-Relative Torso Sway / Heave Diagnostic + Extreme Safety Net (Allows steady lean over knee!)
            torso_sway_delta = (
                abs(m["torso_lean_x"] - base["torso_x"])
                if base["torso_x"] is not None else 0.0
            )
            self.max_torso_sway_delta = max(self.max_torso_sway_delta, torso_sway_delta)

            if torso_sway_delta > ADVISORY_TORSO_SWAY_DELTA:
                self.torso_diag_frames += 1
                if self.torso_diag_frames >= DEBOUNCE_DIAG:
                    self.mild_torso_sway_warning = True
            else:
                self.torso_diag_frames = max(0, self.torso_diag_frames - 1)

            if torso_sway_delta > EXTREME_TORSO_SWAY_DELTA:
                self.extreme_torso_frames += 1
                if self.extreme_torso_frames >= DEBOUNCE_EXTREME:
                    if not self.extreme_torso_sway:
                        print(f"[CONCENTRATION CURL FAULT] Severe torso heave/rocking: delta={torso_sway_delta:.2f}", flush=True)
                    self.extreme_torso_sway = True
            else:
                self.extreme_torso_frames = max(0, self.extreme_torso_frames - 1)

            # F. Scale-Invariant Trap Shrug Reminder (Ear-visibility guarded, Non-Muting!)
            if m["ear_visible"] and base["ear_ratio"] is not None:
                if m["ear_ratio"] < (base["ear_ratio"] * ADVISORY_SHRUG_EAR_RATIO):
                    self.shrug_frames += 1
                    if self.shrug_frames >= DEBOUNCE_DIAG:
                        self.mild_shrug_warning = True
                else:
                    self.shrug_frames = max(0, self.shrug_frames - 1)
            else:
                self.shrug_frames = max(0, self.shrug_frames - 1)

        # ---------------------------------------------------------
        # 3. STATE MACHINE (FIXED LOWERING<->CURLING PING-PONG + UNILATERAL AUTO-LOCK)
        # ---------------------------------------------------------
        started_this_frame = False
        is_arm_extended = elbow_angle >= REP_COMPLETE_ELBOW_ANGLE

        if self.state == "LOCKED_FAULT":
            if is_setup_ready:
                self.unlock_frames += 1
                self.locked_recurl_frames = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state = "EXTENDED"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Curl smoothly up toward your chest."
            else:
                self.unlock_frames = 0
                if (
                    self.locked_bent_anchor_elbow is not None
                    and self.last_active_side is not None
                    and is_front_active
                    and is_seated_active
                ):
                    cur_e = arm_metrics[self.last_active_side]["elbow_angle"]
                    self.locked_bent_anchor_elbow = max(self.locked_bent_anchor_elbow, cur_e)
                    if (
                        (self.locked_bent_anchor_elbow - cur_e) >= LOCKED_BENT_RECURL_DELTA
                        and cur_e < CURL_START_ELBOW_ANGLE
                    ):
                        self.locked_recurl_frames += 1
                        if self.locked_recurl_frames >= DEBOUNCE_LOCKED_RECURL:
                            self.locked_bent_anchor_elbow = None
                            self.locked_recurl_frames = 0
                            self._start_new_curl(self.last_active_side, landmarks)
                            started_this_frame = True
                    else:
                        self.locked_recurl_frames = max(0, self.locked_recurl_frames - 1)

            if not started_this_frame:
                return {
                    "exercise": "Concentration Curl",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": self.current_feedback,
                    "elbow_angle": round(elbow_angle, 1),
                    "depth_reached": False,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        # Foreshortening-Proof Peak Contraction:
        # Requires 2-frame confirmed elbow <= 72° AND wrist physically ABOVE elbow (kills 90° camera-pointing glitches!)
        is_peak_contraction = (
            confirmed_low_elbow <= FULL_CURL_PEAK_ANGLE
            and m["wrist_above_elbow_ratio"] >= MIN_TOP_WRIST_ABOVE_ELBOW_RATIO
        )

        if self.state == "WAITING" and self.is_ready:
            self.state = "EXTENDED"
            self.rest_exit_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Pin elbow to inner thigh and curl smoothly toward your chest!"

        elif self.state == "EXTENDED":
            # Graceful set-break exit: standing up or turning sideways while resting returns cleanly to WAITING
            if not is_front_active or not is_seated_active:
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state = "WAITING"
                    self.is_ready = False
                    self.ready_frames = 0
                    self.rest_exit_frames = 0
                    self.left_armed_frames = 0
                    self.right_armed_frames = 0
                    self._reset_rep_tracking()
                    self.current_feedback = "Stepped away. Sit facing camera with arm hanging to resume."
            else:
                self.rest_exit_frames = 0
                # Unilateral Auto-Lock: ONLY an arm that was previously hanging extended (armed) can start a curl!
                # This ignores a static bent bracing arm on the opposite thigh AND supports left/right switching!
                candidates = []
                if right_armed and arm_metrics["RIGHT"]["elbow_angle"] < CURL_START_ELBOW_ANGLE:
                    candidates.append(("RIGHT", arm_metrics["RIGHT"]["elbow_angle"]))
                if left_armed and arm_metrics["LEFT"]["elbow_angle"] < CURL_START_ELBOW_ANGLE:
                    candidates.append(("LEFT", arm_metrics["LEFT"]["elbow_angle"]))

                if candidates:
                    chosen_side = min(candidates, key=lambda item: item[1])[0]
                    self._start_new_curl(chosen_side, landmarks)
                    current_side = chosen_side
                    m = arm_metrics[current_side]
                    elbow_angle = m["elbow_angle"]
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = f"Curling ({chosen_side.lower()} arm)... keep elbow pinned to thigh!"

        # Full Peak Contraction Reached (2-frame confirmed <= 72° + wrist physically above elbow)
        elif self.state == "CURLING" and not started_this_frame and is_peak_contraction:
            self.peak_contraction_reached = True
            self.state = "TOP"
            self.reversal_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Great bicep squeeze! Lower slowly with control."

        # Debounced Premature Downward Reversal (Half Rep -> Bad Rep)
        elif (
            self.state == "CURLING"
            and not started_this_frame
            and not self.peak_contraction_reached
            and (elbow_angle - self.min_elbow_angle) > EARLY_REVERSAL_DELTA
        ):
            self.reversal_frames += 1
            if self.reversal_frames >= DEBOUNCE_HALF_REP and self.min_elbow_angle <= MIN_VALID_REP_FLEXION_ANGLE:
                if self.min_elbow_angle <= HALF_CURL_THRESHOLD_ANGLE:
                    self.half_curl_reached = True
                self.state = "LOWERING"
                self.lowering_base_elbow = self.min_elbow_angle
                self.max_lowering_elbow = elbow_angle
                self.max_lowering_wrist_y = m["wrist_y"]
                self.stall_peak_elbow = elbow_angle
                self.stall_frames = 0
                self.rebound_frames = 0
                self.current_feedback = "Incomplete curl! Lowering arm early..."
                print(
                    f"[CONCENTRATION CURL FAULT] Early reversal before peak: min_elbow={self.min_elbow_angle:.1f}°",
                    flush=True,
                )

        # Normal Lowering Transition from TOP (requires opening >= 8° off lowest elbow angle)
        elif (
            self.state == "TOP"
            and elbow_angle > LOWERING_START_ELBOW_ANGLE
            and (elbow_angle - self.min_elbow_angle) >= LOWERING_MIN_RISE_DELTA
        ):
            self.state = "LOWERING"
            self.lowering_base_elbow = self.min_elbow_angle
            self.max_lowering_elbow = elbow_angle
            self.max_lowering_wrist_y = m["wrist_y"]
            self.stall_peak_elbow = elbow_angle
            self.stall_frames = 0
            self.rebound_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower arm all the way down into a full stretch..."

        elif self.state == "LOWERING":
            confirmed_high_elbow = (
                min(elbow_angle, self.prev_elbow_angle)
                if self.prev_elbow_angle is not None else elbow_angle
            )
            self.max_lowering_elbow = max(self.max_lowering_elbow, confirmed_high_elbow)
            self.max_lowering_wrist_y = max(self.max_lowering_wrist_y, m["wrist_y"])
            # Snapshot base elbow so brief mid-curl hesitation recovers cleanly into TOP!
            lowered_enough = (self.max_lowering_elbow - self.lowering_base_elbow) >= MIN_DESCENT_FOR_PARTIAL_REP

            if not self.peak_contraction_reached and not lowered_enough and is_peak_contraction:
                self.peak_contraction_reached = True
                self.half_curl_reached = False
                self.state = "TOP"
                self.reversal_frames = 0
                self.rebound_frames = 0
                self.stall_frames = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Great bicep squeeze! Lower slowly with control."
            else:
                # 1. Partial-bottom rebound: lowered partway without full stretch and curled back up!
                wrist_rise_from_bottom = (self.max_lowering_wrist_y - m["wrist_y"]) / torso_height
                rebounding_up = (
                    lowered_enough
                    and PARTIAL_BOTTOM_REBOUND_MIN_ANGLE <= self.max_lowering_elbow < REP_COMPLETE_ELBOW_ANGLE
                    and (self.max_lowering_elbow - elbow_angle) > PARTIAL_BOTTOM_REBOUND_DELTA
                    and (
                        wrist_rise_from_bottom >= PARTIAL_BOTTOM_REBOUND_RISE_MIN
                        or (self.max_lowering_elbow - elbow_angle) > (PARTIAL_BOTTOM_REBOUND_DELTA + 6.0)
                    )
                )
                if rebounding_up:
                    self.rebound_frames += 1
                    if self.rebound_frames >= DEBOUNCE_BOTTOM_REBOUND:
                        self.full_extension_bottom = False
                else:
                    self.rebound_frames = max(0, self.rebound_frames - 1)

                # 2. Bent-arm stall: stopped lowering halfway without full extension!
                if lowered_enough and not is_arm_extended:
                    if elbow_angle >= self.stall_peak_elbow + LOWERING_STALL_PROGRESS_DEG:
                        self.stall_peak_elbow = elbow_angle
                        self.stall_frames = 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= LOWERING_STALL_FRAMES:
                            self.full_extension_bottom = False
                else:
                    self.stall_frames = 0
                    self.stall_peak_elbow = elbow_angle

        if self.state == "CURLING" and not ((elbow_angle - self.min_elbow_angle) > EARLY_REVERSAL_DELTA):
            self.reversal_frames = max(0, self.reversal_frames - 1)

        # Record NTU-25 skeleton frame during the entire active rep for full-rep ST-GCN evaluation
        if self.rep_started and not started_this_frame and self.state in ("CURLING", "TOP", "LOWERING"):
            self.frame_buffer.append(self._extract_body_keypoints(landmarks))

        # Corroborated Fast-Descent Coaching Reminder (Advisory: elbow opening + physical wrist drop)
        if self.rep_started and not started_this_frame and self.state == "LOWERING":
            if self.prev_elbow_angle is not None and self.prev_wrist_y is not None:
                drop_speed = elbow_angle - self.prev_elbow_angle
                wrist_drop_speed = (m["wrist_y"] - self.prev_wrist_y) / torso_height
                if drop_speed > ADVISORY_ECCENTRIC_DROP_SPEED and wrist_drop_speed > ADVISORY_WRIST_DROP_MIN:
                    self.drop_frames += 1
                    if self.drop_frames >= DEBOUNCE_DROP:
                        self.fast_descent_warning = True
                else:
                    self.drop_frames = max(0, self.drop_frames - 1)

        # Maintain previous-frame continuity across EXTENDED and active rep
        if self.state in ("EXTENDED", "CURLING", "TOP", "LOWERING"):
            self.prev_elbow_angle = elbow_angle
            self.prev_wrist_y = m["wrist_y"]
        else:
            self.prev_elbow_angle = None
            self.prev_wrist_y = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION (ROM/IDENTITY + ST-GCN PRIMARY FORM JUDGE)
        # ---------------------------------------------------------
        if self.rep_started and not started_this_frame and is_arm_extended:
            self.complete_frames += 1
        else:
            self.complete_frames = 0

        returned_to_extension = self.complete_frames >= DEBOUNCE_COMPLETE
        rebounded_without_stretch = (not self.full_extension_bottom) and (self.rebound_frames >= DEBOUNCE_BOTTOM_REBOUND)
        stalled_without_stretch = (not self.full_extension_bottom) and (self.stall_frames >= LOWERING_STALL_FRAMES)
        incomplete_stretch_finish = rebounded_without_stretch or stalled_without_stretch

        if (
            self.rep_started
            and not started_this_frame
            and self.state in ("LOWERING", "TOP", "CURLING")
            and (returned_to_extension or incomplete_stretch_finish)
        ):
            # Silently ignore shallow resting twitches (> 112°) ONLY if view, seated & extension held cleanly
            if (
                self.min_elbow_angle > MIN_VALID_REP_FLEXION_ANGLE
                and not self.peak_contraction_reached
                and self.is_front_view
                and self.stayed_seated
                and self.full_extension_bottom
            ):
                self._reset_rep_tracking()
                self.state = "EXTENDED"
                return {
                    "exercise": "Concentration Curl",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 100,
                    "feedback": self.current_feedback,
                    "elbow_angle": round(elbow_angle, 1),
                    "depth_reached": False,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

            # Evaluate the full completed rep with ST-GCN FIRST (primary Good/Bad Form judge!)
            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"

            is_bad_rep = False

            # Tier 1: Exercise Identity, Masked-Joint Cheats & ROM Validity (Half Reps -> Bad Rep)
            if not self.is_front_view:
                self.current_feedback = "Bad rep: Stay facing the camera (front view)! Sit and extend arm to reset."
                is_bad_rep = True
            elif not self.stayed_seated:
                self.current_feedback = "Bad rep: Stay seated! Do not stand up during the concentration curl."
                is_bad_rep = True
            elif not self.peak_contraction_reached and not self.full_extension_bottom:
                self.current_feedback = "Bad rep: Half curl and no full stretch! Squeeze higher and extend fully."
                is_bad_rep = True
            elif not self.peak_contraction_reached:
                if self.min_elbow_angle <= HALF_CURL_THRESHOLD_ANGLE or self.half_curl_reached:
                    self.current_feedback = "Bad rep: Half rep! Curl all the way up toward your shoulder for a full squeeze."
                else:
                    self.current_feedback = "Bad rep: Curl was too shallow! Lift forearm higher toward your shoulder."
                is_bad_rep = True
            elif not self.full_extension_bottom:
                self.current_feedback = "Bad rep: Lower your arm all the way down into a full stretch!"
                is_bad_rep = True

            # Tier 2: ST-GCN Primary Form Verdict (enriched with kinematic diagnostics for clear user coaching)
            elif not self.ml_posture_maintained:
                if self.mild_elbow_lift_warning:
                    self.current_feedback = "Bad rep: AI flagged elbow lifting off your thigh! Keep triceps pinned down."
                elif self.mild_torso_sway_warning:
                    self.current_feedback = "Bad rep: AI flagged torso swinging! Keep your upper body still."
                elif self.mild_outward_path_warning:
                    self.current_feedback = "Bad rep: AI flagged outward curl drift! Curl smoothly toward your shoulder."
                elif self.mild_shrug_warning:
                    self.current_feedback = "Bad rep: AI flagged shoulder shrugging! Keep traps relaxed and down."
                else:
                    self.current_feedback = "Bad rep: AI detected elbow unpinning or concentration-curl breakdown."
                is_bad_rep = True

            # Tier 3: Extreme Structural Breakdown Safety Nets
            elif self.extreme_elbow_unpin:
                self.current_feedback = "Bad rep: Elbow lifted way off your inner thigh! Pin triceps firmly against leg."
                is_bad_rep = True
            elif self.extreme_outward_curl:
                self.current_feedback = "Bad rep: Curled far outward away from body! Curl straight up toward shoulder."
                is_bad_rep = True
            elif self.extreme_torso_sway:
                self.current_feedback = "Bad rep: Severe torso heave! Brace your non-working hand on your thigh."
                is_bad_rep = True

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            completed_side = self.active_side or current_side
            if is_bad_rep:
                self.bad_reps += 1
                print(
                    f"[CONCENTRATION CURL REP #{rep_num} ({completed_side}) -> BAD REP] Reason: {self.current_feedback} | "
                    f"{ml_str} | min_elbow={self.min_elbow_angle:.1f}°, "
                    f"lift={self.max_elbow_lift_ratio:.2f}, swing={self.max_upper_arm_swing:.1f}°, "
                    f"sway={self.max_torso_sway_delta:.2f}",
                    flush=True,
                )
                if rebounded_without_stretch and is_front_active and is_seated_active:
                    self._start_new_curl(completed_side, landmarks)
                    self.prev_elbow_angle = elbow_angle
                    self.prev_wrist_y = m["wrist_y"]
                elif returned_to_extension and is_setup_ready:
                    self.state = "EXTENDED"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = None
                    self._reset_rep_tracking()
                else:
                    self.state = "LOCKED_FAULT"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = elbow_angle if stalled_without_stretch else None
                    self.locked_recurl_frames = 0
                    self._reset_rep_tracking()
            else:
                self.good_reps += 1
                if self.mild_elbow_lift_warning:
                    self.current_feedback = "Good rep! Reminder: Keep your elbow pressed firmly into your inner thigh."
                elif self.mild_torso_sway_warning:
                    self.current_feedback = "Good rep! Reminder: Keep your torso steady without rocking."
                elif self.mild_outward_path_warning:
                    self.current_feedback = "Good rep! Reminder: Curl straighter up toward your chest/shoulder."
                elif self.mild_shrug_warning:
                    self.current_feedback = "Good rep! Reminder: Relax your shoulder and avoid shrugging."
                elif self.fast_descent_warning:
                    self.current_feedback = "Good rep! Reminder: Lower the dumbbell slower for better tension."
                else:
                    self.current_feedback = "Great Concentration Curl! Strict bicep isolation."
                print(
                    f"[CONCENTRATION CURL REP #{rep_num} ({completed_side}) -> GOOD REP] {ml_str} | "
                    f"min_elbow={self.min_elbow_angle:.1f}°, lift={self.max_elbow_lift_ratio:.2f}, "
                    f"swing={self.max_upper_arm_swing:.1f}°",
                    flush=True,
                )
                self.state = "EXTENDED"
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Scoring (100% when resting EXTENDED)
        total_reps = self.good_reps + self.bad_reps + self.half_reps
        if self.state == "EXTENDED":
            form_score = 100
        else:
            progress = max(0.0, min(1.0, (REP_COMPLETE_ELBOW_ANGLE - elbow_angle) / 60.0))
            form_score = int(60 + progress * 40)
        if not self.is_front_view: form_score -= 35
        if not self.stayed_seated: form_score -= 40
        if not self.full_extension_bottom: form_score -= 25
        if not self.ml_posture_maintained: form_score -= 35
        if self.extreme_elbow_unpin: form_score -= 35
        elif self.mild_elbow_lift_warning: form_score -= 10
        if self.extreme_outward_curl: form_score -= 30
        elif self.mild_outward_path_warning: form_score -= 8
        if self.extreme_torso_sway: form_score -= 30
        elif self.mild_torso_sway_warning: form_score -= 8
        if self.mild_shrug_warning: form_score -= 5
        if self.fast_descent_warning: form_score -= 5
        if not self.peak_contraction_reached and self.state == "LOWERING": form_score -= 30
        form_score = max(0, form_score)

        return {
            "exercise": "Concentration Curl",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "elbow_angle": round(elbow_angle, 1),
            "active_arm": self.active_side or current_side,
            "depth_reached": self.peak_contraction_reached,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }