import os
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# =====================================================================
# TRACKER TUNING CONFIGURATION (DECLINE PUSHUP - SIDE VIEW + FULL-REP ST-GCN)
# =====================================================================

# 1. Setup & Starting Guard
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.45     # Standard side profile ratio limit for setup
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.55    # Mid-rep hysteresis (prevents false rotation flags at bottom)
SETUP_ELBOW_MIN_ANGLE = 150.0            # Arms must be extended/locked out (> 150°)
SETUP_BODY_MIN_ANGLE = 150.0             # Body must form a straight line (> 150°)
SETUP_FEET_ELEVATION_DELTA = 0.03        # Ankle must be at least this much higher than shoulder (Y axis)
SETUP_MIN_READY_FRAMES = 8               # Frames required holding plank to transition to READY
UNLOCK_RESET_FRAMES = 4                  # Fast reset (~0.13s) in decline plank to clear LOCKED_FAULT
MIN_SIDE_VISIBILITY = 3.0                # Cumulative visibility required across key lateral landmarks
EAR_VISIBILITY_THRESHOLD = 0.35          # Only check neck craning when ear is clearly visible
OUT_OF_VIEW_RESET_FRAMES = 15            # Frames out of view before full state reset (survives 1-frame blinks)
REST_EXIT_FRAMES = 18                    # Frames stepping off bench / standing up while resting to exit cleanly

# 2. Kinematic Angles & Form Thresholds (Preserved from Tested Baseline)
SAG_BODY_ANGLE_MAX = 150.0               # Angle below which sagging hips are detected
PIKE_BODY_ANGLE_MAX = 140.0              # Angle below which piking hips are detected
NECK_MIN_ANGLE = 130.0                   # Angle below which neck craning/bending is detected
MAX_WRIST_Y_DIFF = 0.08                  # Vertical height gap allowed between hands on floor
MAX_WRIST_X_STAGGER = 0.12               # Anterior/posterior horizontal stagger gap allowed between hands
VERTICAL_CHECK_ELBOW_ANGLE = 120.0       # Check shoulder-to-elbow vertical alignment when lowered <= 120°
MIN_ELBOW_VERTICAL_DEVIATION_DEG = 38.0  # Below 38° = shoulder & elbow are vertically aligned (BAD REP)
ECCENTRIC_DROP_SPEED_MAX = 22.0          # Maximum drop speed (degrees/frame) before flagging free-fall
ECCENTRIC_SHOULDER_DROP_MIN = 0.05       # Corroborates physical shoulder drop toward floor (prevents jitter alerts)

# 3. Depth, Descent & Range of Motion
FULL_DEPTH_ELBOW_ANGLE = 90.0            # Elbow angle required to count full bottom depth
DESCENT_START_ELBOW_ANGLE = 135.0        # Angle to transition from PLANKING to DESCENDING
MIN_VALID_REP_ELBOW_ANGLE = 128.0        # Ignore minor plank shifts (> 128° min elbow angle)
ASCENT_START_ELBOW_ANGLE = 100.0         # Angle to transition from BOTTOM to ASCENDING
ASCENT_MIN_RISE_DELTA = 8.0              # Must open >= 8° off min_elbow_angle before BOTTOM -> ASCENDING
EARLY_ASCENT_DELTA = 8.0                 # Reversal delta from lowest depth before full depth triggers half-rep
REP_COMPLETE_ELBOW_ANGLE = 150.0         # Elbow lockout angle to evaluate rep completion
DEBOUNCE_COMPLETE = 2                    # 2 consecutive lockout frames prevent 1-frame jitter premature finish
MIN_ASCENT_FOR_PARTIAL_REP = 20.0        # Minimum upward elbow opening (deg) to count as a real ascent
PARTIAL_TOP_REBOUND_MIN_ANGLE = 112.0    # Catches bouncy bottom-half reps without full lockout
PARTIAL_TOP_REBOUND_DELTA = 12.0         # Sustained re-drop > 12° from confirmed ascending max
PARTIAL_TOP_REBOUND_DROP_MIN = 0.05      # Shoulders physically dropping back down confirms re-descend
DEBOUNCE_TOP_REBOUND = 3                 # Consecutive frames to confirm partial-top rebound
ASCENDING_STALL_FRAMES = 26              # Holding half-bent (~0.85s) without locking out -> BAD REP
ASCENDING_STALL_PROGRESS_DEG = 4.0       # Extending >= 4° resets stall timer (safe for slow grinders)
LOCKED_BENT_REPUSH_DELTA = 14.0          # Dropping from bent-arm stall immediately starts next rep
DEBOUNCE_LOCKED_REPUSH = 3               # Frames to confirm a new rep straight from bent-arm stall

# 4. Debounce Frame Thresholds
DEBOUNCE_PROFILE = 4                     # Frames before flagging loss of side view
DEBOUNCE_FLAT = 4                        # Frames before flagging feet dropped to floor level
DEBOUNCE_SAG = 4                         # Frames before flagging sagging hips (banana back)
DEBOUNCE_PIKE = 4                        # Frames before flagging piking hips (butt too high)
DEBOUNCE_NECK = 4                        # Frames before flagging neck craning
DEBOUNCE_HAND_MISALIGN = 4               # Frames before flagging uneven hand placement
DEBOUNCE_ELBOW_VERTICAL = 2              # Fast 2-frame latch when shoulder & elbow stay vertically aligned
DEBOUNCE_DROP = 3                        # 3 corroborated frames prevent 1-frame MediaPipe free-fall alerts
DEBOUNCE_HALF_REP = 6                    # Frames before flagging premature reversal / incomplete depth

# 5. Full-Rep ST-GCN Settings (Matches prepare_raw_video.py plank_core_exercises)
# ST-GCN already ends in Dense(2, activation="softmax") — read probabilities directly (no double softmax!)
ML_FAULT_CONFIDENCE_THRESHOLD = 0.82
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
# Matches prepare_raw_video.py plank_core_exercises mask (keeps hips for sag/twist; masks knees, ankles, feet)
DECLINE_PUSHUP_MASKED_JOINTS = (13, 14, 15, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40

# =====================================================================


class DeclinePushupTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = 0
        self.bad_reps = 0
        self.half_reps = 0

        self.rep_started = False
        self.depth_reached = False
        self.min_elbow_angle = 180.0
        self.min_body_angle = 180.0
        self.max_ascending_elbow = 0.0
        self.min_ascending_shoulder_y = 1.0
        self.stall_peak_elbow = 0.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_lockout_top = True
        self.active_side = None          # Locks left/right profile during active rep to prevent L/R flicker

        # Posture Tripwires (SIDE / SAGITTAL VIEW)
        self.is_side_view = True
        self.is_decline_elevation = True
        self.core_maintained = True
        self.no_pike = True
        self.neck_neutral = True
        self.controlled_descent = True
        self.hands_aligned = True
        self.elbow_not_vertical_aligned = True
        self.ml_posture_maintained = True

        # Last ST-GCN rep evaluation telemetry
        self.last_ml_bad_prob = None
        self.last_ml_good_prob = None

        # Debounce & Lifecycle counters
        self.profile_frames = 0
        self.sag_frames = 0
        self.pike_frames = 0
        self.flat_frames = 0
        self.neck_frames = 0
        self.drop_frames = 0
        self.hand_misalign_frames = 0
        self.elbow_vertical_frames = 0
        self.half_rep_frames = 0
        self.plank_frames = 0
        self.unlock_frames = 0
        self.locked_bent_anchor_elbow = None
        self.locked_repush_frames = 0
        self.out_of_view_frames = 0
        self.rest_exit_frames = 0

        self.prev_elbow_angle = None
        self.prev_shoulder_y = None
        self.post_rep_timer = 0
        self.is_ready = False

        self.current_feedback = "Elevate feet on bench/box, hold decline plank"
        self.mp_pose = mp.solutions.pose

        # Full-rep NTU-25 skeleton collector (resampled to 30 frames at rep completion)
        self.sequence_length = SEQUENCE_LENGTH
        self.frame_buffer = []

        # Load TFLite model
        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_decline_pushup.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(
                    f"[DECLINE PUSHUP ST-GCN] Loaded {model_path} | "
                    f"input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[DECLINE PUSHUP ERROR] __init__ model_path={model_path} | error={exc}",
                    flush=True,
                )
                self.interpreter = None
        else:
            print(f"[DECLINE PUSHUP ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _extract_body_keypoints(self, landmarks):
        """Maps MediaPipe 33 landmarks to the exact NTU-25 layout used in process_raw_video.py."""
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
        """Resamples full rep to 30 frames, applies plank_core mask, and normalizes like prepare_raw_video.py."""
        indices = np.linspace(0, len(rep_frames) - 1, self.sequence_length, dtype=int)
        seq = np.array([rep_frames[i] for i in indices], dtype=np.float32)

        # 1. Exact plank_core_exercises mask from prepare_raw_video.py (keeps hips; masks knees, ankles, feet)
        for j in DECLINE_PUSHUP_MASKED_JOINTS:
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
        """Runs ST-GCN once on the completed rep using raw model softmax probabilities (no double softmax)."""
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
                    f"[DECLINE PUSHUP ST-GCN] Flagged BAD FORM on full rep ({len(self.frame_buffer)} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[DECLINE PUSHUP ST-GCN] Approved rep ({len(self.frame_buffer)} frames): "
                    f"p_bad={p_bad:.3f}, p_good={p_good:.3f}",
                    flush=True,
                )
            return p_bad, p_good
        except Exception as exc:
            expected_shape = self.input_details[0]["shape"] if hasattr(self, "input_details") else None
            print(
                f"[DECLINE PUSHUP ERROR] _evaluate_rep_with_stgcn: expected_shape={expected_shape} | error={exc}",
                flush=True,
            )
            return None, None

    def _reset_rep_tracking(self):
        self.rep_started = False
        self.depth_reached = False
        self.min_elbow_angle = 180.0
        self.min_body_angle = 180.0
        self.max_ascending_elbow = 0.0
        self.min_ascending_shoulder_y = 1.0
        self.stall_peak_elbow = 0.0
        self.stall_frames = 0
        self.rebound_frames = 0
        self.complete_frames = 0
        self.full_lockout_top = True
        self.active_side = None
        self.prev_elbow_angle = None
        self.prev_shoulder_y = None

        self.is_side_view = True
        self.is_decline_elevation = True
        self.core_maintained = True
        self.no_pike = True
        self.neck_neutral = True
        self.controlled_descent = True
        self.hands_aligned = True
        self.elbow_not_vertical_aligned = True
        self.ml_posture_maintained = True

        self.profile_frames = 0
        self.sag_frames = 0
        self.pike_frames = 0
        self.flat_frames = 0
        self.neck_frames = 0
        self.drop_frames = 0
        self.hand_misalign_frames = 0
        self.elbow_vertical_frames = 0
        self.half_rep_frames = 0

        self.frame_buffer.clear()

    def _start_new_pushup(self, use_right, landmarks):
        """Cleanly initializes a new DESCENDING rep (from PLANKING, partial rebound, or bent-arm stall)."""
        prior_elbow = self.prev_elbow_angle
        prior_sh_y = self.prev_shoulder_y
        self._reset_rep_tracking()
        self.prev_elbow_angle = prior_elbow
        self.prev_shoulder_y = prior_sh_y
        self.state = "DESCENDING"
        self.rep_started = True
        self.active_side = "right" if use_right else "left"
        self.min_elbow_angle = 180.0  # Updated via 2-frame confirmed_low_elbow to ignore 1-frame start glitches
        self.frame_buffer.append(self._extract_body_keypoints(landmarks))

    def process_frame(self, landmarks):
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
        l_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value]
        r_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE.value]

        l_vis = sum([l_shoulder.visibility, l_elbow.visibility, l_wrist.visibility, l_hip.visibility, l_ankle.visibility])
        r_vis = sum([r_shoulder.visibility, r_elbow.visibility, r_wrist.visibility, r_hip.visibility, r_ankle.visibility])
        total_reps = self.good_reps + self.bad_reps + self.half_reps

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping the ST-GCN buffer!
        if max(l_vis, r_vis) < MIN_SIDE_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow_angle = None
            self.prev_shoulder_y = None
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                had_real_attempt = (
                    self.rep_started
                    and (self.depth_reached or self.min_elbow_angle <= MIN_VALID_REP_ELBOW_ANGLE)
                )
                if had_real_attempt:
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Finish locking out before stepping out of view!"
                    print(
                        f"[DECLINE PUSHUP REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | "
                        f"{ml_str} | min_elbow={self.min_elbow_angle:.1f}°, min_body={self.min_body_angle:.1f}°",
                        flush=True,
                    )
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                    total_reps = self.good_reps + self.bad_reps + self.half_reps

                self.state = "WAITING"
                self.is_ready = False
                self.plank_frames = 0
                self.unlock_frames = 0
                self.locked_bent_anchor_elbow = None
                self.locked_repush_frames = 0
                self._reset_rep_tracking()

            return {
                "exercise": "Decline Pushup",
                "state": "WAITING",
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": 0,
                "feedback": self.current_feedback if self.post_rep_timer > 0 else "Step back: Show full decline side profile",
                "elbow_angle": 0.0,
                "body_angle": 0.0,
                "depth_reached": False,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        self.out_of_view_frames = 0

        # Lock active camera-facing side during an active rep so visibility flicker cannot teleport angles mid-rep
        if self.rep_started and self.active_side is not None:
            if self.active_side == "right" and r_vis >= (MIN_SIDE_VISIBILITY * 0.75):
                use_right = True
            elif self.active_side == "left" and l_vis >= (MIN_SIDE_VISIBILITY * 0.75):
                use_right = False
            else:
                use_right = (r_vis >= l_vis)
        else:
            use_right = (r_vis >= l_vis)

        active_ear = r_ear if use_right else l_ear
        active_shoulder = r_shoulder if use_right else l_shoulder
        active_elbow = r_elbow if use_right else l_elbow
        active_wrist = r_wrist if use_right else l_wrist
        active_hip = r_hip if use_right else l_hip
        active_ankle = r_ankle if use_right else l_ankle

        # Core Kinematic Angles
        elbow_angle = calculate_angle(active_shoulder, active_elbow, active_wrist)
        body_angle = calculate_angle(active_shoulder, active_hip, active_ankle)
        neck_angle = calculate_angle(active_ear, active_shoulder, active_hip)
        ear_visible = active_ear.visibility >= EAR_VISIBILITY_THRESHOLD

        # Side View Profile Check (strict setup + forgiving mid-rep hysteresis)
        dx_torso = abs(active_shoulder.x - active_hip.x)
        dy_torso = abs(active_shoulder.y - active_hip.y)
        torso_len = max(float(np.hypot(dx_torso, dy_torso)), 0.25)
        shoulder_span_x = abs(l_shoulder.x - r_shoulder.x)
        shoulder_span_ratio = shoulder_span_x / torso_len
        is_side_setup = shoulder_span_ratio < SETUP_MAX_SHOULDER_SPAN_RATIO
        is_side_active = shoulder_span_ratio < ACTIVE_MAX_SHOULDER_SPAN_RATIO

        # 2-frame confirmed low elbow prevents a 1-frame MediaPipe jitter dip from granting free depth
        confirmed_low_elbow = (
            max(elbow_angle, self.prev_elbow_angle)
            if (self.rep_started and self.prev_elbow_angle is not None)
            else elbow_angle
        )

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Arms locked & feet elevated above shoulders)
        # ---------------------------------------------------------
        is_feet_elevated = active_ankle.y < (active_shoulder.y - SETUP_FEET_ELEVATION_DELTA)
        is_arm_lockout = elbow_angle > REP_COMPLETE_ELBOW_ANGLE
        is_plank = (
            is_side_setup
            and (elbow_angle > SETUP_ELBOW_MIN_ANGLE)
            and (body_angle > SETUP_BODY_MIN_ANGLE)
            and is_feet_elevated
        )

        if is_plank:
            self.plank_frames += 1
        else:
            self.plank_frames = max(0, self.plank_frames - 1)

        if self.plank_frames > SETUP_MIN_READY_FRAMES:
            self.is_ready = True

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                feedback_msg = "Turn sideways to camera (side view)"
            elif not is_feet_elevated:
                feedback_msg = "Elevate feet higher on box/bench"
            else:
                feedback_msg = "Hold decline plank to begin"
            return {
                "exercise": "Decline Pushup",
                "state": self.state,
                "good_reps": self.good_reps,
                "bad_reps": self.bad_reps,
                "half_reps": self.half_reps,
                "total_reps": total_reps,
                "form_score": 0,
                "feedback": feedback_msg,
                "elbow_angle": round(elbow_angle, 1),
                "body_angle": round(body_angle, 1),
                "depth_reached": False,
                "ml_bad_prob": self.last_ml_bad_prob,
                "ml_good_prob": self.last_ml_good_prob,
            }

        # ---------------------------------------------------------
        # 2. KINEMATIC FORM TRIPWIRES (ACTIVE REP ONLY - PRESERVED CORE CHECKS)
        # ---------------------------------------------------------
        if self.rep_started and self.state in ["DESCENDING", "BOTTOM", "ASCENDING"]:
            self.min_elbow_angle = min(self.min_elbow_angle, confirmed_low_elbow)
            self.min_body_angle = min(self.min_body_angle, body_angle)

            # 0. Side View Profile Check (with mid-rep hysteresis)
            if not is_side_active:
                self.profile_frames += 1
                if self.profile_frames >= DEBOUNCE_PROFILE:
                    if self.is_side_view:
                        print(
                            f"[DECLINE PUSHUP FAULT] Lost side view: shoulder_span_ratio={shoulder_span_ratio:.2f} "
                            f"(max={ACTIVE_MAX_SHOULDER_SPAN_RATIO}), frames={self.profile_frames}",
                            flush=True,
                        )
                    self.is_side_view = False
            else:
                self.profile_frames = max(0, self.profile_frames - 1)

            # A. Feet on floor cheat
            if active_ankle.y > active_shoulder.y:
                self.flat_frames += 1
                if self.flat_frames >= DEBOUNCE_FLAT:
                    if self.is_decline_elevation:
                        print(
                            f"[DECLINE PUSHUP FAULT] Feet dropped below shoulders: ankle.y={active_ankle.y:.3f} > "
                            f"shoulder.y={active_shoulder.y:.3f}, frames={self.flat_frames}",
                            flush=True,
                        )
                    self.is_decline_elevation = False
            else:
                self.flat_frames = max(0, self.flat_frames - 1)

            # B. Core Sagging (Banana Back)
            if active_hip.y > active_shoulder.y and body_angle < SAG_BODY_ANGLE_MAX:
                self.sag_frames += 1
                if self.sag_frames >= DEBOUNCE_SAG:
                    if self.core_maintained:
                        print(
                            f"[DECLINE PUSHUP FAULT] Core sagging: body_angle={body_angle:.1f}° "
                            f"(min={SAG_BODY_ANGLE_MAX}°), hip.y={active_hip.y:.3f} > shoulder.y={active_shoulder.y:.3f}",
                            flush=True,
                        )
                    self.core_maintained = False
            else:
                self.sag_frames = max(0, self.sag_frames - 1)

            # C. Hip Piking
            if active_hip.y < active_shoulder.y and body_angle < PIKE_BODY_ANGLE_MAX:
                self.pike_frames += 1
                if self.pike_frames >= DEBOUNCE_PIKE:
                    if self.no_pike:
                        print(
                            f"[DECLINE PUSHUP FAULT] Hip piking: body_angle={body_angle:.1f}° "
                            f"(min={PIKE_BODY_ANGLE_MAX}°), hip.y={active_hip.y:.3f} < shoulder.y={active_shoulder.y:.3f}",
                            flush=True,
                        )
                    self.no_pike = False
            else:
                self.pike_frames = max(0, self.pike_frames - 1)

            # D. Neck Craning (Guarded by ear visibility)
            if ear_visible and neck_angle < NECK_MIN_ANGLE:
                self.neck_frames += 1
                if self.neck_frames >= DEBOUNCE_NECK:
                    if self.neck_neutral:
                        print(
                            f"[DECLINE PUSHUP FAULT] Neck craning: neck_angle={neck_angle:.1f}° "
                            f"(min={NECK_MIN_ANGLE}°), frames={self.neck_frames}",
                            flush=True,
                        )
                    self.neck_neutral = False
            else:
                self.neck_frames = max(0, self.neck_frames - 1)

            # E. Hand Asymmetry / Stagger Check
            if l_wrist.visibility > 0.45 and r_wrist.visibility > 0.45:
                vertical_wrist_diff = abs(l_wrist.y - r_wrist.y)
                horizontal_wrist_stagger = abs(l_wrist.x - r_wrist.x)

                if vertical_wrist_diff > MAX_WRIST_Y_DIFF or horizontal_wrist_stagger > MAX_WRIST_X_STAGGER:
                    self.hand_misalign_frames += 1
                    if self.hand_misalign_frames >= DEBOUNCE_HAND_MISALIGN:
                        if self.hands_aligned:
                            print(
                                f"[DECLINE PUSHUP FAULT] Hands misaligned: y_diff={vertical_wrist_diff:.3f} "
                                f"(max={MAX_WRIST_Y_DIFF}), x_stagger={horizontal_wrist_stagger:.3f} "
                                f"(max={MAX_WRIST_X_STAGGER})",
                                flush=True,
                            )
                        self.hands_aligned = False
                else:
                    self.hand_misalign_frames = max(0, self.hand_misalign_frames - 1)

            # F. Shoulder-to-Elbow Vertical Alignment Fault (Elbows Flared)
            if self.state in ["DESCENDING", "BOTTOM"] and confirmed_low_elbow <= VERTICAL_CHECK_ELBOW_ANGLE:
                dx_elbow = abs(active_shoulder.x - active_elbow.x)
                dy_elbow = max(abs(active_elbow.y - active_shoulder.y), 0.02)
                elbow_vertical_tilt = float(np.degrees(np.arctan2(dx_elbow, dy_elbow)))

                if elbow_vertical_tilt <= MIN_ELBOW_VERTICAL_DEVIATION_DEG:
                    self.elbow_vertical_frames += 1
                    if self.elbow_vertical_frames >= DEBOUNCE_ELBOW_VERTICAL or confirmed_low_elbow <= FULL_DEPTH_ELBOW_ANGLE:
                        if self.elbow_not_vertical_aligned:
                            print(
                                f"[DECLINE PUSHUP FAULT] Shoulder & elbow vertically aligned (flared): "
                                f"tilt={elbow_vertical_tilt:.1f}° (must be > {MIN_ELBOW_VERTICAL_DEVIATION_DEG}°), "
                                f"elbow_angle={elbow_angle:.1f}°",
                                flush=True,
                            )
                        self.elbow_not_vertical_aligned = False
                else:
                    self.elbow_vertical_frames = max(0, self.elbow_vertical_frames - 1)
            else:
                self.elbow_vertical_frames = max(0, self.elbow_vertical_frames - 1)

        # ---------------------------------------------------------
        # 3. STATE MACHINE (FIXED ASCENDING<->DESCENDING PING-PONG + REBOUND/STALL)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_plank:
                self.unlock_frames += 1
                self.locked_repush_frames = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state = "PLANKING"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Lower chest toward floor."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor_elbow is not None and is_side_active and is_feet_elevated:
                    self.locked_bent_anchor_elbow = max(self.locked_bent_anchor_elbow, elbow_angle)
                    if (
                        (self.locked_bent_anchor_elbow - elbow_angle) >= LOCKED_BENT_REPUSH_DELTA
                        and elbow_angle <= DESCENT_START_ELBOW_ANGLE
                    ):
                        self.locked_repush_frames += 1
                        if self.locked_repush_frames >= DEBOUNCE_LOCKED_REPUSH:
                            self.locked_bent_anchor_elbow = None
                            self.locked_repush_frames = 0
                            self._start_new_pushup(use_right, landmarks)
                            started_this_frame = True
                    else:
                        self.locked_repush_frames = max(0, self.locked_repush_frames - 1)

            if not started_this_frame:
                return {
                    "exercise": "Decline Pushup",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 0,
                    "feedback": self.current_feedback,
                    "elbow_angle": round(elbow_angle, 1),
                    "body_angle": round(body_angle, 1),
                    "depth_reached": False,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

        is_full_depth = confirmed_low_elbow <= FULL_DEPTH_ELBOW_ANGLE

        if self.state == "WAITING" and self.is_ready:
            self.state = "PLANKING"
            self.rest_exit_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower chest toward floor!"

        elif self.state == "PLANKING":
            # Graceful set-break exit: stepping off bench or turning away while resting resets cleanly
            if not is_side_active or active_ankle.y > active_shoulder.y:
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state = "WAITING"
                    self.is_ready = False
                    self.plank_frames = 0
                    self.rest_exit_frames = 0
                    self._reset_rep_tracking()
                    self.current_feedback = "Stepped out of plank. Elevate feet on bench to resume."
            else:
                self.rest_exit_frames = 0
                # Initiate DESCENDING strictly from PLANKING (fixes ASCENDING <-> DESCENDING ping-pong bug!)
                if elbow_angle <= DESCENT_START_ELBOW_ANGLE:
                    self._start_new_pushup(use_right, landmarks)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Lower chest to 90 degrees..."

        # Full ROM: 2-frame confirmed depth reached (<= 90°)
        elif self.state == "DESCENDING" and not started_this_frame and is_full_depth:
            self.depth_reached = True
            self.half_rep_frames = 0
            self.state = "BOTTOM"
            if self.post_rep_timer == 0:
                self.current_feedback = "Depth hit! Drive floor away."

        # Normal press transition from BOTTOM (requires rising >= 8° above lowest elbow point)
        elif (
            self.state == "BOTTOM"
            and elbow_angle > ASCENT_START_ELBOW_ANGLE
            and (elbow_angle - self.min_elbow_angle) >= ASCENT_MIN_RISE_DELTA
        ):
            self.state = "ASCENDING"
            self.max_ascending_elbow = elbow_angle
            self.min_ascending_shoulder_y = active_shoulder.y
            self.stall_peak_elbow = elbow_angle
            self.stall_frames = 0
            self.rebound_frames = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lock out at the top!"

        # Incomplete rep: Early reversal check with debounce
        elif (
            self.state == "DESCENDING"
            and not started_this_frame
            and not self.depth_reached
            and (elbow_angle - self.min_elbow_angle) > EARLY_ASCENT_DELTA
        ):
            self.half_rep_frames += 1
            if self.half_rep_frames >= DEBOUNCE_HALF_REP:
                self.state = "ASCENDING"
                self.max_ascending_elbow = elbow_angle
                self.min_ascending_shoulder_y = active_shoulder.y
                self.stall_peak_elbow = elbow_angle
                self.stall_frames = 0
                self.rebound_frames = 0
                self.current_feedback = "Perform a full rep! Lower chest all the way to 90°."
                print(
                    f"[DECLINE PUSHUP FAULT] Early reversal / half-rep: reversed at min_elbow_angle={self.min_elbow_angle:.1f}° "
                    f"(required <= {FULL_DEPTH_ELBOW_ANGLE}°)",
                    flush=True,
                )

        elif self.state == "ASCENDING":
            confirmed_high_elbow = (
                min(elbow_angle, self.prev_elbow_angle)
                if self.prev_elbow_angle is not None else elbow_angle
            )
            self.max_ascending_elbow = max(self.max_ascending_elbow, confirmed_high_elbow)
            self.min_ascending_shoulder_y = min(self.min_ascending_shoulder_y, active_shoulder.y)
            ascended_enough = (self.max_ascending_elbow - self.min_elbow_angle) >= MIN_ASCENT_FOR_PARTIAL_REP

            # Recovery from brief fatigue sticking-point shake ONLY if user didn't already press up meaningfully
            if not self.depth_reached and not ascended_enough and is_full_depth:
                self.depth_reached = True
                self.half_rep_frames = 0
                self.state = "BOTTOM"
                self.rebound_frames = 0
                self.stall_frames = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Depth hit! Drive floor away."
            else:
                # 1. Partial-top rebound: pressed partway up without locking out and dropped back down!
                shoulder_drop_from_peak = (active_shoulder.y - self.min_ascending_shoulder_y) / torso_len
                rebounding_down = (
                    ascended_enough
                    and PARTIAL_TOP_REBOUND_MIN_ANGLE <= self.max_ascending_elbow <= REP_COMPLETE_ELBOW_ANGLE
                    and (self.max_ascending_elbow - elbow_angle) > PARTIAL_TOP_REBOUND_DELTA
                    and (
                        shoulder_drop_from_peak >= PARTIAL_TOP_REBOUND_DROP_MIN
                        or (self.max_ascending_elbow - elbow_angle) > (PARTIAL_TOP_REBOUND_DELTA + 6.0)
                    )
                )
                if rebounding_down:
                    self.rebound_frames += 1
                    if self.rebound_frames >= DEBOUNCE_TOP_REBOUND:
                        self.full_lockout_top = False
                else:
                    self.rebound_frames = max(0, self.rebound_frames - 1)

                # 2. Bent-arm top stall: stopped pressing halfway without full lockout!
                if ascended_enough and not is_arm_lockout:
                    if elbow_angle >= self.stall_peak_elbow + ASCENDING_STALL_PROGRESS_DEG:
                        self.stall_peak_elbow = elbow_angle
                        self.stall_frames = 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= ASCENDING_STALL_FRAMES:
                            self.full_lockout_top = False
                else:
                    self.stall_frames = 0
                    self.stall_peak_elbow = elbow_angle

        if self.state == "DESCENDING" and not ((elbow_angle - self.min_elbow_angle) > EARLY_ASCENT_DELTA):
            self.half_rep_frames = max(0, self.half_rep_frames - 1)

        # Record NTU-25 skeleton frame during the entire active rep for full-rep ST-GCN evaluation
        if self.rep_started and not started_this_frame and self.state in ["DESCENDING", "BOTTOM", "ASCENDING"]:
            self.frame_buffer.append(self._extract_body_keypoints(landmarks))

        # Corroborated Eccentric Free-Fall Detector (requires BOTH elbow fold speed AND physical shoulder drop)
        if self.rep_started and not started_this_frame and self.state == "DESCENDING":
            if self.prev_elbow_angle is not None and self.prev_shoulder_y is not None:
                drop_speed = self.prev_elbow_angle - elbow_angle
                shoulder_drop_speed = (active_shoulder.y - self.prev_shoulder_y) / torso_len
                if drop_speed > ECCENTRIC_DROP_SPEED_MAX and shoulder_drop_speed > ECCENTRIC_SHOULDER_DROP_MIN:
                    self.drop_frames += 1
                    if self.drop_frames >= DEBOUNCE_DROP:
                        if self.controlled_descent:
                            print(
                                f"[DECLINE PUSHUP FAULT] Uncontrolled drop speed: {drop_speed:.1f} deg/frame, "
                                f"sh_drop={shoulder_drop_speed:.2f} (max={ECCENTRIC_DROP_SPEED_MAX})",
                                flush=True,
                            )
                        self.controlled_descent = False
                else:
                    self.drop_frames = max(0, self.drop_frames - 1)

        # Maintain previous-frame continuity across PLANKING and active rep
        if self.state in ["PLANKING", "DESCENDING", "BOTTOM", "ASCENDING"]:
            self.prev_elbow_angle = elbow_angle
            self.prev_shoulder_y = active_shoulder.y
        else:
            self.prev_elbow_angle = None
            self.prev_shoulder_y = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION (KINEMATICS + FULL-REP ST-GCN)
        # ---------------------------------------------------------
        if self.rep_started and not started_this_frame and is_arm_lockout:
            self.complete_frames += 1
        else:
            self.complete_frames = 0

        returned_to_lockout = self.complete_frames >= DEBOUNCE_COMPLETE
        rebounded_without_lockout = (not self.full_lockout_top) and (self.rebound_frames >= DEBOUNCE_TOP_REBOUND)
        stalled_without_lockout = (not self.full_lockout_top) and (self.stall_frames >= ASCENDING_STALL_FRAMES)
        incomplete_lockout_finish = rebounded_without_lockout or stalled_without_lockout

        if (
            self.rep_started
            and not started_this_frame
            and self.state in ["ASCENDING", "BOTTOM", "DESCENDING"]
            and (returned_to_lockout or incomplete_lockout_finish)
        ):
            # Ignore minor plank twitches (> 128°) ONLY if view, elevation & lockout held cleanly
            if (
                self.min_elbow_angle > MIN_VALID_REP_ELBOW_ANGLE
                and not self.depth_reached
                and self.is_side_view
                and self.is_decline_elevation
                and self.full_lockout_top
            ):
                self._reset_rep_tracking()
                self.state = "PLANKING"
                return {
                    "exercise": "Decline Pushup",
                    "state": self.state,
                    "good_reps": self.good_reps,
                    "bad_reps": self.bad_reps,
                    "half_reps": self.half_reps,
                    "total_reps": total_reps,
                    "form_score": 100,
                    "feedback": self.current_feedback,
                    "elbow_angle": round(elbow_angle, 1),
                    "body_angle": round(body_angle, 1),
                    "depth_reached": False,
                    "ml_bad_prob": self.last_ml_bad_prob,
                    "ml_good_prob": self.last_ml_good_prob,
                }

            # Evaluate the full completed rep with ST-GCN once (masked & normalized to match prepare_raw_video.py!)
            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"

            is_bad_rep = False

            if not self.is_side_view:
                self.current_feedback = "Bad rep: Stay in side view! Position body sideways and hold plank to reset."
                is_bad_rep = True
            elif not self.is_decline_elevation:
                self.current_feedback = "Bad rep: Elevate feet! Feet dropped to floor level. Hold plank to reset."
                is_bad_rep = True
            elif not self.elbow_not_vertical_aligned:
                self.current_feedback = "Bad rep: Elbows flared/aligned with shoulders! Tuck elbows back toward chest and hold plank to reset."
                is_bad_rep = True
            elif not self.hands_aligned:
                self.current_feedback = "Bad rep: Uneven hand placement! Align hands evenly and hold plank to reset."
                is_bad_rep = True
            elif not self.core_maintained:
                self.current_feedback = "Bad rep: Core collapsed! Do not sag hips. Hold plank to reset."
                is_bad_rep = True
            elif not self.no_pike:
                self.current_feedback = "Bad rep: Butt too high! Maintain straight plank and hold plank to reset."
                is_bad_rep = True
            elif not self.neck_neutral:
                self.current_feedback = "Bad rep: Neutral neck! Do not drop chin. Hold plank to reset."
                is_bad_rep = True
            elif not self.controlled_descent:
                self.current_feedback = "Bad rep: Control the negative! Do not drop to floor. Hold plank to reset."
                is_bad_rep = True
            elif not self.depth_reached and not self.full_lockout_top:
                self.current_feedback = "Bad rep: Half rep and no full lockout! Lower to 90° and press all the way up."
                is_bad_rep = True
            elif not self.depth_reached:
                self.current_feedback = "Bad rep: Incomplete depth! Lower chest to 90° and hold plank to reset."
                is_bad_rep = True
            elif not self.full_lockout_top:
                self.current_feedback = "Bad rep: Press all the way up to full arm lockout!"
                is_bad_rep = True
            elif not self.ml_posture_maintained:
                self.current_feedback = "Bad rep: AI detected elbow flare/breakdown! Hold plank to reset."
                is_bad_rep = True

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            if is_bad_rep:
                self.bad_reps += 1
                print(
                    f"[DECLINE PUSHUP REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | "
                    f"{ml_str} | min_elbow={self.min_elbow_angle:.1f}°, "
                    f"max_asc_elbow={self.max_ascending_elbow:.1f}°, min_body={self.min_body_angle:.1f}°",
                    flush=True,
                )
                if rebounded_without_lockout and is_side_active and is_feet_elevated:
                    self._start_new_pushup(use_right, landmarks)
                    self.prev_elbow_angle = elbow_angle
                    self.prev_shoulder_y = active_shoulder.y
                elif returned_to_lockout and is_plank:
                    self.state = "PLANKING"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = None
                    self._reset_rep_tracking()
                else:
                    self.state = "LOCKED_FAULT"
                    self.unlock_frames = 0
                    self.locked_bent_anchor_elbow = elbow_angle if stalled_without_lockout else None
                    self.locked_repush_frames = 0
                    self._reset_rep_tracking()
            else:
                self.good_reps += 1
                self.current_feedback = "Great decline push-up! Clean rep."
                print(
                    f"[DECLINE PUSHUP REP #{rep_num} -> GOOD REP] {ml_str} | "
                    f"min_elbow={self.min_elbow_angle:.1f}°, min_body={self.min_body_angle:.1f}°",
                    flush=True,
                )
                self.state = "PLANKING"
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Scoring (100% when PLANKING; depth penalty only while ASCENDING)
        total_reps = self.good_reps + self.bad_reps + self.half_reps
        if self.state == "PLANKING":
            form_score = 100
        else:
            form_score = max(0, min(100, int(100 - abs(elbow_angle - 90) * 0.4)))
        if not self.is_side_view: form_score -= 35
        if not self.elbow_not_vertical_aligned: form_score -= 30
        if not self.core_maintained: form_score -= 30
        if not self.no_pike: form_score -= 25
        if not self.is_decline_elevation: form_score -= 35
        if not self.hands_aligned: form_score -= 20
        if not self.neck_neutral: form_score -= 15
        if not self.controlled_descent: form_score -= 20
        if not self.full_lockout_top: form_score -= 25
        if not self.ml_posture_maintained: form_score -= 25
        if not self.depth_reached and self.state == "ASCENDING": form_score -= 25
        form_score = max(0, form_score)

        return {
            "exercise": "Decline Pushup",
            "state": self.state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": total_reps,
            "form_score": form_score,
            "feedback": self.current_feedback,
            "elbow_angle": round(elbow_angle, 1),
            "body_angle": round(body_angle, 1),
            "depth_reached": self.depth_reached,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }