import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Front-View Guard (Front View, Narrow Hands at Chest Level + Settled)
SETUP_MIN_SHOULDER_SPAN_RATIO = 0.28
ACTIVE_MIN_SHOULDER_SPAN_RATIO = 0.22
SETUP_MAX_WRIST_RATIO = 1.20
SETUP_MAX_WRIST_Y_DIFF_RATIO = 0.24
SETUP_WRIST_HIP_MARGIN_RATIO = 0.16
SETUP_WRIST_SHOULDER_MARGIN_RATIO = 0.42
SETUP_MAX_SETTLE_VELOCITY = 0.045
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 6
BASELINE_ALPHA = 0.15
MIN_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 12
PRE_REP_FRAMES = 5

# 2. Bilateral Identity, Form Diagnostics & Extreme Safety Nets
MIN_SHOULDER_WIDTH = 0.06
ELBOW_CHECK_MIN_PULL_RATIO = 2.00
SINGLE_ARM_EXT_TRIGGER = 0.95
SINGLE_ARM_OTHER_MAX_EXT = 0.35
MAX_HORIZONTAL_ASYM_RATIO = 0.75
ADVISORY_ELBOW_MIN_ANGLE = 130.0
EXTREME_ELBOW_MIN_ANGLE = 95.0
ADVISORY_SHRUG_NECK_RATIO = 0.85
ADVISORY_ARM_HEIGHT_RATIO = 0.36
EXTREME_ARM_HEIGHT_RATIO = 0.65
ADVISORY_WRIST_TILT_RATIO = 0.25
EXTREME_WRIST_TILT_RATIO = 0.55

# 3. Pull Depth, Range of Motion & Turnaround Thresholds
PULL_START_RATIO = 1.30
DEBOUNCE_PULL_START = 2
MIN_VALID_REP_PULL_RATIO = 1.38
MIN_ATTEMPT_FRAMES = 6
FULL_ROM_PULL_RATIO = 1.70
RETURN_START_RATIO = 1.48
RETURN_MIN_DROP_DELTA = 0.12
EARLY_RETURN_DELTA = 0.15
DEBOUNCE_HALF_REP = 2
DEBOUNCE_COMPLETE = 2
TURNAROUND_PULL_DELTA = 0.14
DEBOUNCE_TURNAROUND = 2

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 3
DEBOUNCE_BOTH_ARMS = 4
DEBOUNCE_DIAG = 3
DEBOUNCE_HEIGHT_TILT = 5
DEBOUNCE_EXTREME = 4

ML_FAULT_CONFIDENCE_THRESHOLD = 0.65
MIN_STGCN_REP_FRAMES = 4
SEQUENCE_LENGTH = 30
BAND_PULL_MASKED_JOINTS = (0, 12, 13, 14, 15, 16, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40

EXTREME_SAFETY = (
    ("tilt", "Bad rep: Severe diagonal tilt! Keep both hands level across your chest."),
    ("arm_height", "Bad rep: Arms drifted far from chest level! Pull horizontally at shoulder height."),
    ("bent_elbow", "Bad rep: Elbows bent sharply! Keep arms straight throughout the pull."),
)


def _ema(prev, val, alpha=BASELINE_ALPHA):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class BandPullTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.ready_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Face camera and bring hands together in front of your chest"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        resolved = os.path.join("models", "tflite", "st_gcn_band_pull_apart.tflite")
        if os.path.exists(resolved):
            try:
                self.interpreter = Interpreter(model_path=resolved)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[BAND PULL APART ST-GCN] Loaded {resolved} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[BAND PULL APART ERROR] Failed to load {resolved}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[BAND PULL APART ST-GCN] Model not found at {resolved}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.baseline_neck_ratio = None
        self.prev_setup_l_wr = self.prev_setup_r_wr = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.pull_reached = False
        self.is_front_view = self.both_arms_pulled = self.ml_ok = True
        self.max_pull_ratio = self.max_hdev_seen = self.max_tilt_seen = self.max_asym_x_seen = 0.0
        self.min_return_ratio = 9.9
        self.min_elbow_seen = 180.0
        self.prev_pull_ratio = None
        self.height_dir = None
        self.mild_flags = set()
        self.extreme_flags = set()
        self.cnt = {}
        self.frame_buffer = []

    def _step_debounce(self, key, cond, limit):
        val = (self.cnt.get(key, 0) + 1) if cond else max(0, self.cnt.get(key, 0) - 1)
        self.cnt[key] = val
        return val >= limit

    def _is_real_attempt(self):
        if self.pull_reached:
            return True
        return self.max_pull_ratio >= MIN_VALID_REP_PULL_RATIO and len(self.frame_buffer) >= MIN_ATTEMPT_FRAMES

    def _mediapipe_to_ntu25(self, landmarks):
        ntu = np.zeros((25, 3), dtype=np.float32)
        mapping = (
            (3, 0), (4, 11), (5, 13), (6, 15), (7, 19), (8, 12), (9, 14), (10, 16), (11, 20),
            (12, 23), (13, 25), (14, 27), (15, 31), (16, 24), (17, 26), (18, 28), (19, 32),
            (21, 17), (22, 21), (23, 18), (24, 22),
        )
        for ntu_i, mp_i in mapping:
            lm = landmarks[mp_i]
            ntu[ntu_i] = (lm.x, lm.y, lm.z)
        ntu[0] = (ntu[12] + ntu[16]) * 0.5
        ntu[2] = (ntu[4] + ntu[8]) * 0.5
        ntu[1] = (ntu[0] + ntu[2]) * 0.5
        ntu[20] = ntu[2]
        return ntu

    def _prepare_stgcn_sequence(self, rep_frames):
        """Aspect-invariant Z-free 2D front-view normalization (X/p90 shoulder_width, Y/p90 torso_height, Z=0) matching prepare_fit3d_data.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)

        sh_spans = np.abs(seq[:, 4, 0] - seq[:, 8, 0])
        torso_hs = np.abs(seq[:, 0, 1] - seq[:, 2, 1])
        scale_x = max(float(np.percentile(sh_spans, 90)), 0.05)
        scale_y = max(float(np.percentile(torso_hs, 90)), 0.05)

        seq[:, BAND_PULL_MASKED_JOINTS, :] = 0.0
        norm_seq = np.zeros_like(seq, dtype=np.float32)
        for i in range(SEQUENCE_LENGTH):
            frame = seq[i]
            center_xy = frame[2, :2].copy()
            for j in range(25):
                if np.any(frame[j] != 0.0):
                    norm_seq[i, j, 0] = np.clip((frame[j, 0] - center_xy[0]) / scale_x, -5.0, 5.0)
                    norm_seq[i, j, 1] = np.clip((frame[j, 1] - center_xy[1]) / scale_y, -5.0, 5.0)
                    norm_seq[i, j, 2] = 0.0
        return norm_seq

    def _evaluate_rep_with_stgcn(self):
        if self.interpreter is None or len(self.frame_buffer) < MIN_STGCN_REP_FRAMES:
            return None, None
        try:
            seq = self._prepare_stgcn_sequence(self.frame_buffer)
            shape = self.input_details[0]["shape"]
            if len(shape) == 5:
                x = np.transpose(seq, (2, 0, 1))[None, :, :, :, None]
            elif len(shape) == 4 and tuple(shape[1:]) == (3, SEQUENCE_LENGTH, 25):
                x = np.transpose(seq, (2, 0, 1))[None, :, :, :]
            else:
                x = seq[None, ...]

            self.interpreter.set_tensor(self.input_details[0]["index"], x.astype(np.float32))
            self.interpreter.invoke()
            probs = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
            p_bad, p_good = float(probs[0]), float(probs[1])
            self.last_ml_bad_prob, self.last_ml_good_prob = p_bad, p_good

            if p_bad >= ML_FAULT_CONFIDENCE_THRESHOLD:
                self.ml_ok = False
                tag = "Flagged BAD FORM on full rep"
            else:
                tag = "Approved rep"
            print(f"[BAND PULL APART ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[BAND PULL APART ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_pull(self, pull_ratio, landmarks, seed_pre_rep=True):
        prior_ratio = self.prev_pull_ratio
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_pull_ratio = prior_ratio
        self.state, self.rep_started = "PULLING", True
        self.max_pull_ratio = pull_ratio
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _ml_enrich_reason(self):
        height_cue = (
            "Bad rep: AI flagged hands dropping too low! Keep arms at chest height."
            if self.height_dir == "low"
            else "Bad rep: AI flagged hands rising too high! Keep arms at chest height."
        )
        cues = (
            ("tilt", "Bad rep: AI flagged uneven hand tilt! Pull horizontally level."),
            ("arm_height", height_cue),
            ("bent_elbow", "Bad rep: AI flagged elbows bending! Keep arms straight and extended."),
            ("shrug", "Bad rep: AI flagged shoulders shrugging! Relax your traps down."),
        )
        return next((msg for k, msg in cues if k in self.mild_flags), "Bad rep: AI flagged band pull-apart posture breakdown.")

    def _good_reminder(self):
        height_cue = (
            "Good rep! Reminder: Keep hands slightly higher at chest level."
            if self.height_dir == "low"
            else "Good rep! Reminder: Keep hands slightly lower at chest level."
        )
        cues = (
            ("tilt", "Good rep! Reminder: Keep both hands level on the same horizontal plane."),
            ("arm_height", height_cue),
            ("bent_elbow", "Good rep! Reminder: Keep your elbows slightly straighter as you pull."),
            ("shrug", "Good rep! Reminder: Relax your shoulders down away from your ears."),
        )
        return next((msg for k, msg in cues if k in self.mild_flags), "Excellent band pull-apart! Clean horizontal stretch and control.")

    def _result(self, state, form_score, feedback, elbow=0.0, pull_ratio=0.0, depth=False):
        return {
            "exercise": "Band Pull Apart",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "elbow_angle": round(elbow, 1),
            "pull_ratio": round(pull_ratio, 2),
            "knee_angle": round(elbow, 1),
            "hip_angle": 0.0,
            "depth_reached": depth,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        PL = self.mp_pose.PoseLandmark
        l_sh, r_sh = landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.RIGHT_SHOULDER.value]
        l_el, r_el = landmarks[PL.LEFT_ELBOW.value], landmarks[PL.RIGHT_ELBOW.value]
        l_wr, r_wr = landmarks[PL.LEFT_WRIST.value], landmarks[PL.RIGHT_WRIST.value]
        l_hip, r_hip = landmarks[PL.LEFT_HIP.value], landmarks[PL.RIGHT_HIP.value]
        l_ear, r_ear = landmarks[PL.LEFT_EAR.value], landmarks[PL.RIGHT_EAR.value]

        vis_core = (l_sh.visibility, r_sh.visibility, l_el.visibility, r_el.visibility, l_wr.visibility, r_wr.visibility, l_hip.visibility, r_hip.visibility)
        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping frame_buffer
        if min(vis_core) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_pull_ratio = self.prev_setup_l_wr = self.prev_setup_r_wr = None
            self.cnt["pull_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_front_view or self.pull_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    self.current_feedback = "Bad rep: Finish returning hands to center inside the frame!"
                    print(f"[BAND PULL APART REP #{self.good_reps + self.bad_reps} -> BAD REP] Reason: {self.current_feedback} | {ml_str}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.ready_frames = self.unlock_frames = self.rest_exit_frames = 0
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Face camera directly: show full upper body and arms")

        self.out_of_view_frames = 0

        # Bilateral elbow straightness, horizontal spread & front-view geometry
        min_elbow = min(calculate_angle(l_sh, l_el, l_wr), calculate_angle(r_sh, r_el, r_wr))

        raw_sh_span = abs(l_sh.x - r_sh.x)
        shoulder_width = max(raw_sh_span, MIN_SHOULDER_WIDTH)
        pull_ratio = abs(l_wr.x - r_wr.x) / shoulder_width
        confirmed_pull_ratio = min(pull_ratio, self.prev_pull_ratio) if (self.rep_started and self.prev_pull_ratio is not None) else pull_ratio

        mid_sh_x = (l_sh.x + r_sh.x) * 0.5
        l_ext = abs(l_wr.x - mid_sh_x) / shoulder_width
        r_ext = abs(r_wr.x - mid_sh_x) / shoulder_width
        asym_x = abs(l_ext - r_ext)

        avg_sh_y, avg_hip_y, avg_wr_y = (l_sh.y + r_sh.y) * 0.5, (l_hip.y + r_hip.y) * 0.5, (l_wr.y + r_wr.y) * 0.5
        torso_h = max(abs(avg_sh_y - avg_hip_y), 0.20)
        span_ratio = raw_sh_span / torso_h
        is_front_setup = span_ratio >= SETUP_MIN_SHOULDER_SPAN_RATIO
        is_front_active = span_ratio >= ACTIVE_MIN_SHOULDER_SPAN_RATIO

        ears_vis = l_ear.visibility >= MIN_VISIBILITY and r_ear.visibility >= MIN_VISIBILITY
        neck_ratio = ((abs(l_ear.y - l_sh.y) + abs(r_ear.y - r_sh.y)) * 0.5 / torso_h) if ears_vis else None

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Front View + Narrow Hands at Chest Level + Settled)
        # ---------------------------------------------------------
        if self.prev_setup_l_wr is not None and self.prev_setup_r_wr is not None:
            l_vel = math.hypot(l_wr.x - self.prev_setup_l_wr[0], l_wr.y - self.prev_setup_l_wr[1]) / torso_h
            r_vel = math.hypot(r_wr.x - self.prev_setup_r_wr[0], r_wr.y - self.prev_setup_r_wr[1]) / torso_h
            settled = l_vel <= SETUP_MAX_SETTLE_VELOCITY and r_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_l_wr, self.prev_setup_r_wr = (l_wr.x, l_wr.y), (r_wr.x, r_wr.y)

        hands_inside_body = pull_ratio < SETUP_MAX_WRIST_RATIO
        hands_aligned = (abs(l_wr.y - r_wr.y) / torso_h) < SETUP_MAX_WRIST_Y_DIFF_RATIO
        hands_above_waist = avg_wr_y < (avg_hip_y - SETUP_WRIST_HIP_MARGIN_RATIO * torso_h)
        hands_at_chest = hands_above_waist and avg_wr_y > (avg_sh_y - SETUP_WRIST_SHOULDER_MARGIN_RATIO * torso_h)
        in_setup_pose = is_front_setup and hands_inside_body and hands_aligned and hands_at_chest

        if in_setup_pose:
            self.ready_frames = (self.ready_frames + 1) if (self.is_ready or settled) else max(0, self.ready_frames - 1)
            if not self.rep_started and neck_ratio is not None and (settled or self.baseline_neck_ratio is None):
                self.baseline_neck_ratio = _ema(self.baseline_neck_ratio, neck_ratio)
            if self.ready_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.ready_frames = max(0, self.ready_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            fb = "Face the camera directly (front view)" if not is_front_setup else "Hold hands together in front of your chest"
            return self._result("WAITING", 0, fb, min_elbow, pull_ratio)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("PULLING", "TOP", "RETURNING"):
            self.max_pull_ratio = max(self.max_pull_ratio, confirmed_pull_ratio)
            self.max_asym_x_seen = max(self.max_asym_x_seen, asym_x)

            if self._step_debounce("profile", not is_front_active, DEBOUNCE_PROFILE):
                if self.is_front_view:
                    print(f"[BAND PULL APART FAULT] Lost front view: ratio={span_ratio:.2f}", flush=True)
                self.is_front_view = False

            # Bilateral horizontal pull guard (catches pinning one hand at chest and pulling only the other!)
            one_arm_only = (max(l_ext, r_ext) >= SINGLE_ARM_EXT_TRIGGER and min(l_ext, r_ext) < SINGLE_ARM_OTHER_MAX_EXT) or (pull_ratio >= 1.45 and asym_x > MAX_HORIZONTAL_ASYM_RATIO)
            if self._step_debounce("both_arms", one_arm_only, DEBOUNCE_BOTH_ARMS):
                if self.both_arms_pulled:
                    print(f"[BAND PULL APART FAULT] Single-arm or uneven pull! l_ext={l_ext:.2f}, r_ext={r_ext:.2f}", flush=True)
                self.both_arms_pulled = False

            # Check 2D elbow bend ONLY once arms open past 2.00x (prevents 2D camera foreshortening false flags when pointing forward!)
            if pull_ratio >= ELBOW_CHECK_MIN_PULL_RATIO:
                self.min_elbow_seen = min(self.min_elbow_seen, min_elbow)
                if self._step_debounce("m_elbow", min_elbow < ADVISORY_ELBOW_MIN_ANGLE, DEBOUNCE_DIAG):
                    self.mild_flags.add("bent_elbow")
                if self._step_debounce("x_elbow", min_elbow < EXTREME_ELBOW_MIN_ANGLE, DEBOUNCE_EXTREME):
                    self.extreme_flags.add("bent_elbow")

            if neck_ratio is not None and self.baseline_neck_ratio is not None:
                if self._step_debounce("m_shrug", neck_ratio < self.baseline_neck_ratio * ADVISORY_SHRUG_NECK_RATIO, DEBOUNCE_DIAG):
                    self.mild_flags.add("shrug")

            height_dev = (avg_wr_y - avg_sh_y) / torso_h
            self.max_hdev_seen = max(self.max_hdev_seen, abs(height_dev))
            if self._step_debounce("m_height", abs(height_dev) > ADVISORY_ARM_HEIGHT_RATIO, DEBOUNCE_HEIGHT_TILT):
                self.mild_flags.add("arm_height")
                self.height_dir = "low" if height_dev > 0 else "high"
            if self._step_debounce("x_height", abs(height_dev) > EXTREME_ARM_HEIGHT_RATIO, DEBOUNCE_EXTREME):
                self.extreme_flags.add("arm_height")
                self.height_dir = "low" if height_dev > 0 else "high"

            tilt_ratio = abs(l_wr.y - r_wr.y) / torso_h
            self.max_tilt_seen = max(self.max_tilt_seen, tilt_ratio)
            if self._step_debounce("m_tilt", tilt_ratio > ADVISORY_WRIST_TILT_RATIO, DEBOUNCE_HEIGHT_TILT):
                self.mild_flags.add("tilt")
            if self._step_debounce("x_tilt", tilt_ratio > EXTREME_WRIST_TILT_RATIO, DEBOUNCE_EXTREME):
                self.extreme_flags.add("tilt")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (RESTING -> PULLING -> TOP -> RETURNING)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if in_setup_pose:
                self.unlock_frames += 1
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames = "RESTING", 0
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Pull band apart outward."
            else:
                self.unlock_frames = 0
            return self._result(self.state, 0, self.current_feedback, min_elbow, pull_ratio)

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "RESTING", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Pull band apart outward!"

        elif self.state == "RESTING":
            left_rest = (not is_front_active) or (not hands_above_waist)
            if left_rest:
                self.cnt["pull_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.ready_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Resting. Face camera with hands at chest level to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                if self._step_debounce("pull_start", pull_ratio > PULL_START_RATIO, DEBOUNCE_PULL_START):
                    self._start_new_pull(pull_ratio, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Pull wide, keep arms extended..."

        elif self.state == "PULLING" and not started_this_frame:
            if confirmed_pull_ratio >= FULL_ROM_PULL_RATIO and self.both_arms_pulled:
                self.pull_reached, self.state, self.cnt["rev"] = True, "TOP", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Squeeze upper back! Return under control."
            elif self._step_debounce("rev", (self.max_pull_ratio - pull_ratio) > EARLY_RETURN_DELTA, DEBOUNCE_HALF_REP):
                self.state, self.min_return_ratio, self.cnt["turn"] = "RETURNING", pull_ratio, 0
                self.current_feedback = "Pull BOTH arms outward together!" if not self.both_arms_pulled else "Perform a full rep! Pull wide until band touches chest."
                print(f"[BAND PULL APART FAULT] Early return before full pull: max_ratio={self.max_pull_ratio:.2f}", flush=True)

        elif self.state == "TOP" and pull_ratio < RETURN_START_RATIO and (self.max_pull_ratio - pull_ratio) >= RETURN_MIN_DROP_DELTA:
            self.state, self.min_return_ratio, self.cnt["turn"] = "RETURNING", pull_ratio, 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Control the band back to center..."

        elif self.state == "RETURNING":
            self.min_return_ratio = min(self.min_return_ratio, pull_ratio)
            if not self.pull_reached and confirmed_pull_ratio >= FULL_ROM_PULL_RATIO and self.both_arms_pulled:
                self.pull_reached, self.state = True, "TOP"
                self.cnt["rev"] = self.cnt["turn"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Squeeze upper back! Return under control."
            else:
                clean_turn = self.min_return_ratio < SETUP_MAX_WRIST_RATIO and (pull_ratio - self.min_return_ratio) >= TURNAROUND_PULL_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

        if self.rep_started and not started_this_frame and self.state in ("PULLING", "TOP", "RETURNING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        self.prev_pull_ratio = pull_ratio if self.state in ("RESTING", "PULLING", "TOP", "RETURNING") else None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_center = self._step_debounce("complete", self.rep_started and not started_this_frame and hands_inside_body, DEBOUNCE_COMPLETE)
        turned_center = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        dropped_to_rest = self._step_debounce("drop_rest", self.rep_started and not started_this_frame and not hands_above_waist, 6)

        if self.rep_started and not started_this_frame and self.state in ("RETURNING", "TOP", "PULLING") and (returned_center or turned_center or dropped_to_rest):
            if not self._is_real_attempt():
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                if dropped_to_rest or not is_front_active:
                    self.state, self.is_ready, self.ready_frames = "WAITING", False, 0
                    self._clear_baselines()
                    return self._result("WAITING", 0, "Resting. Face camera with hands at chest level to resume.", min_elbow, pull_ratio)
                self.state = "RESTING"
                return self._result("RESTING", 100, self.current_feedback, min_elbow, pull_ratio)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_front_view:
                reason = "Bad rep: Face the camera directly! Do not turn sideways."
            elif not self.both_arms_pulled:
                reason = "Bad rep: Pull BOTH arms outward together! Do not keep one hand centered."
            elif not self.pull_reached:
                reason = "Bad rep: Half rep! Pull the band wider until it touches your chest."
            elif not self.ml_ok:
                reason = self._ml_enrich_reason()
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + 1
            lost_profile = not self.is_front_view
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[BAND PULL APART REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"max_pull={self.max_pull_ratio:.2f}, min_elbow={self.min_elbow_seen:.1f}°, "
                    f"hdev={self.max_hdev_seen:.2f}, tilt={self.max_tilt_seen:.2f}, asym_x={self.max_asym_x_seen:.2f}",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = self._good_reminder()
                print(
                    f"[BAND PULL APART REP #{rep_num} -> GOOD REP] {ml_str} | "
                    f"max_pull={self.max_pull_ratio:.2f}, min_elbow={self.min_elbow_seen:.1f}°, "
                    f"hdev={self.max_hdev_seen:.2f}, tilt={self.max_tilt_seen:.2f}, asym_x={self.max_asym_x_seen:.2f}",
                    flush=True,
                )

            self.pre_rep_buffer.clear()
            if dropped_to_rest:
                self.state, self.is_ready, self.ready_frames = "WAITING", False, 0
                self._clear_baselines()
                self._reset_rep_tracking()
            elif lost_profile:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self._reset_rep_tracking()
            elif turned_center and is_front_active and hands_above_waist:
                self._start_new_pull(pull_ratio, landmarks, seed_pre_rep=False)
                self.prev_pull_ratio = pull_ratio
            else:
                self.state = "RESTING"
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100
        if not self.is_front_view: score -= 35
        if not self.both_arms_pulled: score -= 40
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.pull_reached and self.state == "RETURNING": score -= 25

        return self._result(self.state, max(0, score), self.current_feedback, min_elbow, pull_ratio, self.pull_reached)
