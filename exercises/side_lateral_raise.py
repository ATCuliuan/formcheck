import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Front View, Both Arms Hanging + Settled)
SETUP_MIN_SHOULDER_SPAN_RATIO = 0.23
ACTIVE_MIN_SHOULDER_SPAN_RATIO = 0.18
SETUP_MAX_ABDUCTION_ANGLE = 34.0
SETUP_MIN_ELBOW_ANGLE = 110.0
SETUP_MAX_SETTLE_VELOCITY = 0.045
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 6
MIN_VISIBILITY = 0.35
LEG_VISIBILITY = 0.40
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 14
PRE_REP_FRAMES = 5

# 2. Bilateral Identity, Form Diagnostics & Extreme Safety Nets
MAX_ARM_ASYMMETRY_DEG = 28.0
SINGLE_ARM_LIFT_TRIGGER_DEG = 42.0
ADVISORY_MIN_ELBOW_BEND = 105.0
EXTREME_MIN_ELBOW_BEND = 72.0
ADVISORY_TORSO_SWING_RATIO = 0.38
EXTREME_TORSO_SWING_RATIO = 0.65
ADVISORY_SHRUG_NECK_FACTOR = 0.60
ADVISORY_WRIST_HIKE_RATIO = 0.28
ADVISORY_OVER_RAISE_ANGLE = 110.0
EXTREME_OVER_RAISE_ANGLE = 135.0
ADVISORY_OVER_RAISE_WRIST_RATIO = 0.30
ADVISORY_DROP_SPEED_MAX = 32.0

# 3. Range of Motion, Half-Rep & Turnaround Thresholds
ASCENDING_START_ANGLE = 42.0
DEBOUNCE_RAISE_START = 3
MIN_ATTEMPT_PEAK_ANGLE = 48.0
MIN_SINGLE_ARM_ATTEMPT_ANGLE = 55.0
MIN_ATTEMPT_FRAMES = 6
FULL_RAISE_MIN_ANGLE = 68.0
DESCENDING_START_ANGLE = 60.0
DESCENDING_MIN_DROP_DELTA = 8.0
EARLY_REVERSAL_DELTA = 10.0
REP_COMPLETE_ANGLE = 35.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_RISE_DELTA = 8.0
DEBOUNCE_TURNAROUND = 2

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_FRONT = 4
DEBOUNCE_BOTH_ARMS = 4
DEBOUNCE_DIAG = 5
DEBOUNCE_EXTREME = 4
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 4

ML_FAULT_CONFIDENCE_THRESHOLD = 0.65
MIN_STGCN_REP_FRAMES = 4
SEQUENCE_LENGTH = 30
LATERAL_RAISE_MASKED_JOINTS = (0, 12, 13, 14, 15, 16, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("over_raise", "Bad rep: AI flagged raising too high! Stop right at shoulder height."),
    ("bent_arms", "Bad rep: AI flagged elbows bending too much! Keep only a soft bend."),
    ("torso_swing", "Bad rep: AI flagged torso swinging! Brace core and stay upright."),
    ("shrug", "Bad rep: AI flagged shoulders shrugging! Keep traps relaxed down."),
    ("wrist_hike", "Bad rep: AI flagged wrists hiking above elbows! Lead with elbows."),
)
EXTREME_SAFETY = (
    ("over_raise", "Bad rep: Raised way overhead! Stop at shoulder height (90°)."),
    ("bent_arms", "Bad rep: Deep bicep curl cheat! Keep arms mostly straight with a soft bend."),
    ("torso_swing", "Bad rep: Severe torso swing! Brace your core and lift strictly."),
)
GOOD_REMINDERS = (
    ("over_raise", "Good rep! Reminder: Stop right around shoulder height without over-raising."),
    ("bent_arms", "Good rep! Reminder: Keep elbows slightly straighter with a soft bend."),
    ("torso_swing", "Good rep! Reminder: Brace your core tightly to avoid slight torso sway."),
    ("shrug", "Good rep! Reminder: Keep your shoulders relaxed down away from ears."),
    ("wrist_hike", "Good rep! Reminder: Lead with your elbows rather than hiking wrists."),
    ("knee_bounce", "Good rep! Reminder: Strict raise only, avoid leg bounce."),
    ("fast_drop", "Good rep! Reminder: Lower the dumbbells slower with eccentric control."),
)


def _ema(prev, val, alpha=0.10):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class LateralRaiseTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.standing_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Face camera directly and let both arms hang down"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        resolved = os.path.join("models", "tflite", "st_gcn_side_lateral_raise.tflite")
        if os.path.exists(resolved):
            try:
                self.interpreter = Interpreter(model_path=resolved)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[LATERAL RAISE ST-GCN] Loaded {resolved} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[LATERAL RAISE ERROR] Failed to load {resolved}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[LATERAL RAISE ST-GCN] Model not found at {resolved}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.baseline_knee_angle = self.baseline_hip_y = self.baseline_neck_ratio = None
        self.prev_setup_l_wr = self.prev_setup_r_wr = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.target_height_reached = False
        self.is_front_view = self.both_arms_raised = self.ml_ok = True
        self.max_abduction = self.max_single_arm_abduction = 0.0
        self.min_return_abduction = self.min_elbow_seen = 180.0
        self.max_sway_seen = self.max_asym_seen = 0.0
        self.prev_min_abd = self.prev_max_abd = None
        self.mild_flags = set()
        self.extreme_flags = set()
        self.cnt = {}
        self.frame_buffer = []

    def _step_debounce(self, key, cond, limit):
        val = (self.cnt.get(key, 0) + 1) if cond else max(0, self.cnt.get(key, 0) - 1)
        self.cnt[key] = val
        return val >= limit

    def _is_real_attempt(self):
        if self.target_height_reached:
            return True
        if len(self.frame_buffer) < MIN_ATTEMPT_FRAMES:
            return False
        thresh = MIN_ATTEMPT_PEAK_ANGLE if self.both_arms_raised else MIN_SINGLE_ARM_ATTEMPT_ANGLE
        return self.max_single_arm_abduction >= thresh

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

        seq[:, LATERAL_RAISE_MASKED_JOINTS, :] = 0.0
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
            print(f"[LATERAL RAISE ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[LATERAL RAISE ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_raise(self, min_abd, max_abd, landmarks, seed_pre_rep=True):
        prior_min, prior_max = self.prev_min_abd, self.prev_max_abd
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_min_abd, self.prev_max_abd = prior_min, prior_max
        self.state, self.rep_started = "ASCENDING", True
        self.max_abduction, self.max_single_arm_abduction = min_abd, max_abd
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, elbow_bend=0.0, abd=0.0, depth=False):
        return {
            "exercise": "Lateral Raise",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "elbow_bend": round(elbow_bend, 1),
            "abduction_angle": round(abd, 1),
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
        l_kn, r_kn = landmarks[PL.LEFT_KNEE.value], landmarks[PL.RIGHT_KNEE.value]
        l_an, r_an = landmarks[PL.LEFT_ANKLE.value], landmarks[PL.RIGHT_ANKLE.value]
        l_ear, r_ear = landmarks[PL.LEFT_EAR.value], landmarks[PL.RIGHT_EAR.value]

        vis_core = (l_sh.visibility, r_sh.visibility, l_el.visibility, r_el.visibility, l_wr.visibility, r_wr.visibility, l_hip.visibility, r_hip.visibility)
        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping frame_buffer
        if min(vis_core) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_min_abd = self.prev_max_abd = self.prev_setup_l_wr = self.prev_setup_r_wr = None
            self.cnt["raise_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_front_view or self.target_height_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    self.current_feedback = "Bad rep: Finish lowering both arms inside the frame!"
                    print(f"[LATERAL RAISE REP #{self.good_reps + self.bad_reps} -> BAD REP] Reason: {self.current_feedback} | {ml_str}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.standing_frames = self.unlock_frames = self.rest_exit_frames = 0
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Step back to show full torso and both arms")

        self.out_of_view_frames = 0

        # Bilateral kinematics & front-view geometry
        l_abd, r_abd = calculate_angle(l_hip, l_sh, l_el), calculate_angle(r_hip, r_sh, r_el)
        min_abd, max_abd, arm_diff = min(l_abd, r_abd), max(l_abd, r_abd), abs(l_abd - r_abd)
        confirmed_min_abd = min(min_abd, self.prev_min_abd) if (self.rep_started and self.prev_min_abd is not None) else min_abd
        confirmed_max_abd = min(max_abd, self.prev_max_abd) if (self.rep_started and self.prev_max_abd is not None) else max_abd
        min_elbow_bend = min(calculate_angle(l_sh, l_el, l_wr), calculate_angle(r_sh, r_el, r_wr))

        avg_sh_y, current_hip_y = (l_sh.y + r_sh.y) * 0.5, (l_hip.y + r_hip.y) * 0.5
        torso_h = max(abs(avg_sh_y - current_hip_y), 0.20)
        raw_sh_span = abs(l_sh.x - r_sh.x)
        span_ratio = raw_sh_span / torso_h
        is_front_setup = span_ratio >= SETUP_MIN_SHOULDER_SPAN_RATIO
        is_front_active = span_ratio >= ACTIVE_MIN_SHOULDER_SPAN_RATIO

        ears_vis = l_ear.visibility >= MIN_VISIBILITY and r_ear.visibility >= MIN_VISIBILITY
        neck_ratio = ((abs(l_ear.y - l_sh.y) + abs(r_ear.y - r_sh.y)) * 0.5 / torso_h) if ears_vis else None

        l_leg_vis = l_kn.visibility >= LEG_VISIBILITY and l_an.visibility >= LEG_VISIBILITY and 0.0 <= l_kn.y <= 1.05 and 0.0 <= l_an.y <= 1.05
        r_leg_vis = r_kn.visibility >= LEG_VISIBILITY and r_an.visibility >= LEG_VISIBILITY and 0.0 <= r_kn.y <= 1.05 and 0.0 <= r_an.y <= 1.05
        leg_angles = ([calculate_angle(l_hip, l_kn, l_an)] if l_leg_vis else []) + ([calculate_angle(r_hip, r_kn, r_an)] if r_leg_vis else [])
        current_knee_angle = min(leg_angles) if leg_angles else None

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Front View + Both Arms Resting + Settled)
        # ---------------------------------------------------------
        is_resting_setup = is_front_setup and max_abd < SETUP_MAX_ABDUCTION_ANGLE and min_elbow_bend >= SETUP_MIN_ELBOW_ANGLE

        if self.prev_setup_l_wr is not None and self.prev_setup_r_wr is not None:
            l_vel = math.hypot(l_wr.x - self.prev_setup_l_wr[0], l_wr.y - self.prev_setup_l_wr[1]) / torso_h
            r_vel = math.hypot(r_wr.x - self.prev_setup_r_wr[0], r_wr.y - self.prev_setup_r_wr[1]) / torso_h
            settled = l_vel <= SETUP_MAX_SETTLE_VELOCITY and r_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_l_wr, self.prev_setup_r_wr = (l_wr.x, l_wr.y), (r_wr.x, r_wr.y)

        if is_resting_setup:
            self.standing_frames = (self.standing_frames + 1) if (self.is_ready or settled) else max(0, self.standing_frames - 1)
            if not self.rep_started:
                if neck_ratio is not None and (settled or self.baseline_neck_ratio is None):
                    self.baseline_neck_ratio = _ema(self.baseline_neck_ratio, neck_ratio)
                if settled or self.baseline_hip_y is None:
                    self.baseline_hip_y = _ema(self.baseline_hip_y, current_hip_y)
                if current_knee_angle is not None and (settled or self.baseline_knee_angle is None):
                    self.baseline_knee_angle = _ema(self.baseline_knee_angle, current_knee_angle)
            if self.standing_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.standing_frames = max(0, self.standing_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            fb = "Face the camera directly (front view required)" if not is_front_setup else "Let both arms hang down by your sides to begin"
            return self._result("WAITING", 0, fb, min_elbow_bend, min_abd)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("ASCENDING", "TOP", "DESCENDING"):
            self.max_abduction = max(self.max_abduction, confirmed_min_abd)
            self.max_single_arm_abduction = max(self.max_single_arm_abduction, confirmed_max_abd)
            self.min_elbow_seen = min(self.min_elbow_seen, min_elbow_bend)
            self.max_asym_seen = max(self.max_asym_seen, arm_diff)

            if self._step_debounce("front", not is_front_active, DEBOUNCE_FRONT):
                if self.is_front_view:
                    print(f"[LATERAL RAISE FAULT] Lost front view: ratio={span_ratio:.2f}", flush=True)
                self.is_front_view = False

            single_or_uneven = (max_abd >= SINGLE_ARM_LIFT_TRIGGER_DEG and min_abd < 32.0) or arm_diff > MAX_ARM_ASYMMETRY_DEG
            if self._step_debounce("both_arms", single_or_uneven, DEBOUNCE_BOTH_ARMS):
                if self.both_arms_raised:
                    print(f"[LATERAL RAISE FAULT] Single-arm or uneven raise! L={l_abd:.1f}°, R={r_abd:.1f}°", flush=True)
                self.both_arms_raised = False
                if self.post_rep_timer == 0:
                    self.current_feedback = "Raise BOTH arms together at the same time!"

            if self._step_debounce("m_elbow", min_elbow_bend < ADVISORY_MIN_ELBOW_BEND, DEBOUNCE_DIAG):
                self.mild_flags.add("bent_arms")
            if self._step_debounce("x_elbow", min_elbow_bend < EXTREME_MIN_ELBOW_BEND, DEBOUNCE_EXTREME):
                self.extreme_flags.add("bent_arms")

            torso_swing_ratio = abs((l_sh.x + r_sh.x) * 0.5 - (l_hip.x + r_hip.x) * 0.5) / torso_h
            self.max_sway_seen = max(self.max_sway_seen, torso_swing_ratio)
            if self._step_debounce("m_torso", torso_swing_ratio > ADVISORY_TORSO_SWING_RATIO, DEBOUNCE_DIAG):
                self.mild_flags.add("torso_swing")
            if self._step_debounce("x_torso", torso_swing_ratio > EXTREME_TORSO_SWING_RATIO, DEBOUNCE_EXTREME):
                self.extreme_flags.add("torso_swing")

            if neck_ratio is not None and self.baseline_neck_ratio is not None:
                if self._step_debounce("m_shrug", neck_ratio < self.baseline_neck_ratio * ADVISORY_SHRUG_NECK_FACTOR, DEBOUNCE_DIAG):
                    self.mild_flags.add("shrug")

            wrist_hike = (l_el.y - l_wr.y) / torso_h > ADVISORY_WRIST_HIKE_RATIO or (r_el.y - r_wr.y) / torso_h > ADVISORY_WRIST_HIKE_RATIO
            if self._step_debounce("m_wrist", wrist_hike, DEBOUNCE_DIAG):
                self.mild_flags.add("wrist_hike")

            wrist_over_sh = (l_sh.y - l_wr.y) / torso_h > ADVISORY_OVER_RAISE_WRIST_RATIO or (r_sh.y - r_wr.y) / torso_h > ADVISORY_OVER_RAISE_WRIST_RATIO
            if self._step_debounce("m_over", max_abd > ADVISORY_OVER_RAISE_ANGLE or wrist_over_sh, DEBOUNCE_EXTREME):
                self.mild_flags.add("over_raise")
            if self._step_debounce("x_over", max_abd > EXTREME_OVER_RAISE_ANGLE, DEBOUNCE_EXTREME):
                self.extreme_flags.add("over_raise")

            # Scale vertical hip bounce by vertical torso_h (aspect-ratio invariant)
            hip_drop_norm = (current_hip_y - self.baseline_hip_y) / torso_h if self.baseline_hip_y is not None else 0.0
            knee_deflect = abs(current_knee_angle - self.baseline_knee_angle) if (self.baseline_knee_angle is not None and current_knee_angle is not None) else 0.0
            if self._step_debounce("m_knee", self.state == "ASCENDING" and (hip_drop_norm > 0.07 or knee_deflect > 8.0), 3):
                self.mild_flags.add("knee_bounce")

            if self.state == "DESCENDING" and self.prev_max_abd is not None:
                if self._step_debounce("m_drop", (self.prev_max_abd - max_abd) > ADVISORY_DROP_SPEED_MAX, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (RESTING -> ASCENDING -> TOP -> DESCENDING)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_resting_setup:
                self.unlock_frames += 1
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames = "RESTING", 0
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Raise BOTH arms out to shoulder height."
            else:
                self.unlock_frames = 0
            return self._result(self.state, 0, self.current_feedback, min_elbow_bend, min_abd)

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "RESTING", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Raise BOTH arms out to shoulder height!"

        elif self.state == "RESTING":
            if not is_front_active:
                self.cnt["raise_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.standing_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Face the camera directly with arms at sides to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                if self._step_debounce("raise_start", max_abd > ASCENDING_START_ANGLE, DEBOUNCE_RAISE_START):
                    self._start_new_raise(min_abd, max_abd, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Raise both dumbbells evenly to shoulder height..."

        elif self.state == "ASCENDING" and not started_this_frame:
            if confirmed_min_abd >= FULL_RAISE_MIN_ANGLE and self.both_arms_raised:
                self.target_height_reached, self.state, self.cnt["rev"] = True, "TOP", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Shoulder height reached! Lower slowly under control."
            elif self._step_debounce("rev", (self.max_single_arm_abduction - max_abd) > EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP):
                self.state, self.min_return_abduction, self.cnt["turn"] = "DESCENDING", max_abd, 0
                self.current_feedback = "One arm stayed down! Raise both arms together." if not self.both_arms_raised else "Half rep: Lowering arms early..."
                print(f"[LATERAL RAISE FAULT] Early reversal: min_peak={self.max_abduction:.1f}°, max_peak={self.max_single_arm_abduction:.1f}°", flush=True)

        elif self.state == "TOP" and max_abd < DESCENDING_START_ANGLE and (self.max_single_arm_abduction - max_abd) >= DESCENDING_MIN_DROP_DELTA:
            self.state, self.min_return_abduction, self.cnt["turn"] = "DESCENDING", max_abd, 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Control the weight down..."

        elif self.state == "DESCENDING":
            self.min_return_abduction = min(self.min_return_abduction, max_abd)
            if not self.target_height_reached and confirmed_min_abd >= FULL_RAISE_MIN_ANGLE and self.both_arms_raised:
                self.target_height_reached, self.state = True, "TOP"
                self.cnt["rev"] = self.cnt["turn"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Shoulder height reached! Lower slowly under control."
            else:
                clean_turn = self.min_return_abduction <= REP_COMPLETE_ANGLE and (max_abd - self.min_return_abduction) >= TURNAROUND_RISE_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

        if self.rep_started and not started_this_frame and self.state in ("ASCENDING", "TOP", "DESCENDING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("RESTING", "ASCENDING", "TOP", "DESCENDING"):
            self.prev_min_abd, self.prev_max_abd = min_abd, max_abd
        else:
            self.prev_min_abd = self.prev_max_abd = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_sides = self._step_debounce("complete", self.rep_started and not started_this_frame and max_abd <= REP_COMPLETE_ANGLE, DEBOUNCE_COMPLETE)
        turned_bottom = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND

        if self.rep_started and not started_this_frame and self.state in ("DESCENDING", "TOP", "ASCENDING") and (returned_sides or turned_bottom):
            if not self._is_real_attempt():
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                if is_front_active:
                    self.state = "RESTING"
                    return self._result("RESTING", 100, self.current_feedback, min_elbow_bend, min_abd)
                self.state, self.is_ready, self.standing_frames = "WAITING", False, 0
                self._clear_baselines()
                return self._result("WAITING", 0, "Face the camera directly with arms at sides to resume.", min_elbow_bend, min_abd)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_front_view:
                reason = "Bad rep: Face the camera directly! Return arms to sides to reset."
            elif not self.both_arms_raised:
                reason = "Bad rep: Raise BOTH arms together! Do not lift only one arm."
            elif not self.target_height_reached:
                reason = "Bad rep: Half rep! Lift both arms all the way to shoulder height."
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged side lateral raise posture or arm mechanics breakdown.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + 1
            lost_profile = not self.is_front_view
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[LATERAL RAISE REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_peak={self.max_abduction:.1f}°, max_peak={self.max_single_arm_abduction:.1f}°, "
                    f"min_elbow={self.min_elbow_seen:.1f}°, sway={self.max_sway_seen:.2f}, asym={self.max_asym_seen:.1f}°",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Clean Lateral Raise! Great bilateral shoulder isolation.")
                print(
                    f"[LATERAL RAISE REP #{rep_num} -> GOOD REP] {ml_str} | "
                    f"min_peak={self.max_abduction:.1f}°, min_elbow={self.min_elbow_seen:.1f}°, "
                    f"sway={self.max_sway_seen:.2f}, asym={self.max_asym_seen:.1f}°",
                    flush=True,
                )

            # Never lock out continuous sets on form/ROM faults; only lock if front view was lost
            self.pre_rep_buffer.clear()
            if lost_profile:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self._reset_rep_tracking()
            elif turned_bottom and is_front_active:
                self._start_new_raise(min_abd, max_abd, landmarks, seed_pre_rep=False)
                self.prev_min_abd, self.prev_max_abd = min_abd, max_abd
            else:
                self.state = "RESTING"
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "RESTING" else int(max(0.0, min(1.0, min_abd / 70.0)) * 100)
        if not self.is_front_view: score -= 35
        if not self.both_arms_raised: score -= 40
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.target_height_reached and self.state == "DESCENDING": score -= 25

        return self._result(self.state, max(0, score), self.current_feedback, min_elbow_bend, min_abd, self.target_height_reached)
