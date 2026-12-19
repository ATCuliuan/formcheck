import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Front View, Racked at Shoulder Level + Settled)
SETUP_RACKED_MAX_ELBOW_ANGLE = 120.0
SETUP_WRIST_HIP_MARGIN_RATIO = 0.15
SETUP_MIN_FRONT_SPAN_RATIO = 0.34
ACTIVE_MIN_FRONT_SPAN_RATIO = 0.28
SETUP_MAX_SETTLE_VELOCITY = 0.045
SETUP_MIN_READY_FRAMES = 5
UNLOCK_RESET_FRAMES = 6
MIN_KEYPOINT_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 12
PRE_REP_FRAMES = 5

# 2. Identity Guard, Form Diagnostics & Extreme Safety Nets
STRAIGHT_ARM_SWING_ANGLE = 135.0
SWING_WRIST_SHOULDER_MARGIN_RATIO = 0.14
SINGLE_ARM_TRIGGER_ANGLE = 138.0
SINGLE_ARM_OTHER_MAX_ANGLE = 105.0
MAX_ELBOW_ASYMMETRY_DEG = 42.0
ADVISORY_ELBOW_FLARE_RATIO = 0.88
EXTREME_ELBOW_FLARE_RATIO = 1.08
ADVISORY_ELBOW_OUTSIDE_WRIST_RATIO = 0.22
EXTREME_ELBOW_OUTSIDE_WRIST_RATIO = 0.34
ADVISORY_TORSO_LATERAL_RATIO = 0.22
EXTREME_TORSO_LATERAL_RATIO = 0.40
ADVISORY_WRIST_ASYMMETRY_RATIO = 0.30
EXTREME_WRIST_ASYMMETRY_RATIO = 0.52

# 3. Press Depth, Extension & Range of Motion
PRESS_START_ELBOW_ANGLE = 122.0
PRESS_START_MIN_FLOOR = 95.0
PRESS_START_GAIN_OFFSET = 18.0
DEBOUNCE_PRESS_START = 2
MIN_VALID_REP_ELBOW_GAIN = 16.0
MIN_ATTEMPT_FRAMES = 6
FULL_LOCKOUT_MIN_ANGLE = 155.0
HALF_PRESS_THRESHOLD_ANGLE = 155.0
LOWERING_START_ELBOW_ANGLE = 142.0
LOWERING_MIN_DROP_DELTA = 8.0
EARLY_REVERSAL_DELTA = 10.0
REP_COMPLETE_ELBOW_ANGLE = 118.0
REP_COMPLETE_MIN_FLOOR = 88.0
REP_COMPLETE_GAIN_OFFSET = 12.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_RISE_DELTA = 10.0
DEBOUNCE_TURNAROUND = 2

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_VIEW = 3
DEBOUNCE_BOTH_ARMS = 4
DEBOUNCE_DIAG = 3
DEBOUNCE_EXTREME = 3
DEBOUNCE_HALF_PRESS = 3

ML_FAULT_CONFIDENCE_THRESHOLD = 0.65
MIN_STGCN_REP_FRAMES = 4
SEQUENCE_LENGTH = 30
OHP_MASKED_JOINTS = (0, 12, 13, 14, 15, 16, 17, 18, 19)
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("uneven", "Bad rep: AI flagged uneven pressing! Drive both arms up evenly."),
    ("torso_sway", "Bad rep: AI flagged lateral spine lean! Brace core and stay upright."),
    ("flare", "Bad rep: AI flagged elbows flaring wide! Keep elbows stacked under wrists."),
)
EXTREME_SAFETY = (
    ("torso_sway", "Bad rep: Severe side lean! Keep your spine upright and core braced."),
    ("uneven", "Bad rep: Severe uneven pressing! One arm lagged far behind."),
    ("flare", "Bad rep: Extreme elbow winging! Keep elbows stacked under wrists."),
)
GOOD_REMINDERS = (
    ("flare", "Good rep! Reminder: Keep elbows stacked directly under wrists."),
    ("torso_sway", "Good rep! Reminder: Brace your core to avoid slight lateral lean."),
    ("uneven", "Good rep! Reminder: Press both dumbbells up at the same pace."),
)


def _ema(prev, val, alpha=0.12):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class DumbbellOverheadShoulderPressTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.racked_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Face camera and bring dumbbells to shoulder level"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking(is_proper_racked_stance=False)

        self.interpreter = None
        resolved = os.path.join("models", "tflite", "st_gcn_dumbbell_overhead_shoulder_press.tflite")
        if os.path.exists(resolved):
            try:
                self.interpreter = Interpreter(model_path=resolved)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[OVERHEAD PRESS ST-GCN] Loaded {resolved} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[OVERHEAD PRESS ERROR] Failed to load {resolved}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[OVERHEAD PRESS ST-GCN] Model not found at {resolved}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.base_racked_elbow = None
        self.prev_setup_l_wr = self.prev_setup_r_wr = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self, is_proper_racked_stance=False):
        self.rep_started = self.lockout_reached = self.half_press_reached = False
        self.started_from_racked = is_proper_racked_stance
        self.straight_arm_swing = False
        self.is_front_view = self.both_arms_pressed = self.ml_ok = True
        self.rep_start_elbow = 85.0
        self.max_reach_angle = self.max_single_elbow = 0.0
        self.min_return_elbow = 180.0
        self.max_flare_seen = self.max_lat_seen = self.max_asym_seen = 0.0
        self.prev_min_elbow = self.prev_max_elbow = None
        self.mild_flags = set()
        self.extreme_flags = set()
        self.cnt = {}
        self.frame_buffer = []

    def _step_debounce(self, key, cond, limit):
        val = (self.cnt.get(key, 0) + 1) if cond else max(0, self.cnt.get(key, 0) - 1)
        self.cnt[key] = val
        return val >= limit

    def _is_real_attempt(self):
        if self.lockout_reached:
            return True
        if len(self.frame_buffer) < MIN_ATTEMPT_FRAMES:
            return False
        return (self.max_single_elbow - self.rep_start_elbow) >= MIN_VALID_REP_ELBOW_GAIN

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

        seq[:, OHP_MASKED_JOINTS, :] = 0.0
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
            print(f"[OVERHEAD PRESS ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[OVERHEAD PRESS ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_press(self, min_elbow, max_elbow, is_racked, landmarks, seed_pre_rep=True):
        prior_min, prior_max = self.prev_min_elbow, self.prev_max_elbow
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking(is_proper_racked_stance=is_racked)
        self.prev_min_elbow, self.prev_max_elbow = prior_min, prior_max
        self.state, self.rep_started = "PRESSING", True
        base = self.base_racked_elbow if self.base_racked_elbow is not None else min_elbow
        self.rep_start_elbow = min(base, min_elbow, prior_min if prior_min is not None else min_elbow)
        self.max_reach_angle, self.max_single_elbow = min_elbow, max_elbow
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, elbow=0.0, depth=False):
        return {
            "exercise": "Dumbbell Overhead Press",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "elbow_angle": round(elbow, 1),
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

        vis_all = (l_sh.visibility, r_sh.visibility, l_el.visibility, r_el.visibility, l_wr.visibility, r_wr.visibility, l_hip.visibility, r_hip.visibility)
        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping frame_buffer
        if min(vis_all) < MIN_KEYPOINT_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_min_elbow = self.prev_max_elbow = None
            self.prev_setup_l_wr = self.prev_setup_r_wr = None
            self.cnt["press_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_front_view or self.lockout_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    self.current_feedback = "Bad rep: Finish lowering dumbbells to shoulders inside frame!"
                    print(f"[OVERHEAD PRESS REP #{self.good_reps + self.bad_reps} -> BAD REP] Reason: {self.current_feedback} | {ml_str}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.racked_frames = self.unlock_frames = self.rest_exit_frames = 0
                self._clear_baselines()
                self._reset_rep_tracking(is_proper_racked_stance=False)
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Face camera directly: show full torso and arms")

        self.out_of_view_frames = 0

        # Bilateral elbow angles & scale-invariant front-view geometry
        l_elbow = calculate_angle(l_sh, l_el, l_wr)
        r_elbow = calculate_angle(r_sh, r_el, r_wr)
        min_elbow, max_elbow = min(l_elbow, r_elbow), max(l_elbow, r_elbow)
        confirmed_high_elbow = min(min_elbow, self.prev_min_elbow) if (self.rep_started and self.prev_min_elbow is not None) else min_elbow
        confirmed_single_elbow = min(max_elbow, self.prev_max_elbow) if (self.rep_started and self.prev_max_elbow is not None) else max_elbow

        raw_sh_span = abs(l_sh.x - r_sh.x)
        shoulder_width = max(raw_sh_span, 0.12)
        current_hip_y = (l_hip.y + r_hip.y) * 0.5
        avg_shoulder_y = (l_sh.y + r_sh.y) * 0.5
        torso_h = max(abs(avg_shoulder_y - current_hip_y), 0.20)
        mid_sh_x = (l_sh.x + r_sh.x) * 0.5
        mid_hip_x = (l_hip.x + r_hip.x) * 0.5

        span_ratio = raw_sh_span / torso_h
        is_front_setup = span_ratio >= SETUP_MIN_FRONT_SPAN_RATIO
        is_front_active = span_ratio >= ACTIVE_MIN_FRONT_SPAN_RATIO

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Front View + Racked at Shoulder Level + Settled)
        # ---------------------------------------------------------
        if self.prev_setup_l_wr is not None and self.prev_setup_r_wr is not None:
            l_vel = math.hypot(l_wr.x - self.prev_setup_l_wr[0], l_wr.y - self.prev_setup_l_wr[1]) / torso_h
            r_vel = math.hypot(r_wr.x - self.prev_setup_r_wr[0], r_wr.y - self.prev_setup_r_wr[1]) / torso_h
            settled = l_vel <= SETUP_MAX_SETTLE_VELOCITY and r_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_l_wr, self.prev_setup_r_wr = (l_wr.x, l_wr.y), (r_wr.x, r_wr.y)

        elbows_bent = max_elbow <= SETUP_RACKED_MAX_ELBOW_ANGLE
        wrists_above_waist = (l_wr.y < (current_hip_y - SETUP_WRIST_HIP_MARGIN_RATIO * torso_h)) and (r_wr.y < (current_hip_y - SETUP_WRIST_HIP_MARGIN_RATIO * torso_h))
        is_proper_racked = is_front_setup and elbows_bent and wrists_above_waist

        if is_proper_racked:
            self.racked_frames = (self.racked_frames + 1) if (self.is_ready or settled) else max(0, self.racked_frames - 1)
            if not self.rep_started and (settled or self.base_racked_elbow is None):
                self.base_racked_elbow = _ema(self.base_racked_elbow, max_elbow, 0.12)
            if self.racked_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.racked_frames = max(0, self.racked_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            fb = "Face the camera directly (front view required)" if not is_front_setup else "Bring dumbbells to shoulder level to begin"
            return self._result("WAITING", 0, fb, min_elbow)

        # Dynamic racked/press hysteresis (preserves 122°/118° on wide racks while capturing full press on 50°-85° tight racks)
        base_el = self.base_racked_elbow if self.base_racked_elbow is not None else 90.0
        press_trigger = min(PRESS_START_ELBOW_ANGLE, max(PRESS_START_MIN_FLOOR, base_el + PRESS_START_GAIN_OFFSET))
        complete_thresh = min(REP_COMPLETE_ELBOW_ANGLE, max(REP_COMPLETE_MIN_FLOOR, base_el + REP_COMPLETE_GAIN_OFFSET))

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        both_hands_low = (l_wr.y > (avg_shoulder_y + SWING_WRIST_SHOULDER_MARGIN_RATIO * torso_h)) and (r_wr.y > (avg_shoulder_y + SWING_WRIST_SHOULDER_MARGIN_RATIO * torso_h))
        any_hand_low = (l_wr.y > (avg_shoulder_y + SWING_WRIST_SHOULDER_MARGIN_RATIO * torso_h)) or (r_wr.y > (avg_shoulder_y + SWING_WRIST_SHOULDER_MARGIN_RATIO * torso_h))
        hands_overhead = (l_wr.y < avg_shoulder_y) and (r_wr.y < avg_shoulder_y)

        if self.rep_started and self.state in ("PRESSING", "TOP", "LOWERING"):
            self.max_reach_angle = max(self.max_reach_angle, confirmed_high_elbow)
            self.max_single_elbow = max(self.max_single_elbow, confirmed_single_elbow)

            if self._step_debounce("view", not is_front_active, DEBOUNCE_VIEW):
                if self.is_front_view:
                    print(f"[OVERHEAD PRESS FAULT] Turned sideways: span_ratio={span_ratio:.2f}", flush=True)
                self.is_front_view = False

            # Bilateral press identity guard (catches single-arm / severely uneven press)
            single_or_uneven = (max_elbow >= SINGLE_ARM_TRIGGER_ANGLE and min_elbow < SINGLE_ARM_OTHER_MAX_ANGLE) or abs(l_elbow - r_elbow) > MAX_ELBOW_ASYMMETRY_DEG
            if self._step_debounce("both_arms", single_or_uneven, DEBOUNCE_BOTH_ARMS):
                if self.both_arms_pressed:
                    print(f"[OVERHEAD PRESS FAULT] Single-arm or uneven press! L={l_elbow:.1f}°, R={r_elbow:.1f}°", flush=True)
                self.both_arms_pressed = False

            # Straight-arm swing cheat (hands swinging straight from below shoulders mid-rep)
            if self._step_debounce("swing", any_hand_low and min_elbow > STRAIGHT_ARM_SWING_ANGLE, 3):
                if not self.straight_arm_swing:
                    print(f"[OVERHEAD PRESS FAULT] Straight-arm swing from low hands: elbow={min_elbow:.1f}°", flush=True)
                self.straight_arm_swing = True

            # Elbow winging/flare: elbows wide outside shoulders AND outside wrists (doesn't false-flag vertical-forearm goalpost racks!)
            l_flare = abs(l_el.x - l_sh.x) / shoulder_width
            r_flare = abs(r_el.x - r_sh.x) / shoulder_width
            l_out_wr = max(0.0, abs(l_el.x - mid_sh_x) - abs(l_wr.x - mid_sh_x)) / shoulder_width
            r_out_wr = max(0.0, abs(r_el.x - mid_sh_x) - abs(r_wr.x - mid_sh_x)) / shoulder_width
            max_flare = max(l_flare, r_flare)
            max_out_wr = max(l_out_wr, r_out_wr)
            self.max_flare_seen = max(self.max_flare_seen, max_flare)

            mild_flare = (max_flare > ADVISORY_ELBOW_FLARE_RATIO and max_out_wr > ADVISORY_ELBOW_OUTSIDE_WRIST_RATIO) or max_flare > EXTREME_ELBOW_FLARE_RATIO
            ext_flare = max_flare > EXTREME_ELBOW_FLARE_RATIO and max_out_wr > EXTREME_ELBOW_OUTSIDE_WRIST_RATIO
            if self._step_debounce("m_flare", mild_flare, DEBOUNCE_DIAG):
                self.mild_flags.add("flare")
            if self._step_debounce("x_flare", ext_flare, DEBOUNCE_EXTREME):
                self.extreme_flags.add("flare")

            lat_ratio = abs(mid_sh_x - mid_hip_x) / torso_h
            self.max_lat_seen = max(self.max_lat_seen, lat_ratio)
            if self._step_debounce("m_torso", lat_ratio > ADVISORY_TORSO_LATERAL_RATIO, DEBOUNCE_DIAG):
                self.mild_flags.add("torso_sway")
            if self._step_debounce("x_torso", lat_ratio > EXTREME_TORSO_LATERAL_RATIO, DEBOUNCE_EXTREME):
                self.extreme_flags.add("torso_sway")

            asym_ratio = abs(l_wr.y - r_wr.y) / torso_h
            self.max_asym_seen = max(self.max_asym_seen, asym_ratio)
            if self._step_debounce("m_even", asym_ratio > ADVISORY_WRIST_ASYMMETRY_RATIO, DEBOUNCE_DIAG):
                self.mild_flags.add("uneven")
            if self._step_debounce("x_even", asym_ratio > EXTREME_WRIST_ASYMMETRY_RATIO, DEBOUNCE_EXTREME):
                self.extreme_flags.add("uneven")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (RACKED -> PRESSING -> TOP -> LOWERING)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_proper_racked:
                self.unlock_frames += 1
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames = "RACKED", 0
                    self._reset_rep_tracking(is_proper_racked_stance=True)
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Press dumbbells overhead."
            else:
                self.unlock_frames = 0
            return self._result(self.state, 0, self.current_feedback, min_elbow)

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "RACKED", 0
            self.started_from_racked = True
            if self.post_rep_timer == 0:
                self.current_feedback = "Press dumbbells overhead!"

        elif self.state == "RACKED":
            # Graceful rest exit if user lowers dumbbells to waist or turns away (never fires fake swing rep on drop!)
            if (not wrists_above_waist) or (not is_front_active) or (both_hands_low and min_elbow > STRAIGHT_ARM_SWING_ANGLE):
                self.cnt["press_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.racked_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking(is_proper_racked_stance=False)
                    self.current_feedback = "Resting. Bring dumbbells back to shoulder level to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                if is_proper_racked:
                    self.started_from_racked = True
                # Require at least one wrist at/above shoulder zone so dropping arms to rest never triggers PRESSING
                press_cond = (max_elbow > press_trigger) and (not both_hands_low)
                if self._step_debounce("press_start", press_cond, DEBOUNCE_PRESS_START):
                    self._start_new_press(min_elbow, max_elbow, self.started_from_racked, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Drive weights straight up..."

        elif self.state == "PRESSING" and not started_this_frame:
            if confirmed_high_elbow >= FULL_LOCKOUT_MIN_ANGLE and hands_overhead and self.both_arms_pressed:
                self.state, self.lockout_reached, self.cnt["rev"] = "TOP", True, 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full lockout! Lower under control."
            elif self._step_debounce(
                "rev",
                self.max_reach_angle < HALF_PRESS_THRESHOLD_ANGLE and (self.max_single_elbow - max_elbow) > EARLY_REVERSAL_DELTA,
                DEBOUNCE_HALF_PRESS,
            ):
                self.half_press_reached = True
                self.state, self.min_return_elbow, self.cnt["turn"] = "LOWERING", max_elbow, 0
                self.current_feedback = "Press BOTH arms together!" if not self.both_arms_pressed else "Incomplete rep: Lowering arms early..."
                print(f"[OVERHEAD PRESS FAULT] Early reversal before lockout: min_peak={self.max_reach_angle:.1f}°, max_peak={self.max_single_elbow:.1f}°", flush=True)

        elif self.state == "TOP" and max_elbow < LOWERING_START_ELBOW_ANGLE and (self.max_single_elbow - max_elbow) >= LOWERING_MIN_DROP_DELTA:
            self.state, self.min_return_elbow, self.cnt["turn"] = "LOWERING", max_elbow, 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower weights under control to shoulders..."

        elif self.state == "LOWERING":
            self.min_return_elbow = min(self.min_return_elbow, max_elbow)
            if not self.lockout_reached and confirmed_high_elbow >= FULL_LOCKOUT_MIN_ANGLE and hands_overhead and self.both_arms_pressed:
                self.lockout_reached, self.half_press_reached, self.state = True, False, "TOP"
                self.cnt["rev"] = self.cnt["turn"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full lockout! Lower under control."
            else:
                clean_turn = self.min_return_elbow <= complete_thresh and (max_elbow - self.min_return_elbow) >= TURNAROUND_RISE_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

        if self.rep_started and not started_this_frame and self.state in ("PRESSING", "TOP", "LOWERING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("RACKED", "PRESSING", "TOP", "LOWERING"):
            self.prev_min_elbow, self.prev_max_elbow = min_elbow, max_elbow
        else:
            self.prev_min_elbow = self.prev_max_elbow = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_racked = self._step_debounce("complete", self.rep_started and not started_this_frame and max_elbow <= complete_thresh, DEBOUNCE_COMPLETE)
        turned_bottom = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        dropped_to_rest = self._step_debounce("drop_rest", self.rep_started and not started_this_frame and not wrists_above_waist, 6)

        if self.rep_started and not started_this_frame and self.state in ("LOWERING", "TOP", "PRESSING") and (returned_racked or turned_bottom or dropped_to_rest):
            if not self._is_real_attempt():
                self._reset_rep_tracking(is_proper_racked_stance=is_proper_racked)
                if dropped_to_rest or not is_front_active:
                    self.state, self.is_ready, self.racked_frames = "WAITING", False, 0
                    self._clear_baselines()
                    return self._result("WAITING", 0, "Resting. Bring dumbbells back to shoulder level to resume.", min_elbow)
                self.state = "RACKED"
                return self._result("RACKED", 100, self.current_feedback, min_elbow)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            elbow_gain = self.max_single_elbow - self.rep_start_elbow
            reason = None

            if not self.is_front_view:
                reason = "Bad rep: Face the camera! Do not turn sideways."
            elif self.straight_arm_swing or not self.started_from_racked:
                reason = "Bad rep: Do not swing arms from waist! Press from shoulder level."
            elif not self.both_arms_pressed:
                reason = "Bad rep: Press BOTH arms together! Do not leave one arm down."
            elif not self.lockout_reached:
                reason = (
                    "Bad rep: Half rep! Press all the way to full overhead lockout."
                    if self.half_press_reached
                    else "Bad rep: Incomplete range! Press all the way to full overhead lockout."
                )
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI detected overhead press posture breakdown.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + 1
            lost_profile = not self.is_front_view
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[OVERHEAD PRESS REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_peak={self.max_reach_angle:.1f}°, max_peak={self.max_single_elbow:.1f}° (gain={elbow_gain:.1f}°), "
                    f"flare={self.max_flare_seen:.2f}, lat={self.max_lat_seen:.2f}, asym={self.max_asym_seen:.2f}",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Clean overhead press! Full lockout and control.")
                print(
                    f"[OVERHEAD PRESS REP #{rep_num} -> GOOD REP] {ml_str} | "
                    f"min_peak={self.max_reach_angle:.1f}°, flare={self.max_flare_seen:.2f}, "
                    f"lat={self.max_lat_seen:.2f}, asym={self.max_asym_seen:.2f}",
                    flush=True,
                )

            if dropped_to_rest:
                self.state, self.is_ready, self.racked_frames = "WAITING", False, 0
                self._clear_baselines()
                self._reset_rep_tracking(is_proper_racked_stance=False)
            elif lost_profile:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self._reset_rep_tracking(is_proper_racked_stance=is_proper_racked)
            elif turned_bottom and is_front_active and wrists_above_waist:
                self._start_new_press(min_elbow, max_elbow, True, landmarks, seed_pre_rep=False)
                self.prev_min_elbow, self.prev_max_elbow = min_elbow, max_elbow
            else:
                self.state = "RACKED"
                self._reset_rep_tracking(is_proper_racked_stance=True)

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "RACKED" else int(max(0.0, min(1.0, min_elbow / 160.0)) * 100)
        if not self.is_front_view: score -= 35
        if self.straight_arm_swing: score -= 35
        if not self.both_arms_pressed: score -= 40
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.lockout_reached and self.state in ("PRESSING", "LOWERING", "TOP"): score -= 30

        return self._result(self.state, max(0, score), self.current_feedback, min_elbow, self.lockout_reached)
