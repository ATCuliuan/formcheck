import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Side View via Shoulders Only — Immune to Lower-Body / Hip Waggle!)
SETUP_MAX_RAISE_ANGLE = 95.0
SETUP_MIN_ELBOW_ANGLE = 125.0
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.32
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.48
SETUP_MAX_SETTLE_VELOCITY = 0.045
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 6
MIN_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 14
PRE_REP_FRAMES = 5
HIP_SMOOTH_ALPHA = 0.25

# 2. Form Diagnostics & Extreme Safety Nets
ADVISORY_MIN_ARM_STRAIGHT_ANGLE = 122.0
EXTREME_MIN_ARM_STRAIGHT_ANGLE = 115.0
ADVISORY_TORSO_LEAN_DELTA = 8.0
EXTREME_TORSO_LEAN_DELTA = 18.0
ADVISORY_DROP_SPEED_MAX = 28.0

# 3. Overhead Arc Progression, Dynamic Start & Seamless Turnaround
ASCENDING_START_MIN_FLOOR = 58.0
ASCENDING_START_MAX_CEIL = 105.0
ASCENDING_START_GAIN_OFFSET = 14.0
REP_COMPLETE_MIN_FLOOR = 55.0
REP_COMPLETE_MAX_CEIL = 98.0
REP_COMPLETE_GAIN_OFFSET = 10.0
DEBOUNCE_RAISE_START = 2
MIN_VALID_REP_GAIN = 20.0
MIN_ATTEMPT_FRAMES = 6
HALF_RAISE_MIN_ANGLE = 95.0
FULL_OVERHEAD_MIN_ANGLE = 145.0
DESCENDING_TRIGGER_DELTA = 12.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_MAX_BOTTOM_ANGLE = 95.0
TURNAROUND_MIN_DROP_SPAN = 42.0
TURNAROUND_RISE_DELTA = 12.0
DEBOUNCE_TURNAROUND = 2

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 3
DEBOUNCE_CURL = 4
DEBOUNCE_TORSO = 3
DEBOUNCE_EXTREME = 3
DEBOUNCE_DROP = 2
DEBOUNCE_HALF_REP = 3

ML_FAULT_CONFIDENCE_THRESHOLD = 0.65
MIN_STGCN_REP_FRAMES = 4
SEQUENCE_LENGTH = 30
TRAP_RAISE_MASKED_JOINTS = (0, 12, 13, 14, 15, 16, 17, 18, 19)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("bent_arms", "Bad rep: AI flagged bent elbows! Keep arms extended with only a soft bend."),
    ("torso_lean", "Bad rep: AI flagged torso leaning back! Keep core braced and spine tall."),
)
EXTREME_SAFETY = (
    ("bent_arms", "Bad rep: Severe arm curling! Keep elbows extended through the overhead arc."),
    ("torso_lean", "Bad rep: Severe backward heave! Brace core and keep spine vertical."),
)
GOOD_REMINDERS = (
    ("bent_arms", "Good rep! Reminder: Keep elbows slightly straighter through the arc."),
    ("torso_lean", "Good rep! Reminder: Brace your core tightly to avoid slight torso sway."),
    ("fast_drop", "Good rep! Reminder: Lower your arms slower with eccentric control."),
)


class _Pt:
    __slots__ = ("x", "y")

    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)


def _ema(prev, val, alpha=0.10):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class OverheadTrapRaiseTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = None
        self.ready_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Turn sideways to camera: hold hands together in front with straight arms"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        resolved = os.path.join("models", "tflite", "st_gcn_overhead_trap_raises.tflite")
        if os.path.exists(resolved):
            try:
                self.interpreter = Interpreter(model_path=resolved)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[TRAP RAISE ST-GCN] Loaded {resolved} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[TRAP RAISE ERROR] Failed to load {resolved}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[TRAP RAISE ST-GCN] Model not found at {resolved}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.baseline_torso_angle = None
        self.base_start_raise = None
        self.smooth_hip = None
        self.smooth_torso_len = 0.28
        self.prev_setup_wr = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.overhead_reached = self.half_raise_reached = False
        self.is_side_view = self.ml_ok = True
        self.rep_start_raise = 45.0
        self.max_raise_angle = self.max_spine_delta = 0.0
        self.min_return_raise = self.min_elbow_seen = 180.0
        self.prev_raise_angle = None
        self.mild_flags = set()
        self.extreme_flags = set()
        self.cnt = {}
        self.frame_buffer = []

    def _step_debounce(self, key, cond, limit):
        val = (self.cnt.get(key, 0) + 1) if cond else max(0, self.cnt.get(key, 0) - 1)
        self.cnt[key] = val
        return val >= limit

    def _is_real_attempt(self):
        if self.overhead_reached:
            return True
        if len(self.frame_buffer) < MIN_ATTEMPT_FRAMES:
            return False
        return (self.max_raise_angle - self.rep_start_raise) >= MIN_VALID_REP_GAIN

    def _get_stable_hip(self, sh, l_hip, r_hip):
        """Returns a waggle-damped mid-hip anchor (falls back gracefully if lower body clips or flickers)."""
        lv, rv = l_hip.visibility, r_hip.visibility
        if lv >= MIN_VISIBILITY and rv >= MIN_VISIBILITY:
            hx, hy = 0.5 * (l_hip.x + r_hip.x), 0.5 * (l_hip.y + r_hip.y)
        elif rv >= MIN_VISIBILITY:
            hx, hy = r_hip.x, r_hip.y
        elif lv >= MIN_VISIBILITY:
            hx, hy = l_hip.x, l_hip.y
        elif self.smooth_hip is not None:
            hx, hy = self.smooth_hip
        else:
            hx, hy = sh.x, sh.y + self.smooth_torso_len

        if self.smooth_hip is None:
            self.smooth_hip = (hx, hy)
        else:
            a = HIP_SMOOTH_ALPHA
            self.smooth_hip = ((1.0 - a) * self.smooth_hip[0] + a * hx, (1.0 - a) * self.smooth_hip[1] + a * hy)
        return _Pt(self.smooth_hip[0], self.smooth_hip[1])

    def _mediapipe_to_ntu25(self, landmarks, hip_anchor=None):
        ntu = np.zeros((25, 3), dtype=np.float32)
        mapping = (
            (3, 0), (4, 11), (5, 13), (6, 15), (7, 19), (8, 12), (9, 14), (10, 16), (11, 20),
            (12, 23), (13, 25), (14, 27), (15, 31), (16, 24), (17, 26), (18, 28), (19, 32),
            (21, 17), (22, 21), (23, 18), (24, 22),
        )
        for ntu_i, mp_i in mapping:
            lm = landmarks[mp_i]
            ntu[ntu_i] = (lm.x, lm.y, lm.z)

        # Side-view far-arm occlusion guard: mirror near elbow/wrist/hands when far side is occluded behind torso/near arm
        for l_ntu, r_ntu, l_mp, r_mp in ((5, 9, 13, 14), (6, 10, 15, 16)):
            lv, rv = landmarks[l_mp].visibility, landmarks[r_mp].visibility
            if lv < 0.40 and rv >= 0.45:
                ntu[l_ntu, :2] = ntu[r_ntu, :2]
                if l_ntu == 6:
                    for lj, rj in ((7, 11), (21, 23), (22, 24)):
                        ntu[lj, :2] = ntu[rj, :2]
            elif rv < 0.40 and lv >= 0.45:
                ntu[r_ntu, :2] = ntu[l_ntu, :2]
                if r_ntu == 10:
                    for lj, rj in ((7, 11), (21, 23), (22, 24)):
                        ntu[rj, :2] = ntu[lj, :2]

        # Use waggle-damped mid-hip so ST-GCN torso scale & joint-1 spine stay rock-solid even if lower body jitters
        if hip_anchor is not None:
            ntu[0] = (hip_anchor.x, hip_anchor.y, 0.0)
        else:
            ntu[0] = (ntu[12] + ntu[16]) * 0.5
        ntu[2] = (ntu[4] + ntu[8]) * 0.5
        ntu[1] = (ntu[0] + ntu[2]) * 0.5
        ntu[20] = ntu[2]
        return ntu

    def _prepare_stgcn_sequence(self, rep_frames):
        """Canonical 2D sagittal upper-body normalization (pre-mask 90th-pct torso scale, Z=0, mirror-invariant, clipped ±5.0)."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)

        wr_y = 0.5 * (seq[:, 6, 1] + seq[:, 10, 1])
        low_mask = wr_y >= np.median(wr_y)
        wr_dx = float(np.mean(0.5 * (seq[low_mask, 6, 0] + seq[low_mask, 10, 0]) - seq[low_mask, 2, 0])) if np.any(low_mask) else float(np.mean(0.5 * (seq[:, 6, 0] + seq[:, 10, 0]) - seq[:, 2, 0]))
        head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
        cue = wr_dx if abs(wr_dx) >= 0.02 else head_dx
        facing_sign = 1.0 if cue >= 0.0 else -1.0
        if facing_sign < 0.0:
            for l_i, r_i in LR_SWAP_PAIRS:
                tmp = seq[:, l_i, :].copy()
                seq[:, l_i, :] = seq[:, r_i, :]
                seq[:, r_i, :] = tmp

        # Compute torso scale BEFORE masking hips/legs!
        torso_lens = np.linalg.norm(seq[:, 0, :2] - seq[:, 2, :2], axis=1)
        scale = max(float(np.percentile(torso_lens, 90)), 0.05)

        seq[:, TRAP_RAISE_MASKED_JOINTS, :] = 0.0
        norm_seq = np.zeros_like(seq, dtype=np.float32)
        for i in range(SEQUENCE_LENGTH):
            frame = seq[i]
            center_xy = frame[2, :2].copy()
            for j in range(25):
                if np.any(frame[j] != 0.0):
                    norm_seq[i, j, 0] = np.clip(facing_sign * (frame[j, 0] - center_xy[0]) / scale, -5.0, 5.0)
                    norm_seq[i, j, 1] = np.clip((frame[j, 1] - center_xy[1]) / scale, -5.0, 5.0)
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
            print(f"[TRAP RAISE ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[TRAP RAISE ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_raise(self, raise_angle, landmarks, hip_anchor, seed_pre_rep=True):
        prior_raise = self.prev_raise_angle
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_raise_angle = prior_raise
        self.state, self.rep_started = "ASCENDING", True
        base = self.base_start_raise if self.base_start_raise is not None else raise_angle
        self.rep_start_raise = min(base, raise_angle, prior_raise if prior_raise is not None else raise_angle)
        self.max_raise_angle = raise_angle
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks, hip_anchor))

    def _result(self, state, form_score, feedback, elbow=0.0, raise_ang=0.0, depth=False):
        return {
            "exercise": "Overhead Trap Raise",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "elbow_angle": round(elbow, 1),
            "raise_angle": round(raise_ang, 1),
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

        # Upper-body-only visibility gate (never drops reps when lower body / hips flicker near bottom of webcam!)
        l_arm, r_arm = (l_sh, l_el, l_wr), (r_sh, r_el, r_wr)
        l_vis_min = min(p.visibility for p in l_arm)
        r_vis_min = min(p.visibility for p in r_arm)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping frame_buffer
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_raise_angle = self.prev_setup_wr = None
            self.cnt["raise_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.overhead_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    self.current_feedback = "Bad rep: Finish lowering your arms down inside frame!"
                    print(f"[TRAP RAISE REP #{self.good_reps + self.bad_reps} -> BAD REP] Reason: {self.current_feedback} | {ml_str}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.ready_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Show full side profile of upper body and arms")

        self.out_of_view_frames = 0

        # Active-side lock (prevents mid-raise L/R flicker)
        if not self.rep_started or self.active_side is None:
            self.active_side = "RIGHT" if sum(p.visibility for p in r_arm) >= sum(p.visibility for p in l_arm) else "LEFT"
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_raise_angle = "LEFT", None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_raise_angle = "RIGHT", None

        sh, el, wr = r_arm if self.active_side == "RIGHT" else l_arm
        hip = self._get_stable_hip(sh, l_hip, r_hip)

        # Core sagittal joint angles & shoulder-only side-profile check (100% immune to hip waggle!)
        raise_angle = calculate_angle(hip, sh, el)
        elbow_angle = calculate_angle(sh, el, wr)
        confirmed_high_raise = min(raise_angle, self.prev_raise_angle) if (self.rep_started and self.prev_raise_angle is not None) else raise_angle

        raw_torso = math.hypot(sh.x - hip.x, sh.y - hip.y)
        if raw_torso >= 0.15:
            self.smooth_torso_len = _ema(self.smooth_torso_len, raw_torso, 0.15)
        torso_len = max(self.smooth_torso_len, 0.18)

        shoulder_aspect = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = shoulder_aspect < SETUP_MAX_SHOULDER_SPAN_RATIO
        is_side_active = shoulder_aspect < ACTIVE_MAX_SHOULDER_SPAN_RATIO

        # Sagittal spine tilt (reset baseline cleanly if user turns to face the opposite side!)
        spine_tilt_deg = math.degrees(math.atan2(sh.x - hip.x, max(abs(sh.y - hip.y), 0.10)))
        if self.prev_setup_side != self.active_side:
            self.prev_setup_wr = None
            if not self.rep_started:
                self.baseline_torso_angle = None
                self.base_start_raise = None
            self.prev_setup_side = self.active_side

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Side View + Extended Arms in Front + Settled)
        # ---------------------------------------------------------
        if self.prev_setup_wr is not None:
            wr_vel = math.hypot(wr.x - self.prev_setup_wr[0], wr.y - self.prev_setup_wr[1]) / torso_len
            settled = wr_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_wr = (wr.x, wr.y)

        is_resting_arms = is_side_setup and (raise_angle <= SETUP_MAX_RAISE_ANGLE) and (elbow_angle > SETUP_MIN_ELBOW_ANGLE)

        if is_resting_arms:
            self.ready_frames = (self.ready_frames + 1) if (self.is_ready or settled) else max(0, self.ready_frames - 1)
            if not self.rep_started and (settled or self.baseline_torso_angle is None):
                self.baseline_torso_angle = _ema(self.baseline_torso_angle, spine_tilt_deg, 0.10)
                self.base_start_raise = _ema(self.base_start_raise, raise_angle, 0.15)
            if self.ready_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.ready_frames = max(0, self.ready_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Turn sideways to camera (side view required)"
            elif elbow_angle <= SETUP_MIN_ELBOW_ANGLE:
                fb = "Extend your arms straight in front (soft elbow bend)"
            else:
                fb = "Hold extended hands in front of hips/chest to start"
            return self._result("WAITING", 0, fb, elbow_angle, raise_angle)

        # Dynamic start & return hysteresis (supports both low hip start ~35° AND horizontal front-extended start ~85°!)
        base_r = self.base_start_raise if self.base_start_raise is not None else 45.0
        start_trigger = min(ASCENDING_START_MAX_CEIL, max(ASCENDING_START_MIN_FLOOR, base_r + ASCENDING_START_GAIN_OFFSET))
        complete_thresh = min(REP_COMPLETE_MAX_CEIL, max(REP_COMPLETE_MIN_FLOOR, base_r + REP_COMPLETE_GAIN_OFFSET))

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("ASCENDING", "TOP", "DESCENDING"):
            self.max_raise_angle = max(self.max_raise_angle, confirmed_high_raise)
            self.min_elbow_seen = min(self.min_elbow_seen, elbow_angle)

            if self._step_debounce("profile", not is_side_active, DEBOUNCE_PROFILE):
                if self.is_side_view:
                    print(f"[TRAP RAISE FAULT] Lost side profile: sh_aspect={shoulder_aspect:.2f}", flush=True)
                self.is_side_view = False

            if self._step_debounce("m_curl", elbow_angle < ADVISORY_MIN_ARM_STRAIGHT_ANGLE, DEBOUNCE_CURL):
                self.mild_flags.add("bent_arms")
            if self._step_debounce("x_curl", elbow_angle < EXTREME_MIN_ARM_STRAIGHT_ANGLE, DEBOUNCE_EXTREME):
                self.extreme_flags.add("bent_arms")

            if self.baseline_torso_angle is not None:
                spine_delta = abs(spine_tilt_deg - self.baseline_torso_angle)
                self.max_spine_delta = max(self.max_spine_delta, spine_delta)
                if self._step_debounce("m_torso", spine_delta > ADVISORY_TORSO_LEAN_DELTA, DEBOUNCE_TORSO):
                    self.mild_flags.add("torso_lean")
                if self._step_debounce("x_torso", spine_delta > EXTREME_TORSO_LEAN_DELTA, DEBOUNCE_EXTREME):
                    self.extreme_flags.add("torso_lean")

            if self.state == "DESCENDING" and self.prev_raise_angle is not None:
                if self._step_debounce("m_drop", (self.prev_raise_angle - raise_angle) > ADVISORY_DROP_SPEED_MAX, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (RESTING -> ASCENDING -> TOP -> DESCENDING)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_resting_arms:
                self.unlock_frames += 1
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames = "RESTING", 0
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Raise straight arms smoothly overhead."
            else:
                self.unlock_frames = 0
            return self._result(self.state, 0, self.current_feedback, elbow_angle, raise_angle)

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "RESTING", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Keep arms extended and raise smoothly overhead!"

        elif self.state == "RESTING":
            if not is_side_active:
                self.cnt["raise_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.ready_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Turn sideways to camera with extended arms in front to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks, hip))
                if self._step_debounce("raise_start", raise_angle > start_trigger, DEBOUNCE_RAISE_START):
                    self._start_new_raise(raise_angle, landmarks, hip, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Lift extended arms in a smooth arc all the way overhead..."

        elif self.state == "ASCENDING" and not started_this_frame:
            if confirmed_high_raise >= FULL_OVERHEAD_MIN_ANGLE:
                self.overhead_reached, self.state, self.cnt["rev"] = True, "TOP", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full overhead trap raise! Lower slowly under control."
            elif self._step_debounce("rev", (self.max_raise_angle - raise_angle) > DESCENDING_TRIGGER_DELTA, DEBOUNCE_HALF_REP):
                if self.max_raise_angle >= HALF_RAISE_MIN_ANGLE:
                    self.half_raise_reached = True
                self.state, self.min_return_raise, self.cnt["turn"] = "DESCENDING", raise_angle, 0
                self.current_feedback = "Incomplete overhead height! Lowering early..."
                print(f"[TRAP RAISE FAULT] Early reversal before overhead lockout: max_raise={self.max_raise_angle:.1f}° (required={FULL_OVERHEAD_MIN_ANGLE}°)", flush=True)

        elif self.state == "TOP" and (self.max_raise_angle - raise_angle) > DESCENDING_TRIGGER_DELTA:
            self.state, self.min_return_raise, self.cnt["turn"] = "DESCENDING", raise_angle, 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower slowly with straight arms back to the front..."

        elif self.state == "DESCENDING":
            self.min_return_raise = min(self.min_return_raise, raise_angle)
            if not self.overhead_reached and confirmed_high_raise >= FULL_OVERHEAD_MIN_ANGLE:
                self.overhead_reached, self.half_raise_reached, self.state = True, False, "TOP"
                self.cnt["rev"] = self.cnt["turn"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full overhead trap raise! Lower slowly under control."
            else:
                # Continuous turnaround: catches reversing back up from either hip level OR extended straight in front (<= 95°)
                turn_ceiling = max(complete_thresh, TURNAROUND_MAX_BOTTOM_ANGLE)
                dropped_enough = (self.max_raise_angle - self.min_return_raise) >= TURNAROUND_MIN_DROP_SPAN
                clean_turn = (
                    self.min_return_raise <= turn_ceiling
                    and (dropped_enough or self.min_return_raise <= complete_thresh)
                    and (raise_angle - self.min_return_raise) >= TURNAROUND_RISE_DELTA
                )
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

        if self.rep_started and not started_this_frame and self.state in ("ASCENDING", "TOP", "DESCENDING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks, hip))

        self.prev_raise_angle = raise_angle if self.state in ("RESTING", "ASCENDING", "TOP", "DESCENDING") else None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_hips = self._step_debounce("complete", self.rep_started and not started_this_frame and raise_angle <= complete_thresh, DEBOUNCE_COMPLETE)
        turned_bottom = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND

        if self.rep_started and not started_this_frame and self.state in ("DESCENDING", "TOP", "ASCENDING") and (returned_hips or turned_bottom):
            if not self._is_real_attempt() and self.is_side_view and "bent_arms" not in self.extreme_flags:
                self._reset_rep_tracking()
                self.state = "RESTING"
                return self._result("RESTING", 100, self.current_feedback, elbow_angle, raise_angle)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Stand sideways to camera! Do not face front."
            elif not self.overhead_reached:
                reason = (
                    "Bad rep: Half rep! Lift your extended arms all the way overhead."
                    if (self.max_raise_angle >= HALF_RAISE_MIN_ANGLE or self.half_raise_reached)
                    else "Bad rep: Raise was too shallow! Lift extended arms all the way overhead."
                )
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged shoulder shrugging or overhead trap raise posture breakdown.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + 1
            lost_profile = not self.is_side_view
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[TRAP RAISE REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"max_raise={self.max_raise_angle:.1f}°, min_elbow={self.min_elbow_seen:.1f}°, spine_delta={self.max_spine_delta:.1f}°",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Excellent Overhead Trap Raise! Great overhead arc and trap control.")
                print(
                    f"[TRAP RAISE REP #{rep_num} -> GOOD REP] {ml_str} | "
                    f"max_raise={self.max_raise_angle:.1f}°, min_elbow={self.min_elbow_seen:.1f}°, spine_delta={self.max_spine_delta:.1f}°",
                    flush=True,
                )

            if lost_profile:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self._reset_rep_tracking()
            elif turned_bottom and is_side_active:
                self._start_new_raise(raise_angle, landmarks, hip, seed_pre_rep=False)
                self.prev_raise_angle = raise_angle
            else:
                self.state = "RESTING"
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "RESTING" else int(max(0.0, min(1.0, raise_angle / 140.0)) * 100)
        if not self.is_side_view: score -= 35
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.overhead_reached and self.state == "DESCENDING": score -= 30

        return self._result(self.state, max(0, score), self.current_feedback, elbow_angle, raise_angle, self.overhead_reached)
