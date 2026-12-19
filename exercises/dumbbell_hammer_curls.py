import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Side Profile, Upright Stance, Extended Arm Hang + Settled)
SETUP_ELBOW_MIN_ANGLE = 145.0
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.28
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.42
SETUP_MAX_TORSO_TILT_DEG = 30.0          # Blocks bent-over rows & floor planks
SETUP_MAX_SETTLE_VELOCITY = 0.045        # Prevents walk-in / dumbbell-pickup triggers
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 4
BASELINE_ALPHA = 0.15
MIN_VISIBILITY = 0.35
EAR_VISIBILITY = 0.35
LEG_VISIBILITY = 0.45
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 14
PRE_REP_FRAMES = 5

# 2. Form Diagnostics & Hard-Cheat Safety Nets
ADVISORY_UPPER_ARM_ANGLE = 16.0
EXTREME_UPPER_ARM_ANGLE = 24.0           # Catches obvious forward/backward elbow swing
ADVISORY_MIN_VERTICAL_DROP = 0.30
EXTREME_MIN_VERTICAL_DROP = 0.20
MAX_TORSO_LEAN_BACK_DEG = 10.0           # > 10° backward lean from vertical = BAD REP
MAX_TORSO_LEAN_FORWARD_DEG = 22.0
MAX_TORSO_SWING_RANGE_DEG = 10.0         # > 10° dynamic torso whip = BAD REP
ADVISORY_SHRUG_EAR_RATIO = 0.80
ADVISORY_KNEE_BOUNCE_DEG = 14.0
ADVISORY_DROP_SPEED_MAX = 30.0

# 3. Curl Depth, Attempt Gate, Half-Rep, Rebound & Turnaround Thresholds
FULL_CURL_PEAK_ANGLE = 55.0              # Neutral-grip full contraction peak (<= 55°)
HALF_CURL_THRESHOLD_ANGLE = 100.0
CURL_START_ELBOW_ANGLE = 135.0
DEBOUNCE_CURL_START = 3
MIN_ATTEMPT_ELBOW_ANGLE = 115.0
MIN_VALID_REP_ELBOW_GAIN = 20.0
MIN_ATTEMPT_FRAMES = 6
LOWERING_START_ELBOW_ANGLE = 65.0
LOWERING_MIN_RISE_DELTA = 8.0
EARLY_REVERSAL_DELTA = 10.0
DEBOUNCE_HALF_REP = 3
REP_COMPLETE_ELBOW_ANGLE = 148.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_DROP_DELTA = 10.0
DEBOUNCE_TURNAROUND = 2
MIN_DESCENT_FOR_PARTIAL_REP = 22.0
PARTIAL_BOTTOM_REBOUND_MIN_ANGLE = 88.0
PARTIAL_BOTTOM_REBOUND_DELTA = 15.0
DEBOUNCE_BOTTOM_REBOUND = 3
LOWERING_STALL_FRAMES = 26
LOWERING_STALL_PROGRESS_DEG = 4.0

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 4
DEBOUNCE_DIAG = 3
DEBOUNCE_EXTREME = 3
DEBOUNCE_TORSO = 3
DEBOUNCE_KNEE = 3
DEBOUNCE_DROP = 2

ML_FAULT_CONFIDENCE_THRESHOLD = 0.55
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
HAMMER_CURL_MASKED_JOINTS = (0, 12, 13, 14, 15, 16, 17, 18, 19)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("elbow_swing", "Bad rep: AI flagged elbow swinging forward! Keep elbows pinned at your sides."),
    ("torso_sway", "Bad rep: AI flagged torso leaning back! Brace core without heaving."),
    ("shrug", "Bad rep: AI flagged shoulder shrugging! Relax your traps."),
)
EXTREME_SAFETY = (
    ("torso_sway", "Bad rep: Body momentum detected! Keep your torso still, do not swing or lean back."),
    ("elbow_swing", "Bad rep: Elbow swung away from ribs! Keep upper arm pinned at your side."),
)
GOOD_REMINDERS = (
    ("elbow_swing", "Good rep! Reminder: Keep your elbow pinned slightly closer to your ribs."),
    ("torso_sway", "Good rep! Reminder: Brace your core to avoid slight torso sway."),
    ("shrug", "Good rep! Reminder: Keep your shoulders relaxed down away from ears."),
    ("knee_bounce", "Good rep! Reminder: Keep knees steady, avoid leg drive."),
    ("fast_drop", "Good rep! Reminder: Lower slower for better eccentric control."),
)


def _ema(prev, val, alpha=BASELINE_ALPHA):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class DumbbellHammerCurlsTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.facing_sign = 1.0
        self.active_side = None
        self.extended_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Show body sideways, let arm hang"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        resolved = os.path.join("models", "tflite", "st_gcn_dumbbell_hammer_curls.tflite")
        if os.path.exists(resolved):
            try:
                self.interpreter = Interpreter(model_path=resolved)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[HAMMER CURL ST-GCN] Loaded {resolved} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[HAMMER CURL ERROR] Failed to load {resolved}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[HAMMER CURL ST-GCN] Model not found at {resolved}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.base_ear_sh = self.base_knee = None
        self.last_extended_elbow = self.prev_setup_wr = self.prev_setup_sh = self.prev_setup_side = None
        self.pre_torso_buf = []
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.peak_reached = False
        self.full_extension_bottom = self.is_side_view = self.ml_ok = True
        self.rep_start_elbow = REP_COMPLETE_ELBOW_ANGLE
        self.min_elbow = 180.0
        self.max_upper_arm = self.max_return_elbow = self.stall_peak_elbow = 0.0
        self.min_torso = self.max_torso = 0.0
        self.stall_frames = 0
        self.prev_elbow = self.prev_torso = None
        self.mild_flags = set()
        self.extreme_flags = set()
        self.cnt = {}
        self.frame_buffer = []

    def _step_debounce(self, key, cond, limit):
        val = (self.cnt.get(key, 0) + 1) if cond else max(0, self.cnt.get(key, 0) - 1)
        self.cnt[key] = val
        return val >= limit

    def _is_real_attempt(self):
        if self.peak_reached:
            return True
        return (
            self.min_elbow <= MIN_ATTEMPT_ELBOW_ANGLE
            and (self.rep_start_elbow - self.min_elbow) >= MIN_VALID_REP_ELBOW_GAIN
            and len(self.frame_buffer) >= MIN_ATTEMPT_FRAMES
        )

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
        """Canonical 2D standing sagittal normalization (pre-mask 2D torso scale, Z=0, 100% mirror-invariant)."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)

        forearm_dx = float(np.mean(0.5 * (seq[:, 6, 0] + seq[:, 10, 0]) - 0.5 * (seq[:, 5, 0] + seq[:, 9, 0])))
        head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
        facing_sign = (1.0 if forearm_dx >= 0.0 else -1.0) if abs(forearm_dx) >= 0.015 else (1.0 if head_dx >= 0.0 else -1.0)

        if facing_sign < 0.0:
            for l_i, r_i in LR_SWAP_PAIRS:
                tmp = seq[:, l_i, :].copy()
                seq[:, l_i, :] = seq[:, r_i, :]
                seq[:, r_i, :] = tmp

        masked_set = set(HAMMER_CURL_MASKED_JOINTS)
        norm_seq = np.zeros_like(seq, dtype=np.float32)
        for i in range(SEQUENCE_LENGTH):
            frame = seq[i]
            center_xy = frame[2, :2].copy()
            torso_len = float(np.linalg.norm(frame[0, :2] - frame[2, :2]))
            if torso_len < 1e-5:
                torso_len = 1.0
            for j in range(25):
                if j not in masked_set and np.any(frame[j] != 0.0):
                    norm_seq[i, j, 0] = facing_sign * (frame[j, 0] - center_xy[0]) / torso_len
                    norm_seq[i, j, 1] = (frame[j, 1] - center_xy[1]) / torso_len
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
            print(f"[HAMMER CURL ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[HAMMER CURL ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_curl(self, elbow, signed_torso, landmarks, seed_pre_rep=True):
        p_el, p_to = self.prev_elbow, self.prev_torso
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_elbow, self.prev_torso = p_el, p_to
        self.state, self.rep_started = "CURLING", True
        anchor = self.last_extended_elbow if self.last_extended_elbow is not None else REP_COMPLETE_ELBOW_ANGLE
        self.rep_start_elbow = max(anchor, p_el if p_el is not None else anchor)
        self.min_elbow = elbow
        seed_torso = p_to if p_to is not None else signed_torso
        if len(self.pre_torso_buf) >= 2:
            hi = max(min(self.pre_torso_buf[i], self.pre_torso_buf[i - 1]) for i in range(1, len(self.pre_torso_buf)))
            lo = min(max(self.pre_torso_buf[i], self.pre_torso_buf[i - 1]) for i in range(1, len(self.pre_torso_buf)))
            self.min_torso, self.max_torso = min(lo, hi, seed_torso), max(lo, hi, seed_torso)
        else:
            self.min_torso = self.max_torso = seed_torso
        self.pre_torso_buf = []
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, elbow=0.0, depth=False):
        return {
            "exercise": "Dumbbell Hammer Curls",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "elbow_angle": round(elbow, 1),
            "depth_reached": depth,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        PL = self.mp_pose.PoseLandmark
        nose = landmarks[PL.NOSE.value]
        l_ear, r_ear = landmarks[PL.LEFT_EAR.value], landmarks[PL.RIGHT_EAR.value]
        l_core = (landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.LEFT_ELBOW.value], landmarks[PL.LEFT_WRIST.value], landmarks[PL.LEFT_HIP.value])
        r_core = (landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_ELBOW.value], landmarks[PL.RIGHT_WRIST.value], landmarks[PL.RIGHT_HIP.value])
        l_sh, r_sh = l_core[0], r_core[0]
        l_kn, r_kn = landmarks[PL.LEFT_KNEE.value], landmarks[PL.RIGHT_KNEE.value]
        l_an, r_an = landmarks[PL.LEFT_ANKLE.value], landmarks[PL.RIGHT_ANKLE.value]
        l_vis_min, r_vis_min = min(p.visibility for p in l_core), min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping frame_buffer
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow = self.prev_torso = None
            self.prev_setup_wr = self.prev_setup_sh = self.prev_setup_side = None
            self.cnt["curl_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.peak_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    self.current_feedback = "Bad rep: Finish lowering your arm inside the frame!"
                    print(f"[HAMMER CURL REP #{self.good_reps + self.bad_reps} -> BAD REP] Reason: {self.current_feedback} | {ml_str}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.extended_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Show your arm and torso (side view)")

        self.out_of_view_frames = 0

        # Active-side lock
        if not self.rep_started or self.active_side is None:
            self.active_side = "RIGHT" if sum(p.visibility for p in r_core) > sum(p.visibility for p in l_core) else "LEFT"
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_elbow, self.prev_torso = "LEFT", None, None
            self.prev_setup_wr = self.prev_setup_sh = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_elbow, self.prev_torso = "RIGHT", None, None
            self.prev_setup_wr = self.prev_setup_sh = None

        ear, (sh, el, wr, hip), kn, an = (r_ear, r_core, r_kn, r_an) if self.active_side == "RIGHT" else (l_ear, l_core, l_kn, l_an)

        # Facing direction (+1 right, -1 left), locked during active rep
        ear_vis = ear.visibility >= EAR_VISIBILITY
        if not self.rep_started:
            if nose.visibility >= 0.35 and ear_vis and abs(nose.x - ear.x) > 0.012:
                self.facing_sign = 1.0 if (nose.x - ear.x) >= 0 else -1.0
            elif nose.visibility >= 0.35 and abs(nose.x - sh.x) > 0.015:
                self.facing_sign = 1.0 if (nose.x - sh.x) >= 0 else -1.0
            elif abs(wr.x - el.x) > 0.02:
                self.facing_sign = 1.0 if (wr.x - el.x) >= 0 else -1.0
        facing = self.facing_sign

        # Core side-view curl angles & scales
        elbow = calculate_angle(sh, el, wr)
        upper_arm_angle = calculate_angle(hip, sh, el)
        confirmed_low_elbow = max(elbow, self.prev_elbow) if (self.rep_started and self.prev_elbow is not None) else elbow

        upper_arm_len = max(math.hypot(sh.x - el.x, sh.y - el.y), 0.12)
        torso_len = max(math.hypot(sh.x - hip.x, sh.y - hip.y), 0.25)
        span_ratio = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = span_ratio < SETUP_MAX_SHOULDER_SPAN_RATIO
        is_side_active = span_ratio < ACTIVE_MAX_SHOULDER_SPAN_RATIO

        signed_torso = math.degrees(math.atan2(facing * (sh.x - hip.x), max(hip.y - sh.y, 0.05)))
        is_upright_setup = abs(signed_torso) <= SETUP_MAX_TORSO_TILT_DEG
        is_upright_active = abs(signed_torso) <= (SETUP_MAX_TORSO_TILT_DEG + 10.0)

        ear_sh_ratio = (abs(sh.y - ear.y) / torso_len) if ear_vis else None
        legs_vis = kn.visibility >= LEG_VISIBILITY and an.visibility >= LEG_VISIBILITY and 0.0 <= kn.y <= 1.05 and 0.0 <= an.y <= 1.05
        knee_angle = calculate_angle(hip, kn, an) if legs_vis else None

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Side View + Upright Stance + Extended Arm + Settled)
        # ---------------------------------------------------------
        is_arm_extended = elbow >= REP_COMPLETE_ELBOW_ANGLE
        arm_extended_setup = is_side_setup and is_upright_setup and elbow > SETUP_ELBOW_MIN_ANGLE

        if self.prev_setup_side != self.active_side:
            self.prev_setup_wr = self.prev_setup_sh = None
            self.prev_setup_side = self.active_side

        if self.prev_setup_wr is not None and self.prev_setup_sh is not None:
            wr_vel = math.hypot(wr.x - self.prev_setup_wr[0], wr.y - self.prev_setup_wr[1]) / torso_len
            sh_vel = math.hypot(sh.x - self.prev_setup_sh[0], sh.y - self.prev_setup_sh[1]) / torso_len
            settled = wr_vel <= SETUP_MAX_SETTLE_VELOCITY and sh_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_wr, self.prev_setup_sh = (wr.x, wr.y), (sh.x, sh.y)

        if is_arm_extended:
            self.last_extended_elbow = elbow

        if arm_extended_setup:
            self.extended_frames = (self.extended_frames + 1) if (self.is_ready or settled) else max(0, self.extended_frames - 1)
            if not self.rep_started:
                if ear_sh_ratio is not None and (settled or self.base_ear_sh is None):
                    self.base_ear_sh = _ema(self.base_ear_sh, ear_sh_ratio)
                if knee_angle is not None and (settled or self.base_knee is None):
                    self.base_knee = _ema(self.base_knee, knee_angle)
            if self.extended_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.extended_frames = max(0, self.extended_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Turn sideways to camera (side view)"
            elif not is_upright_setup:
                fb = "Stand upright sideways to camera"
            else:
                fb = "Let arm hang down to start"
            return self._result("WAITING", 0, fb, elbow)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & FORM DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("CURLING", "TOP", "LOWERING"):
            self.min_elbow = min(self.min_elbow, confirmed_low_elbow)
            self.max_upper_arm = max(self.max_upper_arm, upper_arm_angle)
            if self.prev_torso is not None:
                self.min_torso = min(self.min_torso, max(signed_torso, self.prev_torso))
                self.max_torso = max(self.max_torso, min(signed_torso, self.prev_torso))

            if self._step_debounce("profile", not is_side_active, DEBOUNCE_PROFILE):
                if self.is_side_view:
                    print(f"[HAMMER CURL FAULT] Lost side view: ratio={span_ratio:.2f}", flush=True)
                self.is_side_view = False

            vert_drop = (el.y - sh.y) / upper_arm_len
            if self._step_debounce("m_elev", upper_arm_angle > ADVISORY_UPPER_ARM_ANGLE or vert_drop < ADVISORY_MIN_VERTICAL_DROP, DEBOUNCE_DIAG):
                self.mild_flags.add("elbow_swing")
            if self._step_debounce("x_elev", upper_arm_angle > EXTREME_UPPER_ARM_ANGLE or vert_drop < EXTREME_MIN_VERTICAL_DROP, DEBOUNCE_EXTREME):
                if "elbow_swing" not in self.extreme_flags:
                    print(f"[HAMMER CURL FAULT] Elbow swing: uarm={upper_arm_angle:.1f}°, drop={vert_drop:.2f}", flush=True)
                self.extreme_flags.add("elbow_swing")

            if ear_sh_ratio is not None and self.base_ear_sh is not None:
                if self._step_debounce("m_shrug", ear_sh_ratio < self.base_ear_sh * ADVISORY_SHRUG_EAR_RATIO, DEBOUNCE_DIAG):
                    self.mild_flags.add("shrug")

            torso_swing = self.max_torso - self.min_torso
            torso_bad = signed_torso < -MAX_TORSO_LEAN_BACK_DEG or signed_torso > MAX_TORSO_LEAN_FORWARD_DEG or torso_swing > MAX_TORSO_SWING_RANGE_DEG
            if self._step_debounce("m_torso", torso_swing > 6.0 or signed_torso < -7.0, DEBOUNCE_DIAG):
                self.mild_flags.add("torso_sway")
            if self._step_debounce("x_torso", torso_bad, DEBOUNCE_TORSO):
                if "torso_sway" not in self.extreme_flags:
                    print(f"[HAMMER CURL FAULT] Torso momentum: tilt={signed_torso:.1f}°, range={torso_swing:.1f}°", flush=True)
                self.extreme_flags.add("torso_sway")

            if knee_angle is not None and self.base_knee is not None:
                if self._step_debounce("m_knee", abs(knee_angle - self.base_knee) > ADVISORY_KNEE_BOUNCE_DEG, DEBOUNCE_KNEE):
                    self.mild_flags.add("knee_bounce")

            if self.state == "LOWERING" and self.prev_elbow is not None:
                if self._step_debounce("m_drop", (elbow - self.prev_elbow) > ADVISORY_DROP_SPEED_MAX, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (NO PING-PONG + CONTINUOUS TURNAROUND)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if arm_extended_setup:
                self.unlock_frames += 1
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames = "EXTENDED", 0
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Curl the weight up."
            else:
                self.unlock_frames = 0
            return self._result(self.state, 0, self.current_feedback, elbow)

        is_peak = confirmed_low_elbow <= FULL_CURL_PEAK_ANGLE

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "EXTENDED", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Curl the weight up!"

        elif self.state == "EXTENDED":
            if not (is_side_active and is_upright_active):
                self.cnt["curl_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.extended_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Turn sideways to camera with arm hanging to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                self.pre_torso_buf.append(signed_torso)
                if len(self.pre_torso_buf) > 6:
                    self.pre_torso_buf.pop(0)
                if self._step_debounce("curl_start", elbow < CURL_START_ELBOW_ANGLE, DEBOUNCE_CURL_START):
                    self._start_new_curl(elbow, signed_torso, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Curl up to your chest..."

        elif self.state == "CURLING" and not started_this_frame:
            if is_peak:
                self.state, self.peak_reached, self.cnt["rev"] = "TOP", True, 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Good squeeze! Lower the weight under control."
            elif self._step_debounce("rev", (elbow - self.min_elbow) > EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP):
                self.state, self.max_return_elbow, self.stall_peak_elbow = "LOWERING", elbow, elbow
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                self.current_feedback = "Incomplete curl! Lowering arm early..."
                print(f"[HAMMER CURL FAULT] Early reversal before {int(FULL_CURL_PEAK_ANGLE)}° peak: min_elbow={self.min_elbow:.1f}°", flush=True)

        elif self.state == "TOP" and elbow > LOWERING_START_ELBOW_ANGLE and (elbow - self.min_elbow) >= LOWERING_MIN_RISE_DELTA:
            self.state, self.max_return_elbow, self.stall_peak_elbow = "LOWERING", elbow, elbow
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower arm down under control..."

        elif self.state == "LOWERING":
            confirmed_high = min(elbow, self.prev_elbow) if self.prev_elbow is not None else elbow
            self.max_return_elbow = max(self.max_return_elbow, confirmed_high)
            lowered_enough = (self.max_return_elbow - self.min_elbow) >= MIN_DESCENT_FOR_PARTIAL_REP

            if not self.peak_reached and not lowered_enough and is_peak:
                self.state, self.peak_reached = "TOP", True
                self.stall_frames = self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Good squeeze! Lower the weight under control."
            else:
                clean_turn = self.max_return_elbow >= REP_COMPLETE_ELBOW_ANGLE and (self.max_return_elbow - elbow) >= TURNAROUND_DROP_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                rebound_cond = lowered_enough and PARTIAL_BOTTOM_REBOUND_MIN_ANGLE <= self.max_return_elbow < REP_COMPLETE_ELBOW_ANGLE and (self.max_return_elbow - elbow) > PARTIAL_BOTTOM_REBOUND_DELTA
                if self._step_debounce("rebound", rebound_cond, DEBOUNCE_BOTTOM_REBOUND):
                    self.full_extension_bottom = False

                if lowered_enough and not is_arm_extended and not clean_turn:
                    if elbow >= self.stall_peak_elbow + LOWERING_STALL_PROGRESS_DEG:
                        self.stall_peak_elbow, self.stall_frames = elbow, 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= LOWERING_STALL_FRAMES:
                            self.full_extension_bottom = False
                else:
                    self.stall_frames, self.stall_peak_elbow = 0, elbow

        if self.rep_started and not started_this_frame and self.state in ("CURLING", "TOP", "LOWERING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("EXTENDED", "CURLING", "TOP", "LOWERING"):
            self.prev_elbow, self.prev_torso = elbow, signed_torso
        else:
            self.prev_elbow = self.prev_torso = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_ext = self._step_debounce("complete", self.rep_started and not started_this_frame and is_arm_extended, DEBOUNCE_COMPLETE)
        turned_bottom = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_extension_bottom) and self.cnt.get("rebound", 0) >= DEBOUNCE_BOTTOM_REBOUND
        stalled = (not self.full_extension_bottom) and self.stall_frames >= LOWERING_STALL_FRAMES

        if self.rep_started and not started_this_frame and self.state in ("LOWERING", "TOP", "CURLING") and (returned_ext or turned_bottom or rebounded or stalled):
            if not self._is_real_attempt():
                self._reset_rep_tracking()
                if is_side_active and is_upright_active:
                    self.state = "EXTENDED"
                    return self._result("EXTENDED", 100, self.current_feedback, elbow)
                self.state, self.is_ready, self.extended_frames = "WAITING", False, 0
                self._clear_baselines()
                return self._result("WAITING", 0, "Turn sideways to camera with arm hanging to resume.", elbow)

            torso_swing = self.max_torso - self.min_torso
            if self.min_torso < -MAX_TORSO_LEAN_BACK_DEG or torso_swing > MAX_TORSO_SWING_RANGE_DEG:
                self.extreme_flags.add("torso_sway")

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Stay in side view! Stand sideways and let arm hang to reset."
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)
            elif not self.peak_reached and not self.full_extension_bottom:
                reason = f"Bad rep: Half rep and no full stretch! Squeeze past {int(FULL_CURL_PEAK_ANGLE)}° and extend fully."
            elif not self.peak_reached:
                reason = (
                    f"Bad rep: Half rep! Squeeze higher until elbow passes {int(FULL_CURL_PEAK_ANGLE)}°."
                    if self.min_elbow <= HALF_CURL_THRESHOLD_ANGLE
                    else "Bad rep: Movement was too shallow! Curl weight up toward your chest."
                )
            elif not self.full_extension_bottom:
                reason = "Bad rep: Extend your arm all the way down into a full stretch!"
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI detected hammer curl posture or arm mechanics breakdown.")

            rep_num = self.good_reps + self.bad_reps + 1
            lost_profile = not self.is_side_view
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[HAMMER CURL REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_elbow={self.min_elbow:.1f}°, max_low_elbow={self.max_return_elbow:.1f}°, "
                    f"max_uarm={self.max_upper_arm:.1f}°, min_torso={self.min_torso:.1f}°, torso_swing={torso_swing:.1f}°",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great hammer curl! Clean squeeze and control.")
                print(
                    f"[HAMMER CURL REP #{rep_num} -> GOOD REP] {ml_str} | min_elbow={self.min_elbow:.1f}°, "
                    f"max_uarm={self.max_upper_arm:.1f}°, min_torso={self.min_torso:.1f}°, torso_swing={torso_swing:.1f}°",
                    flush=True,
                )

            # Never lock out continuous sets on normal form/ROM faults; only lock if side view was lost or arm stalled mid-air
            if lost_profile or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self._reset_rep_tracking()
            elif (turned_bottom or (reason is not None and rebounded)) and is_side_active and is_upright_active:
                self._start_new_curl(elbow, signed_torso, landmarks, seed_pre_rep=False)
                self.prev_elbow, self.prev_torso = elbow, signed_torso
            else:
                self.state, self.unlock_frames = "EXTENDED", 0
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "EXTENDED" else int(max(0.0, min(1.0, (150.0 - elbow) / 80.0)) * 100)
        if not self.is_side_view: score -= 35
        if not self.full_extension_bottom: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.peak_reached and self.rep_started: score -= 20

        return self._result(self.state, max(0, score), self.current_feedback, elbow, self.peak_reached)
