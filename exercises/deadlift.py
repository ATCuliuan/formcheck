import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Side View, Bottom Hinge Floor Start + Settled)
SETUP_BOTTOM_MAX_HINGE_ANGLE = 125.0
SETUP_WRIST_KNEE_RATIO = 0.08
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.42
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.54
SETUP_MIN_KNEE_ANGLE = 85.0
SETUP_MAX_KNEE_ANGLE = 162.0
SETUP_MAX_SETTLE_VELOCITY = 0.045
SETUP_MIN_READY_FRAMES = 8
UNLOCK_RESET_FRAMES = 6
MIN_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 14
PRE_REP_FRAMES = 5

# 2. Form Diagnostics & Extreme Safety Nets
ADVISORY_MIN_SPINE_ANGLE = 142.0
EXTREME_MIN_SPINE_ANGLE = 130.0
ADVISORY_MIN_KNEE_SQUAT_ANGLE = 88.0
EXTREME_MIN_KNEE_SQUAT_ANGLE = 78.0
ADVISORY_HINGE_KNEE_LOCKOUT = 156.0
EXTREME_HINGE_KNEE_LOCKOUT = 164.0
HINGE_PHASE_MAX_HIP_ANGLE = 135.0
ADVISORY_LOCKOUT_SLANT_DEG = 10.0
EXTREME_LOCKOUT_SLANT_DEG = 19.0
ADVISORY_BAR_DRIFT_RATIO = 0.65
EXTREME_BAR_DRIFT_RATIO = 0.75
ADVISORY_HEEL_LIFT_RATIO = 0.12
ADVISORY_DROP_SPEED_MAX = 28.0

# 3. Deadlift Lockout, Attempt Gate, Half-Rep & Turnaround Thresholds
ASCENDING_START_HINGE_ANGLE = 130.0
DEBOUNCE_PULL_START = 2
MIN_VALID_REP_HINGE_GAIN = 15.0
MIN_ATTEMPT_FRAMES = 5
HALF_LOCKOUT_MIN_HINGE_ANGLE = 138.0
TOP_LOCKOUT_HINGE_ANGLE = 152.0
TOP_KNEE_MIN_ANGLE = 158.0
TOP_HIP_MIN_ANGLE = 155.0
TOP_LOCKOUT_MAX_TILT_DEG = 22.0
DESCENDING_START_HINGE_ANGLE = 145.0
DESCENDING_MIN_DROP_DELTA = 6.0
EARLY_REVERSAL_DELTA = 7.0
REP_COMPLETE_HINGE_ANGLE = 125.0
DEBOUNCE_BOTTOM_COMPLETE = 2
TURNAROUND_RISE_DELTA = 8.0
DEBOUNCE_TURNAROUND = 2

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 4
DEBOUNCE_DIAG = 4
DEBOUNCE_KNEE_LOCK = 3
DEBOUNCE_SLANT = 3
DEBOUNCE_HEEL = 3
DEBOUNCE_DROP = 2
DEBOUNCE_HALF_REP = 3
DEBOUNCE_EXTREME = 3

ML_FAULT_CONFIDENCE_THRESHOLD = 0.62
MIN_STGCN_REP_FRAMES = 4
SEQUENCE_LENGTH = 30
DEADLIFT_MASKED_JOINTS = (15, 19)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("back_round", "Bad rep: AI flagged back rounding! Keep your spine flat and chest proud."),
    ("stiff_leg", "Bad rep: AI flagged stiff-leg pull! Drive legs and hips together."),
    ("squat", "Bad rep: AI flagged squatting the deadlift! Hinge hips back instead of dropping them."),
    ("slant", "Bad rep: AI flagged slanted lockout! Stand straight vertical without leaning back."),
    ("bar_drift", "Bad rep: AI flagged bar drifting forward! Keep bar close to your shins."),
)
EXTREME_SAFETY = (
    ("back_round", "Bad rep: Severe back rounding! Flatten your spine and brace your core."),
    ("squat", "Bad rep: Deep squat cheat! Hinge hips back instead of dropping them below knees."),
    ("stiff_leg", "Bad rep: Knees locked stiff during hinge! Bend knees and drive through heels."),
    ("slant", "Bad rep: Severe slanted/hyperextended lockout! Stand straight vertical at the top."),
    ("bar_drift", "Bad rep: Bar drifted way forward! Keep bar tightly over midfoot."),
)
GOOD_REMINDERS = (
    ("back_round", "Good rep! Reminder: Brace your lats and core tightly to keep a flatter spine."),
    ("stiff_leg", "Good rep! Reminder: Keep a slight knee bend off the floor so hips and legs drive together."),
    ("squat", "Good rep! Reminder: Start with hips slightly higher rather than squatting down."),
    ("slant", "Good rep! Reminder: Finish standing straight vertical without leaning back."),
    ("bar_drift", "Good rep! Reminder: Keep the bar hugging closer to your shins."),
    ("heel_lift", "Good rep! Reminder: Keep heels planted flat and drive through midfoot."),
    ("fast_drop", "Good rep! Reminder: Control the negative as you lower the bar."),
)


def _ema(prev, val, alpha=0.10):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class DeadliftTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = self.baseline_ankle_y = None
        self.setup_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Stand sideways, hinge down with soft knees and grip the bar"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_setup_history()
        self._reset_rep_tracking()

        self.interpreter = None
        resolved = os.path.join("models", "tflite", "st_gcn_deadlift.tflite")
        if os.path.exists(resolved):
            try:
                self.interpreter = Interpreter(model_path=resolved)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[DEADLIFT ST-GCN] Loaded {resolved} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[DEADLIFT ERROR] Failed to load {resolved}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[DEADLIFT ST-GCN] Model not found at {resolved}; running kinematics only.", flush=True)

    def _clear_setup_history(self):
        self.last_bottom_hinge = self.prev_setup_sh = self.prev_setup_hip = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.lockout_reached = self.half_lockout_reached = False
        self.is_side_view = self.ml_ok = True
        self.rep_start_hinge = 115.0
        self.max_hinge_angle = self.max_top_slant = self.max_hinge_knee = self.max_bar_drift = 0.0
        self.min_return_hinge = self.min_spine = self.min_knee = 180.0
        self.prev_hinge = self.prev_knee = None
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
        return (
            (self.max_hinge_angle - self.rep_start_hinge) >= MIN_VALID_REP_HINGE_GAIN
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
        """Canonical 2D sagittal torso normalization (90th-pct upright torso scale, Z=0, clipped ±5.0) matching prepare_fit3d_data.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)
        seq[:, DEADLIFT_MASKED_JOINTS, :] = 0.0

        kn_dx = float(np.mean(0.5 * (seq[:, 13, 0] + seq[:, 17, 0]) - seq[:, 0, 0]))
        wr_an_dx = float(np.mean(0.5 * (seq[:, 6, 0] + seq[:, 10, 0]) - 0.5 * (seq[:, 14, 0] + seq[:, 18, 0])))
        sh_dx = float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
        cue = kn_dx + 0.5 * wr_an_dx
        facing_sign = (1.0 if cue >= 0.0 else -1.0) if abs(cue) >= 0.015 else (1.0 if sh_dx >= 0.0 else -1.0)
        if facing_sign < 0.0:
            for l_i, r_i in LR_SWAP_PAIRS:
                tmp = seq[:, l_i, :].copy()
                seq[:, l_i, :] = seq[:, r_i, :]
                seq[:, r_i, :] = tmp

        torso_lens = np.linalg.norm(seq[:, 0, :2] - seq[:, 2, :2], axis=1)
        scale = max(float(np.percentile(torso_lens, 90)), 0.05)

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
            print(f"[DEADLIFT ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[DEADLIFT ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_pull(self, hinge_angle, landmarks, seed_pre_rep=True):
        prior_hinge, prior_knee = self.prev_hinge, self.prev_knee
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_hinge, self.prev_knee = prior_hinge, prior_knee
        self.state, self.rep_started = "ASCENDING", True
        anchor = self.last_bottom_hinge if self.last_bottom_hinge is not None else REP_COMPLETE_HINGE_ANGLE
        self.rep_start_hinge = min(anchor, prior_hinge if prior_hinge is not None else hinge_angle, hinge_angle)
        self.max_hinge_angle = hinge_angle
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, hip=0.0, knee=0.0, depth=False):
        return {
            "exercise": "Deadlift",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "hip_angle": round(hip, 1),
            "knee_angle": round(knee, 1),
            "depth_reached": depth,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        PL = self.mp_pose.PoseLandmark
        l_ear, r_ear = landmarks[PL.LEFT_EAR.value], landmarks[PL.RIGHT_EAR.value]
        l_wr, r_wr = landmarks[PL.LEFT_WRIST.value], landmarks[PL.RIGHT_WRIST.value]
        l_core = (landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.LEFT_HIP.value], landmarks[PL.LEFT_KNEE.value], landmarks[PL.LEFT_ANKLE.value])
        r_core = (landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_HIP.value], landmarks[PL.RIGHT_KNEE.value], landmarks[PL.RIGHT_ANKLE.value])
        l_sh, r_sh = l_core[0], r_core[0]
        l_vis_min, r_vis_min = min(p.visibility for p in l_core), min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping frame_buffer
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_hinge = self.prev_knee = None
            self.prev_setup_sh = self.prev_setup_hip = None
            self.cnt["pull_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.lockout_reached or self.state == "DESCENDING"):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    self.current_feedback = "Bad rep: Finish lowering the bar to the floor inside frame!"
                    print(f"[DEADLIFT REP #{self.good_reps + self.bad_reps} -> BAD REP] Reason: {self.current_feedback} | {ml_str}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.setup_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.active_side = self.baseline_ankle_y = None
                self._clear_setup_history()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Show full side profile of working body")

        self.out_of_view_frames = 0

        # Active-side lock
        if not self.rep_started or self.active_side is None:
            self.active_side = "RIGHT" if sum(p.visibility for p in r_core) > sum(p.visibility for p in l_core) else "LEFT"
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_hinge, self.prev_knee = "LEFT", None, None
            self.prev_setup_sh = self.prev_setup_hip = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_hinge, self.prev_knee = "RIGHT", None, None
            self.prev_setup_sh = self.prev_setup_hip = None

        ear, wr, (sh, hip, kn, an) = (r_ear, r_wr, r_core) if self.active_side == "RIGHT" else (l_ear, l_wr, l_core)

        # Core sagittal deadlift geometry
        knee = calculate_angle(hip, kn, an)
        hip_ang = calculate_angle(sh, hip, kn)
        hinge = (hip_ang + knee) * 0.5
        confirmed_high_hinge = min(hinge, self.prev_hinge) if (self.rep_started and self.prev_hinge is not None) else hinge

        spine = calculate_angle(ear, sh, hip) if ear.visibility >= MIN_VISIBILITY else None
        wr_vis = wr.visibility >= MIN_VISIBILITY

        torso_len = max(math.hypot(sh.x - hip.x, sh.y - hip.y), 0.20)
        span_ratio = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = span_ratio < SETUP_MAX_SHOULDER_SPAN_RATIO
        is_side_active = span_ratio < ACTIVE_MAX_SHOULDER_SPAN_RATIO
        torso_tilt_deg = math.degrees(math.atan2(abs(sh.x - hip.x), max(abs(hip.y - sh.y), 1e-6)))

        is_at_bottom = hinge <= SETUP_BOTTOM_MAX_HINGE_ANGLE or (wr_vis and wr.y >= kn.y - SETUP_WRIST_KNEE_RATIO * torso_len and hinge < 140.0)
        is_knee_locked_in_hinge = knee >= SETUP_MAX_KNEE_ANGLE
        is_bottom_setup = is_side_setup and is_at_bottom and knee >= SETUP_MIN_KNEE_ANGLE and not is_knee_locked_in_hinge

        is_joints_extended = confirmed_high_hinge >= TOP_LOCKOUT_HINGE_ANGLE or (knee >= TOP_KNEE_MIN_ANGLE and hip_ang >= TOP_HIP_MIN_ANGLE)
        is_top_locked = is_joints_extended and torso_tilt_deg <= TOP_LOCKOUT_MAX_TILT_DEG

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Side View + Bottom Hinge + Soft Knees + Settled)
        # ---------------------------------------------------------
        if self.prev_setup_side != self.active_side:
            self.prev_setup_sh = self.prev_setup_hip = None
            self.prev_setup_side = self.active_side

        if self.prev_setup_sh is not None and self.prev_setup_hip is not None:
            sh_vel = math.hypot(sh.x - self.prev_setup_sh[0], sh.y - self.prev_setup_sh[1]) / torso_len
            hip_vel = math.hypot(hip.x - self.prev_setup_hip[0], hip.y - self.prev_setup_hip[1]) / torso_len
            settled = sh_vel <= SETUP_MAX_SETTLE_VELOCITY and hip_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_sh, self.prev_setup_hip = (sh.x, sh.y), (hip.x, hip.y)

        if hinge <= REP_COMPLETE_HINGE_ANGLE:
            self.last_bottom_hinge = hinge

        if is_bottom_setup:
            self.setup_frames = (self.setup_frames + 1) if (self.is_ready or settled) else max(0, self.setup_frames - 1)
            if not self.rep_started and (settled or self.baseline_ankle_y is None):
                self.baseline_ankle_y = _ema(self.baseline_ankle_y, an.y)
            if self.setup_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.setup_frames = max(0, self.setup_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Turn sideways to camera (side view)"
            elif knee < SETUP_MIN_KNEE_ANGLE:
                fb = "Raise hips slightly (do not deep-squat the setup)"
            elif is_at_bottom and is_knee_locked_in_hinge:
                fb = "Bend your knees slightly (do not lock knees in setup)"
            else:
                fb = "Hinge down with soft knees and hold the bar at the bottom to begin"
            return self._result("WAITING", 0, fb, hip_ang, knee)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("ASCENDING", "TOP", "DESCENDING"):
            self.max_hinge_angle = max(self.max_hinge_angle, confirmed_high_hinge)
            confirmed_low_knee = max(knee, self.prev_knee) if self.prev_knee is not None else knee
            self.min_knee = min(self.min_knee, confirmed_low_knee)
            if spine is not None:
                self.min_spine = min(self.min_spine, spine)

            if self._step_debounce("profile", not is_side_active, DEBOUNCE_PROFILE):
                if self.is_side_view:
                    print(f"[DEADLIFT FAULT] Lost side view: ratio={span_ratio:.2f}", flush=True)
                self.is_side_view = False

            if spine is not None:
                if self._step_debounce("m_back", spine < ADVISORY_MIN_SPINE_ANGLE, DEBOUNCE_DIAG): self.mild_flags.add("back_round")
                if self._step_debounce("x_back", spine < EXTREME_MIN_SPINE_ANGLE, DEBOUNCE_EXTREME): self.extreme_flags.add("back_round")

            if self._step_debounce("m_squat", knee < ADVISORY_MIN_KNEE_SQUAT_ANGLE, DEBOUNCE_DIAG): self.mild_flags.add("squat")
            if self._step_debounce("x_squat", knee < EXTREME_MIN_KNEE_SQUAT_ANGLE, DEBOUNCE_EXTREME): self.extreme_flags.add("squat")
            if hip_ang < HINGE_PHASE_MAX_HIP_ANGLE:
                self.max_hinge_knee = max(self.max_hinge_knee, knee)
            if self._step_debounce("m_stiff", hip_ang < HINGE_PHASE_MAX_HIP_ANGLE and knee >= ADVISORY_HINGE_KNEE_LOCKOUT, DEBOUNCE_KNEE_LOCK): self.mild_flags.add("stiff_leg")
            if self._step_debounce("x_stiff", hip_ang < HINGE_PHASE_MAX_HIP_ANGLE and knee >= EXTREME_HINGE_KNEE_LOCKOUT, DEBOUNCE_EXTREME): self.extreme_flags.add("stiff_leg")

            near_top = hip_ang >= 150.0 and knee >= 155.0
            if near_top:
                self.max_top_slant = max(self.max_top_slant, torso_tilt_deg)
            if self._step_debounce("m_slant", near_top and torso_tilt_deg > ADVISORY_LOCKOUT_SLANT_DEG, DEBOUNCE_SLANT): self.mild_flags.add("slant")
            if self._step_debounce("x_slant", near_top and torso_tilt_deg > EXTREME_LOCKOUT_SLANT_DEG, DEBOUNCE_EXTREME): self.extreme_flags.add("slant")

            if wr_vis:
                wrist_drift = abs(wr.x - an.x) / torso_len
                self.max_bar_drift = max(self.max_bar_drift, wrist_drift)
                if self._step_debounce("m_drift", wrist_drift > ADVISORY_BAR_DRIFT_RATIO, DEBOUNCE_DIAG): self.mild_flags.add("bar_drift")
                if self._step_debounce("x_drift", wrist_drift > EXTREME_BAR_DRIFT_RATIO, DEBOUNCE_EXTREME): self.extreme_flags.add("bar_drift")

            if self.baseline_ankle_y is not None and self._step_debounce("m_heel", ((self.baseline_ankle_y - an.y) / torso_len) > ADVISORY_HEEL_LIFT_RATIO, DEBOUNCE_HEEL):
                self.mild_flags.add("heel_lift")

            if self.state in ("DESCENDING", "TOP") and self.prev_hinge is not None:
                if self._step_debounce("m_drop", (self.prev_hinge - hinge) > ADVISORY_DROP_SPEED_MAX, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (BOTTOM_SETUP -> ASCENDING -> TOP -> DESCENDING)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_bottom_setup:
                self.unlock_frames += 1
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames = "BOTTOM_SETUP", 0
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Drive through heels and stand tall."
            else:
                self.unlock_frames = 0
            return self._result(self.state, 0, self.current_feedback, hip_ang, knee)

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "BOTTOM_SETUP", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Drive through heels and pull the bar up!"

        elif self.state == "BOTTOM_SETUP":
            if not is_side_active:
                self.cnt["pull_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.setup_frames = self.rest_exit_frames = 0
                    self.baseline_ankle_y = None
                    self._clear_setup_history()
                    self._reset_rep_tracking()
                    self.current_feedback = "Turn sideways and hinge down to resume deadlifts."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                if self._step_debounce("pull_start", hinge > ASCENDING_START_HINGE_ANGLE, DEBOUNCE_PULL_START):
                    self._start_new_pull(hinge, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Drive hips forward, keep bar close to shins..."

        elif self.state == "ASCENDING" and not started_this_frame:
            if is_top_locked:
                self.lockout_reached, self.state, self.cnt["rev"] = True, "TOP", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Vertical lockout reached! Hinge hips back to lower the bar."
            elif self._step_debounce("rev", (self.max_hinge_angle - hinge) > EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP):
                if self.max_hinge_angle >= HALF_LOCKOUT_MIN_HINGE_ANGLE:
                    self.half_lockout_reached = True
                self.state, self.min_return_hinge, self.cnt["turn"] = "DESCENDING", hinge, 0
                self.current_feedback = "Incomplete lockout! Lowering before standing tall..."
                print(f"[DEADLIFT FAULT] Early reversal before lockout: max_hinge={self.max_hinge_angle:.1f}°, tilt={torso_tilt_deg:.1f}°", flush=True)

        elif self.state == "TOP" and hinge < DESCENDING_START_HINGE_ANGLE and (self.max_hinge_angle - hinge) >= DESCENDING_MIN_DROP_DELTA:
            self.state, self.min_return_hinge, self.cnt["turn"] = "DESCENDING", hinge, 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Control the bar back down past your knees..."

        elif self.state == "DESCENDING":
            self.min_return_hinge = min(self.min_return_hinge, hinge)
            if not self.lockout_reached and is_top_locked:
                self.lockout_reached, self.half_lockout_reached, self.state = True, False, "TOP"
                self.cnt["rev"] = self.cnt["turn"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Vertical lockout reached! Hinge hips back to lower the bar."
            else:
                clean_turn = self.min_return_hinge <= REP_COMPLETE_HINGE_ANGLE and (hinge - self.min_return_hinge) >= TURNAROUND_RISE_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

        if self.rep_started and not started_this_frame and self.state in ("ASCENDING", "TOP", "DESCENDING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("BOTTOM_SETUP", "ASCENDING", "TOP", "DESCENDING"):
            self.prev_hinge, self.prev_knee = hinge, knee
        else:
            self.prev_hinge = self.prev_knee = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_bottom = self._step_debounce("complete", self.rep_started and not started_this_frame and is_at_bottom and hinge <= REP_COMPLETE_HINGE_ANGLE, DEBOUNCE_BOTTOM_COMPLETE)
        turned_bottom = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND

        if self.rep_started and not started_this_frame and self.state in ("DESCENDING", "TOP", "ASCENDING") and (returned_bottom or turned_bottom):
            hinge_gain = self.max_hinge_angle - self.rep_start_hinge
            if not self._is_real_attempt():
                self._reset_rep_tracking()
                if is_side_active:
                    self.state = "BOTTOM_SETUP"
                    return self._result("BOTTOM_SETUP", 100, self.current_feedback, hip_ang, knee)
                self.state, self.is_ready, self.setup_frames = "WAITING", False, 0
                self.baseline_ankle_y = None
                self._clear_setup_history()
                return self._result("WAITING", 0, "Turn sideways and hinge down to resume deadlifts.", hip_ang, knee)

            if self.min_knee < EXTREME_MIN_KNEE_SQUAT_ANGLE:
                self.extreme_flags.add("squat")
            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Stand sideways to camera! Hold bottom setup to reset."
            elif not self.lockout_reached:
                reason = (
                    "Bad rep: Half rep! Stand all the way tall to full vertical lockout."
                    if (self.max_hinge_angle >= HALF_LOCKOUT_MIN_HINGE_ANGLE or self.half_lockout_reached)
                    else "Bad rep: Pull was too shallow! Drive hips to full vertical lockout."
                )
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged deadlift spinal curvature or posture breakdown.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + 1
            lost_profile = not self.is_side_view
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[DEADLIFT REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"max_hinge={self.max_hinge_angle:.1f}° (gain={hinge_gain:.1f}°), "
                    f"min_spine={self.min_spine:.1f}°, min_knee={self.min_knee:.1f}°, hinge_knee={self.max_hinge_knee:.1f}°, "
                    f"slant={self.max_top_slant:.1f}°, drift={self.max_bar_drift:.2f}",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great deadlift! Clean hinge and vertical lockout.")
                print(
                    f"[DEADLIFT REP #{rep_num} -> GOOD REP] {ml_str} | max_hinge={self.max_hinge_angle:.1f}°, "
                    f"min_spine={self.min_spine:.1f}°, min_knee={self.min_knee:.1f}°, hinge_knee={self.max_hinge_knee:.1f}°, "
                    f"slant={self.max_top_slant:.1f}°, drift={self.max_bar_drift:.2f}",
                    flush=True,
                )

            # Never lock out continuous sets on form/ROM faults (e.g. squat or stiff-leg cheats); only lock if side view was lost
            if lost_profile:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self._reset_rep_tracking()
            elif turned_bottom and is_side_active:
                self._start_new_pull(hinge, landmarks, seed_pre_rep=False)
                self.prev_hinge, self.prev_knee = hinge, knee
            else:
                self.state = "BOTTOM_SETUP"
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "BOTTOM_SETUP" else int(max(0.0, min(1.0, (hinge - 105.0) / 47.0)) * 100)
        if not self.is_side_view: score -= 35
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.lockout_reached and self.state == "DESCENDING": score -= 30

        return self._result(self.state, max(0, score), self.current_feedback, hip_ang, knee, self.lockout_reached)
