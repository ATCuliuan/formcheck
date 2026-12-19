import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Side View, Standing Tall, Vertical Shins + Settled)
SETUP_HIP_MIN_ANGLE = 156.0
SETUP_KNEE_MIN_ANGLE = 148.0
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.42
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.54
SETUP_MAX_SHIN_DRIFT = 0.28
SETUP_MAX_SETTLE_VELOCITY = 0.055
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 4
MIN_VISIBILITY = 0.35
EAR_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 16
PRE_REP_FRAMES = 5

# 2. Identity Guard (Squat Cheat) & Scale-Invariant Form Diagnostics / Extreme Safety Nets
SQUAT_CHEAT_MIN_KNEE_ANGLE = 130.0
SQUAT_CHEAT_MAX_SHIN_DRIFT = 0.34
ADVISORY_SPINE_NECK_ANGLE = 126.0
EXTREME_SPINE_ROUND_ANGLE = 104.0
ADVISORY_STRAIGHT_KNEE_ANGLE = 175.0
ADVISORY_MIN_THIGH_SLANT_DEG = 5.0
ADVISORY_KNEE_FREEZE_DELTA = 18.0
ADVISORY_SHIN_DRIFT = 0.26
ADVISORY_DROP_SPEED_MAX = 26.0
EXTREME_DROP_SPEED_MAX = 38.0
ADVISORY_SH_DROP_MIN = 0.06

# 3. Hinge Depth, Half-Rep, Continuous Turnaround & Standing Lockout Thresholds
HINGE_START_HIP_ANGLE = 150.0
DEBOUNCE_HINGE_START = 2
MIN_VALID_REP_HIP_ANGLE = 144.0
MIN_ATTEMPT_FRAMES = 6
FULL_HINGE_MAX_HIP_ANGLE = 112.0
MIN_PARALLEL_TORSO_TILT_DEG = 54.0
HALF_HINGE_THRESHOLD_ANGLE = 138.0
EXTENDING_START_HIP_ANGLE = 116.0
EXTENDING_MIN_RISE_DELTA = 8.0
EARLY_REVERSAL_DELTA = 10.0
REP_COMPLETE_HIP_ANGLE = 156.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_DROP_DELTA = 10.0
DEBOUNCE_TURNAROUND = 2
MIN_ASCENT_FOR_PARTIAL_REP = 18.0
PARTIAL_TOP_REBOUND_MIN_ANGLE = 122.0
PARTIAL_TOP_REBOUND_DELTA = 12.0
PARTIAL_TOP_REBOUND_DROP_MIN = 0.05
DEBOUNCE_TOP_REBOUND = 3
EXTENDING_STALL_FRAMES = 26
EXTENDING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_REHINGE_DELTA = 14.0
DEBOUNCE_LOCKED_REHINGE = 3

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 4
DEBOUNCE_SQUAT = 4
DEBOUNCE_DIAG = 4
DEBOUNCE_EXTREME = 4
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 4

ML_FAULT_CONFIDENCE_THRESHOLD = 0.70
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
GOOD_MORNING_MASKED_JOINTS = (3, 5, 6, 7, 9, 10, 11, 20, 21, 22, 23, 24)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("spine_round", "Bad rep: AI flagged spinal rounding! Keep chest proud and back flat."),
    ("knee_drift", "Bad rep: AI flagged knees drifting forward! Keep shins vertical and push hips back."),
    ("locked_knee", "Bad rep: AI flagged stiff-leg hinge breakdown! Keep a soft bend in your knees."),
)
EXTREME_SAFETY = (
    ("spine_round", "Bad rep: Severe back/neck collapse! Brace your core and keep your spine neutral."),
    ("fast_drop", "Bad rep: Dropped torso too fast! Hinge down slowly under control."),
)
GOOD_REMINDERS = (
    ("spine_round", "Good rep! Reminder: Keep your chest proud and back flat."),
    ("knee_drift", "Good rep! Reminder: Keep shins vertical and push hips further back."),
    ("locked_knee", "Good rep! Reminder: Keep a soft bend in your knees as you hinge."),
    ("fast_drop", "Good rep! Reminder: Hinge down a little slower with control."),
)


def _ema(prev, val, alpha=0.10):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class GoodMorningTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = self.locked_bent_anchor = None
        self.standing_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Stand sideways with a soft bend in your knees to begin"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_good_morning.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[GOOD MORNING ST-GCN] Loaded {model_path} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[GOOD MORNING ERROR] Failed to load {model_path}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[GOOD MORNING ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.baseline_knee = None
        self.prev_setup_sh = self.prev_setup_hip = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.target_hinge_reached = self.half_hinge_reached = False
        self.full_lockout_top = self.is_side_view = self.not_squatting = self.ml_ok = True
        self.min_hip = self.min_knee = self.min_spine = self.ext_base_hip = 180.0
        self.max_tilt = self.max_ext_hip = self.stall_peak_hip = 0.0
        self.min_ext_sh_y = 1.0
        self.stall_frames = 0
        self.prev_hip = self.prev_tilt = self.prev_sh_y = self.prev_knee = None
        self.mild_flags = set()
        self.extreme_flags = set()
        self.cnt = {}
        self.frame_buffer = []

    def _step_debounce(self, key, cond, limit):
        val = (self.cnt.get(key, 0) + 1) if cond else max(0, self.cnt.get(key, 0) - 1)
        self.cnt[key] = val
        return val >= limit

    def _is_real_attempt(self):
        if self.target_hinge_reached:
            return True
        return self.min_hip <= MIN_VALID_REP_HIP_ANGLE and len(self.frame_buffer) >= MIN_ATTEMPT_FRAMES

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

        # Strict side-view occlusion lock: mirror camera-facing near leg (hip, kn, an, toe) onto occluded far leg
        # so overlapping far-leg MediaPipe waggling NEVER poisons ST-GCN!
        near_is_right = (self.active_side == "RIGHT") if self.active_side is not None else (
            (landmarks[24].visibility + landmarks[26].visibility + landmarks[28].visibility)
            >= (landmarks[23].visibility + landmarks[25].visibility + landmarks[27].visibility)
        )
        for l_ntu, r_ntu, l_mp, r_mp in ((12, 16, 23, 24), (13, 17, 25, 26), (14, 18, 27, 28), (15, 19, 31, 32)):
            lv, rv = landmarks[l_mp].visibility, landmarks[r_mp].visibility
            if near_is_right and rv >= MIN_VISIBILITY:
                ntu[l_ntu, :2] = ntu[r_ntu, :2]
            elif (not near_is_right) and lv >= MIN_VISIBILITY:
                ntu[r_ntu, :2] = ntu[l_ntu, :2]

        ntu[0] = (ntu[12] + ntu[16]) * 0.5
        ntu[2] = (ntu[4] + ntu[8]) * 0.5
        ntu[1] = (ntu[0] + ntu[2]) * 0.5
        ntu[20] = ntu[2]
        return ntu

    def _prepare_stgcn_sequence(self, rep_frames):
        """Canonical 2D sagittal torso normalization (90th-pct torso scale, Z=0, arm+head-masked, mirror-invariant, clipped ±5.0) matching prepare_raw_video.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)

        sh_dx = float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
        toe_dx = float(np.mean(0.5 * (seq[:, 15, 0] + seq[:, 19, 0]) - 0.5 * (seq[:, 14, 0] + seq[:, 18, 0])))
        cue = sh_dx + 0.5 * toe_dx
        facing_sign = (1.0 if cue >= 0.0 else -1.0) if abs(cue) >= 0.015 else (1.0 if float(np.mean(seq[:, 3, 0] - seq[:, 2, 0])) >= 0.0 else -1.0)

        if facing_sign < 0.0:
            for l_i, r_i in LR_SWAP_PAIRS:
                tmp = seq[:, l_i, :].copy()
                seq[:, l_i, :] = seq[:, r_i, :]
                seq[:, r_i, :] = tmp

        torso_lens = np.linalg.norm(seq[:, 0, :2] - seq[:, 2, :2], axis=1)
        scale = max(float(np.percentile(torso_lens, 90)), 0.05)

        seq[:, GOOD_MORNING_MASKED_JOINTS, :] = 0.0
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
            print(f"[GOOD MORNING ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[GOOD MORNING ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_hinge(self, hip_angle, torso_tilt, landmarks, seed_pre_rep=True):
        p_h, p_t, p_sy, p_kn = self.prev_hip, self.prev_tilt, self.prev_sh_y, self.prev_knee
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_hip, self.prev_tilt, self.prev_sh_y, self.prev_knee = p_h, p_t, p_sy, p_kn
        self.state, self.rep_started = "HINGING", True
        self.min_hip = max(hip_angle, p_h) if p_h is not None else hip_angle
        self.max_tilt = min(torso_tilt, p_t) if p_t is not None else torso_tilt
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, hip=0.0, knee=0.0, depth=False):
        return {
            "exercise": "Good Morning",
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
        l_core = (
            landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.LEFT_HIP.value],
            landmarks[PL.LEFT_KNEE.value], landmarks[PL.LEFT_ANKLE.value],
        )
        r_core = (
            landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_HIP.value],
            landmarks[PL.RIGHT_KNEE.value], landmarks[PL.RIGHT_ANKLE.value],
        )
        l_sh, r_sh = l_core[0], r_core[0]
        l_vis_min, r_vis_min = min(p.visibility for p in l_core), min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: per-joint min visibility on sh/hip/kn/an
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_hip = self.prev_tilt = self.prev_sh_y = self.prev_knee = self.prev_setup_sh = self.prev_setup_hip = None
            self.cnt["hinge_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.target_hinge_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Stand all the way back up before stepping out of view!"
                    print(f"[GOOD MORNING REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | {ml_str} | min_hip={self.min_hip:.1f}°, max_tilt={self.max_tilt:.1f}°", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.standing_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = self.active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Step back: Show full side profile")

        self.out_of_view_frames = 0

        # Active-side lock with full continuity resets on side switch
        if not self.rep_started or self.active_side is None:
            new_side = "RIGHT" if sum(p.visibility for p in r_core) > sum(p.visibility for p in l_core) else "LEFT"
            if self.active_side is not None and new_side != self.active_side:
                self.prev_hip = self.prev_tilt = self.prev_sh_y = self.prev_knee = self.prev_setup_sh = self.prev_setup_hip = None
            self.active_side = new_side
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side = "LEFT"
            self.prev_hip = self.prev_tilt = self.prev_sh_y = self.prev_knee = self.prev_setup_sh = self.prev_setup_hip = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side = "RIGHT"
            self.prev_hip = self.prev_tilt = self.prev_sh_y = self.prev_knee = self.prev_setup_sh = self.prev_setup_hip = None

        ear, (sh, hip, kn, an) = (r_ear, r_core) if self.active_side == "RIGHT" else (l_ear, l_core)

        # Core sagittal Good Morning kinematics
        hip_angle = calculate_angle(sh, hip, kn)
        knee_angle = calculate_angle(hip, kn, an)
        spine_angle = calculate_angle(ear, sh, hip)
        ear_vis = ear.visibility >= EAR_VISIBILITY

        torso_len = max(math.hypot(sh.x - hip.x, sh.y - hip.y), 0.18)
        torso_tilt = math.degrees(math.atan2(abs(sh.x - hip.x), max(hip.y - sh.y, 1e-4)))
        thigh_tilt = math.degrees(math.atan2(abs(hip.x - kn.x), max(kn.y - hip.y, 0.04)))

        sh_span_ratio = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = sh_span_ratio < SETUP_MAX_SHOULDER_SPAN_RATIO
        is_side_active = sh_span_ratio < ACTIVE_MAX_SHOULDER_SPAN_RATIO

        ankle_in_frame = (0.0 <= an.y <= 1.05) and (0.0 <= kn.y <= 1.05)
        shin_len = max(math.hypot(kn.x - an.x, kn.y - an.y), 0.14)
        shin_drift = (abs(kn.x - an.x) / shin_len) if ankle_in_frame else 0.0
        shins_vertical_setup = shin_drift <= SETUP_MAX_SHIN_DRIFT

        confirmed_low_hip = max(hip_angle, self.prev_hip) if (self.rep_started and self.prev_hip is not None) else hip_angle
        confirmed_high_tilt = min(torso_tilt, self.prev_tilt) if (self.rep_started and self.prev_tilt is not None) else torso_tilt
        confirmed_low_knee = max(knee_angle, self.prev_knee) if (self.rep_started and self.prev_knee is not None) else knee_angle

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Stand Tall, Side View, Vertical Shins + Settled)
        # ---------------------------------------------------------
        is_standing_lockout = hip_angle >= REP_COMPLETE_HIP_ANGLE
        is_standing = (hip_angle >= SETUP_HIP_MIN_ANGLE) and (knee_angle >= SETUP_KNEE_MIN_ANGLE) and is_side_setup and shins_vertical_setup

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

        if is_standing:
            self.standing_frames = (self.standing_frames + 1) if (self.is_ready or settled) else max(0, self.standing_frames - 1)
            if not self.rep_started and (settled or self.baseline_knee is None):
                self.baseline_knee = _ema(self.baseline_knee, min(knee_angle, 170.0), 0.10)
            if self.standing_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.standing_frames = max(0, self.standing_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Turn sideways to camera (side view required)"
            elif not shins_vertical_setup:
                fb = "Keep shins vertical with a soft bend in your knees"
            elif hip_angle < SETUP_HIP_MIN_ANGLE:
                fb = "Stand tall sideways to begin"
            else:
                fb = "Hold steady standing tall sideways to begin..."
            return self._result("WAITING", 0, fb, hip_angle, knee_angle)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("HINGING", "PEAK_HINGE", "EXTENDING"):
            self.min_hip = min(self.min_hip, confirmed_low_hip)
            self.max_tilt = max(self.max_tilt, confirmed_high_tilt)
            self.min_knee = min(self.min_knee, confirmed_low_knee)
            if ear_vis:
                self.min_spine = min(self.min_spine, spine_angle)

            if self._step_debounce("profile", not is_side_active, DEBOUNCE_PROFILE):
                if self.is_side_view:
                    print(f"[GOOD MORNING FAULT] Lost side view: span={sh_span_ratio:.2f}", flush=True)
                self.is_side_view = False

            is_squatting = (confirmed_low_knee < SQUAT_CHEAT_MIN_KNEE_ANGLE) or (shin_drift > SQUAT_CHEAT_MAX_SHIN_DRIFT)
            if self._step_debounce("squat", is_squatting, DEBOUNCE_SQUAT):
                if self.not_squatting:
                    print(f"[GOOD MORNING FAULT] Squatting instead of hinging: knee={confirmed_low_knee:.1f}°, shin_drift={shin_drift:.2f}", flush=True)
                self.not_squatting = False

            if ear_vis:
                if self._step_debounce("m_spine", spine_angle < ADVISORY_SPINE_NECK_ANGLE, DEBOUNCE_DIAG):
                    self.mild_flags.add("spine_round")
                if self._step_debounce("x_spine", spine_angle < EXTREME_SPINE_ROUND_ANGLE, DEBOUNCE_EXTREME):
                    if "spine_round" not in self.extreme_flags:
                        print(f"[GOOD MORNING FAULT] Severe spinal/neck collapse: spine={spine_angle:.1f}°", flush=True)
                    self.extreme_flags.add("spine_round")

            if torso_tilt > 30.0:
                if self._step_debounce("m_lock", knee_angle > ADVISORY_STRAIGHT_KNEE_ANGLE or thigh_tilt < ADVISORY_MIN_THIGH_SLANT_DEG, DEBOUNCE_DIAG):
                    self.mild_flags.add("locked_knee")

            mild_kb = self.baseline_knee is not None and (self.baseline_knee - confirmed_low_knee) > ADVISORY_KNEE_FREEZE_DELTA
            if self._step_debounce("m_drift", mild_kb or shin_drift > ADVISORY_SHIN_DRIFT, DEBOUNCE_DIAG):
                self.mild_flags.add("knee_drift")

            if self.state == "HINGING" and self.prev_hip is not None and self.prev_sh_y is not None:
                drop_spd = self.prev_hip - hip_angle
                sh_drop = (sh.y - self.prev_sh_y) / torso_len
                if self._step_debounce("m_drop", drop_spd > ADVISORY_DROP_SPEED_MAX and sh_drop > ADVISORY_SH_DROP_MIN, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")
                if self._step_debounce("x_drop", drop_spd > EXTREME_DROP_SPEED_MAX and sh_drop > ADVISORY_SH_DROP_MIN, DEBOUNCE_DROP):
                    if "fast_drop" not in self.extreme_flags:
                        print(f"[GOOD MORNING FAULT] Fast torso drop: spd={drop_spd:.1f}°/f, sh_drop={sh_drop:.2f}", flush=True)
                    self.extreme_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (NO PING-PONG + CONTINUOUS TURNAROUND)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_standing:
                self.unlock_frames += 1
                self.cnt["rehinge"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "STANDING", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Unlock knees slightly and push hips back."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and is_side_active:
                    self.locked_bent_anchor = max(self.locked_bent_anchor, hip_angle)
                    if self._step_debounce("rehinge", (self.locked_bent_anchor - hip_angle) >= LOCKED_BENT_REHINGE_DELTA and hip_angle < HINGE_START_HIP_ANGLE, DEBOUNCE_LOCKED_REHINGE):
                        self.locked_bent_anchor = None
                        self._start_new_hinge(hip_angle, torso_tilt, landmarks, seed_pre_rep=False)
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, hip_angle, knee_angle)

        is_full_hinge = (confirmed_low_hip <= FULL_HINGE_MAX_HIP_ANGLE) or (confirmed_high_tilt >= MIN_PARALLEL_TORSO_TILT_DEG)

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "STANDING", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Soft bend in knees, brace core, and push hips back!"

        elif self.state == "STANDING":
            if not is_side_active:
                self.cnt["hinge_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.standing_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Stepped away. Stand tall sideways to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                if self._step_debounce("hinge_start", hip_angle < HINGE_START_HIP_ANGLE, DEBOUNCE_HINGE_START):
                    self._start_new_hinge(hip_angle, torso_tilt, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Push hips back, keep back flat..."

        elif self.state == "HINGING" and not started_this_frame:
            if is_full_hinge:
                self.target_hinge_reached, self.state, self.cnt["rev"] = True, "PEAK_HINGE", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Great hinge stretch! Drive hips forward to stand tall."
            elif self._step_debounce("rev", (hip_angle - self.min_hip) > EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP):
                if self.min_hip <= HALF_HINGE_THRESHOLD_ANGLE or self.max_tilt >= 38.0:
                    self.half_hinge_reached = True
                self.state, self.ext_base_hip = "EXTENDING", self.min_hip
                self.max_ext_hip = self.stall_peak_hip = hip_angle
                self.min_ext_sh_y = sh.y
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Incomplete hinge! Rising early..."
                print(f"[GOOD MORNING FAULT] Early reversal before target hinge: min_hip={self.min_hip:.1f}°, max_tilt={self.max_tilt:.1f}°", flush=True)

        elif self.state == "PEAK_HINGE" and hip_angle > EXTENDING_START_HIP_ANGLE and (hip_angle - self.min_hip) >= EXTENDING_MIN_RISE_DELTA:
            self.state, self.ext_base_hip = "EXTENDING", self.min_hip
            self.max_ext_hip = self.stall_peak_hip = hip_angle
            self.min_ext_sh_y = sh.y
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Drive through heels and squeeze glutes to stand tall"

        elif self.state == "EXTENDING":
            confirmed_high_hip = min(hip_angle, self.prev_hip) if self.prev_hip is not None else hip_angle
            self.max_ext_hip = max(self.max_ext_hip, confirmed_high_hip)
            self.min_ext_sh_y = min(self.min_ext_sh_y, sh.y)
            ascended_enough = (self.max_ext_hip - self.ext_base_hip) >= MIN_ASCENT_FOR_PARTIAL_REP

            if not self.target_hinge_reached and not ascended_enough and is_full_hinge:
                self.target_hinge_reached, self.half_hinge_reached, self.state = True, False, "PEAK_HINGE"
                self.stall_frames = self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Great hinge stretch! Drive hips forward to stand tall."
            else:
                clean_turn = self.max_ext_hip >= REP_COMPLETE_HIP_ANGLE and (self.max_ext_hip - hip_angle) >= TURNAROUND_DROP_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                sh_drop_peak = (sh.y - self.min_ext_sh_y) / torso_len
                rebound_cond = (
                    ascended_enough and PARTIAL_TOP_REBOUND_MIN_ANGLE <= self.max_ext_hip < REP_COMPLETE_HIP_ANGLE
                    and (self.max_ext_hip - hip_angle) > PARTIAL_TOP_REBOUND_DELTA
                    and (sh_drop_peak >= PARTIAL_TOP_REBOUND_DROP_MIN or (self.max_ext_hip - hip_angle) > PARTIAL_TOP_REBOUND_DELTA + 6.0)
                )
                if self._step_debounce("rebound", rebound_cond, DEBOUNCE_TOP_REBOUND):
                    self.full_lockout_top = False

                if ascended_enough and not is_standing_lockout and not clean_turn:
                    if hip_angle >= self.stall_peak_hip + EXTENDING_STALL_PROGRESS_DEG:
                        self.stall_peak_hip, self.stall_frames = hip_angle, 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= EXTENDING_STALL_FRAMES:
                            self.full_lockout_top = False
                else:
                    self.stall_frames, self.stall_peak_hip = 0, hip_angle

        if self.rep_started and not started_this_frame and self.state in ("HINGING", "PEAK_HINGE", "EXTENDING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("STANDING", "HINGING", "PEAK_HINGE", "EXTENDING"):
            self.prev_hip, self.prev_tilt, self.prev_sh_y, self.prev_knee = hip_angle, torso_tilt, sh.y, knee_angle
        else:
            self.prev_hip = self.prev_tilt = self.prev_sh_y = self.prev_knee = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_top = self._step_debounce("complete", self.rep_started and not started_this_frame and is_standing_lockout, DEBOUNCE_COMPLETE)
        turned_top = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_lockout_top) and self.cnt.get("rebound", 0) >= DEBOUNCE_TOP_REBOUND
        stalled = (not self.full_lockout_top) and self.stall_frames >= EXTENDING_STALL_FRAMES

        if self.rep_started and not started_this_frame and self.state in ("EXTENDING", "PEAK_HINGE", "HINGING") and (returned_top or turned_top or rebounded or stalled):
            if not self._is_real_attempt() and self.is_side_view and self.not_squatting and self.full_lockout_top:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                self.state = "STANDING"
                return self._result("STANDING", 100, self.current_feedback, hip_angle, knee_angle)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Stand sideways to the camera! Stand tall to reset."
            elif not self.not_squatting:
                reason = "Bad rep: Squatting detected! Keep shins vertical and hinge hips back."
            elif not self.target_hinge_reached and not self.full_lockout_top:
                reason = "Bad rep: Half rep and no full lockout! Hinge deeper and stand tall."
            elif not self.target_hinge_reached:
                reason = (
                    "Bad rep: Half rep! Hinge torso closer to parallel with the floor."
                    if (self.min_hip <= HALF_HINGE_THRESHOLD_ANGLE or self.half_hinge_reached)
                    else "Bad rep: Hinge was too shallow! Push hips further back."
                )
            elif not self.full_lockout_top:
                reason = "Bad rep: Stand all the way up and squeeze glutes to lock out!"
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged hinge breakdown or posture instability.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            lost_profile = not self.is_side_view
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[GOOD MORNING REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_hip={self.min_hip:.1f}°, max_tilt={self.max_tilt:.1f}°, min_knee={self.min_knee:.1f}°, min_spine={self.min_spine:.1f}°",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great Good Morning! Clean hip hinge and neutral spine.")
                print(
                    f"[GOOD MORNING REP #{rep_num} -> GOOD REP] {ml_str} | min_hip={self.min_hip:.1f}°, "
                    f"max_tilt={self.max_tilt:.1f}°, min_knee={self.min_knee:.1f}°",
                    flush=True,
                )

            # Never lock out continuous sets on form/ROM/squat faults; only lock if side view lost or bent-over stall
            self.pre_rep_buffer.clear()
            if lost_profile or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = hip_angle if (stalled and not lost_profile) else None
                self._reset_rep_tracking()
            elif (turned_top or (reason is not None and rebounded)) and is_side_active:
                self._start_new_hinge(hip_angle, torso_tilt, landmarks, seed_pre_rep=False)
                self.prev_hip, self.prev_tilt, self.prev_sh_y, self.prev_knee = hip_angle, torso_tilt, sh.y, knee_angle
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "STANDING", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "STANDING" else int(60 + max(0.0, min(1.0, (REP_COMPLETE_HIP_ANGLE - hip_angle) / 55.0)) * 40)
        if not self.is_side_view: score -= 35
        if not self.not_squatting: score -= 35
        if not self.full_lockout_top: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.target_hinge_reached and self.state == "EXTENDING": score -= 25

        return self._result(self.state, max(0, score), self.current_feedback, hip_angle, knee_angle, self.target_hinge_reached)
