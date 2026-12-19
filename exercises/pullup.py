import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Front/Back View, Overhead Bar Hang, Bent Knees & Cropped Hips Allowed)
SETUP_MIN_SHOULDER_SPAN_RATIO = 0.22
SETUP_MIN_ELBOW_ANGLE = 145.0
SETUP_WRIST_OVER_SH_RATIO = 0.14
SETUP_MAX_SETTLE_VELOCITY = 0.055
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 4
MIN_VISIBILITY = 0.35
HIP_VISIBILITY = 0.45
KNEE_DRIVE_VISIBILITY = 0.50
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_WRIST_SHIFT_RATIO = 0.26
REST_EXIT_FRAMES = 12
PRE_REP_FRAMES = 5

# 2. Form Diagnostics, Bad-Form Guards & Extreme Safety Nets
MAX_WRIST_DROP_DURING_REP = 0.30
JUMP_LAUNCH_RISE_SPEED = 0.14
JUMP_LAUNCH_MIN_ELBOW = 136.0
CHIN_CRANE_MAX_NOSE_GAP = 0.04
CHIN_CRANE_MIN_ELBOW = 112.0
KNEE_DRIVE_HIP_MARGIN = 0.12
ADVISORY_SWAY_RATIO = 0.24
EXTREME_SWAY_RATIO = 0.38
SAGITTAL_KIP_TORSO_FACTOR = 0.72
TORSO_TWIST_RATIO_FACTOR = 0.72
ADVISORY_SHOULDER_TILT_RATIO = 0.11
EXTREME_SHOULDER_TILT_RATIO = 0.17
ADVISORY_ELBOW_ASYM_DEG = 24.0
EXTREME_ELBOW_ASYM_DEG = 34.0
ADVISORY_TOP_SHRUG_NECK_RATIO = 0.08
EXTREME_TOP_SHRUG_NECK_RATIO = 0.03
ADVISORY_DROP_SPEED_MAX = 26.0
EXTREME_DROP_SPEED_MAX = 38.0
ADVISORY_SHOULDER_DROP_MIN = 0.05
EXTREME_SHOULDER_DROP_MIN = 0.09
ADVISORY_MIN_GRIP_RATIO = 0.60
ADVISORY_MAX_GRIP_RATIO = 2.25

# 3. Pull-Up ROM, Attempt Gate, Half-Rep, Rebound & Turnaround Thresholds
PULLING_START_ELBOW_ANGLE = 138.0
PULLING_START_SHOULDER_RISE = 0.26
DEBOUNCE_PULL_START = 3
MIN_VALID_REP_ELBOW_ANGLE = 124.0
MIN_VALID_REP_SHOULDER_RISE = 0.26
MIN_ATTEMPT_FRAMES = 6
MIN_SHOULDER_RISE_FOR_TOP = 0.16
NOSE_BAR_CLEARANCE_MARGIN = 0.04
MAX_TOP_ELBOW_ANGLE_WITH_NOSE = 108.0
TOP_ELBOW_FALLBACK_ANGLE = 78.0
LOWERING_START_OFFSET = 0.06
LOWERING_START_ELBOW_ANGLE = 98.0
EARLY_REVERSAL_DELTA = 12.0
REP_COMPLETE_ELBOW_ANGLE = 145.0
REP_COMPLETE_MIN_EACH_ELBOW = 130.0
DEBOUNCE_COMPLETE = 2
REP_COMPLETE_MIN_NOSE_GAP = 0.18
REP_COMPLETE_MAX_SHOULDER_RISE = 0.34
TURNAROUND_PULL_DELTA = 10.0
DEBOUNCE_TURNAROUND = 2
MIN_DESCENT_FOR_PARTIAL_REP = 22.0
PARTIAL_BOTTOM_REBOUND_MIN_ANGLE = 85.0
PARTIAL_BOTTOM_REBOUND_DELTA = 12.0
PARTIAL_BOTTOM_REBOUND_RISE_MIN = 0.05
DEBOUNCE_BOTTOM_REBOUND = 3
LOWERING_STALL_FRAMES = 22
LOWERING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_REPULL_DELTA = 14.0
DEBOUNCE_LOCKED_REPULL = 3

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_FRONT = 4
DEBOUNCE_HAND_ANCHOR = 4
DEBOUNCE_KIP = 4
DEBOUNCE_DIAG = 4
DEBOUNCE_EXTREME = 4
DEBOUNCE_GRIP = 5
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 3

ML_FAULT_CONFIDENCE_THRESHOLD = 0.65
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
PULLUP_MASKED_JOINTS = (0, 1, 12, 13, 14, 15, 16, 17, 18, 19)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("asymmetry", "Bad rep: AI flagged uneven chicken-wing pull! Pull evenly with both arms."),
    ("sway", "Bad rep: AI flagged kipping or swinging! Tighten your core for a strict pull."),
    ("shrug", "Bad rep: AI flagged shrugged shoulders at top! Pull shoulders down away from ears."),
)
EXTREME_SAFETY = (
    ("sway", "Bad rep: Excessive swinging or twisting! Tighten your core for a strict pull."),
    ("asymmetry", "Bad rep: Uneven chicken-wing pull! Pull smoothly with both arms together."),
    ("shrug", "Bad rep: Shoulders bunched into ears at top! Depress shoulder blades as you pull."),
    ("fast_drop", "Bad rep: Dropped too fast into dead hang! Control the lowering phase."),
)
GOOD_REMINDERS = (
    ("sway", "Good rep! Reminder: Brace your core tightly to minimize slight body sway."),
    ("asymmetry", "Good rep! Reminder: Focus on pulling evenly with both arms."),
    ("shrug", "Good rep! Reminder: Pull shoulders down away from your ears at the top."),
    ("fast_drop", "Good rep! Reminder: Lower yourself slightly slower back into the hang."),
    ("narrow_grip", "Good rep! Reminder: Try a slightly wider shoulder-width grip."),
    ("wide_grip", "Good rep! Reminder: Bring grip slightly closer to shoulder width."),
)


def _ema(prev, val, alpha=0.10):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class PullupTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.locked_bent_anchor = None
        self.setup_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Face camera, grab the bar overhead, and hang with arms straight"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_pullup.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[PULLUP ST-GCN] Loaded {model_path} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[PULLUP ST-GCN] Failed to load {model_path}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[PULLUP ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.baseline_bar_y = self.baseline_shoulder_y = self.baseline_span_ratio = self.baseline_torso_to_sh = None
        self.prev_setup_bar_y = self.prev_setup_sh_y = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.depth_reached = self.chin_craned = False
        self.full_extension_bottom = self.is_front_view = self.hands_anchored = True
        self.no_jump_assist = self.no_knee_kipping = self.ml_ok = True
        self.min_elbow = 180.0
        self.min_nose_gap = 1.0
        self.max_sway = self.max_elbow_diff = self.max_sh_rise = self.max_low_elbow = self.stall_peak_elbow = 0.0
        self.min_low_sh_rise = 1.0
        self.stall_frames = 0
        self.prev_elbow = self.prev_sh_y = self.prev_nose_gap = None
        self.mild_flags = set()
        self.extreme_flags = set()
        self.cnt = {}
        self.frame_buffer = []

    def _step_debounce(self, key, cond, limit):
        val = (self.cnt.get(key, 0) + 1) if cond else max(0, self.cnt.get(key, 0) - 1)
        self.cnt[key] = val
        return val >= limit

    def _is_real_attempt(self):
        if self.depth_reached:
            return True
        return (
            (self.min_elbow <= MIN_VALID_REP_ELBOW_ANGLE or self.max_sh_rise >= MIN_VALID_REP_SHOULDER_RISE)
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
        """Aspect-ratio-invariant 2D front-view upper-body normalization (X/p90_sh_w, Y/p90_arm_y, Z=0, mirror-invariant, clipped ±5.0) matching prepare_raw_video.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)

        front_sign = 1.0 if float(np.mean(seq[:, 4, 0] - seq[:, 8, 0])) >= 0.0 else -1.0
        if front_sign < 0.0:
            for l_i, r_i in LR_SWAP_PAIRS:
                tmp = seq[:, l_i, :].copy()
                seq[:, l_i, :] = seq[:, r_i, :]
                seq[:, r_i, :] = tmp

        scale_x = max(float(np.percentile(np.abs(seq[:, 4, 0] - seq[:, 8, 0]), 90)), 0.05)
        arm_vert = 0.5 * (
            np.abs(seq[:, 4, 1] - seq[:, 5, 1]) + np.abs(seq[:, 5, 1] - seq[:, 6, 1])
            + np.abs(seq[:, 8, 1] - seq[:, 9, 1]) + np.abs(seq[:, 9, 1] - seq[:, 10, 1])
        )
        scale_y = max(float(np.percentile(arm_vert, 90)), 0.05)

        seq[:, PULLUP_MASKED_JOINTS, :] = 0.0
        norm_seq = np.zeros_like(seq, dtype=np.float32)
        for i in range(SEQUENCE_LENGTH):
            frame = seq[i]
            center_xy = frame[2, :2].copy()
            for j in range(25):
                if np.any(frame[j] != 0.0):
                    norm_seq[i, j, 0] = np.clip(front_sign * (frame[j, 0] - center_xy[0]) / scale_x, -5.0, 5.0)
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
            print(f"[PULLUP ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[PULLUP ST-GCN] Inference error: {exc}", flush=True)
            return None, None

    def _start_new_pull(self, avg_elbow, nose_gap, sway, el_diff, sh_rise, landmarks, seed_pre_rep=True):
        p_el, p_sy, p_ng = self.prev_elbow, self.prev_sh_y, self.prev_nose_gap
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_elbow, self.prev_sh_y, self.prev_nose_gap = p_el, p_sy, p_ng
        self.state, self.rep_started = "PULLING", True
        self.min_elbow = max(avg_elbow, p_el) if p_el is not None else avg_elbow
        self.min_nose_gap = nose_gap
        self.max_sway, self.max_elbow_diff, self.max_sh_rise = sway, el_diff, max(0.0, sh_rise)
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, elbow=0.0, sway=0.0, nose_gap=0.0):
        return {
            "exercise": "Pullup",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "elbow_angle": round(elbow, 1),
            "torso_sway": round(sway, 2),
            "nose_bar_gap": round(nose_gap, 2),
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        PL = self.mp_pose.PoseLandmark
        nose = landmarks[PL.NOSE.value]
        l_ear, r_ear = landmarks[PL.LEFT_EAR.value], landmarks[PL.RIGHT_EAR.value]
        l_sh, r_sh = landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.RIGHT_SHOULDER.value]
        l_el, r_el = landmarks[PL.LEFT_ELBOW.value], landmarks[PL.RIGHT_ELBOW.value]
        l_wr, r_wr = landmarks[PL.LEFT_WRIST.value], landmarks[PL.RIGHT_WRIST.value]
        l_hip, r_hip = landmarks[PL.LEFT_HIP.value], landmarks[PL.RIGHT_HIP.value]
        l_kn, r_kn = landmarks[PL.LEFT_KNEE.value], landmarks[PL.RIGHT_KNEE.value]

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: only upper-body pull joints required (hips & knees optional for doorway bars)
        vis_core = (l_sh.visibility, r_sh.visibility, l_el.visibility, r_el.visibility, l_wr.visibility, r_wr.visibility)
        if min(vis_core) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow = self.prev_sh_y = self.prev_nose_gap = self.prev_setup_bar_y = self.prev_setup_sh_y = None
            self.cnt["pull_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_front_view or self.depth_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Finish lowering into a full hang before stepping off!"
                    print(f"[PULLUP REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | {ml_str} | min_elbow={self.min_elbow:.1f}°, min_nose_gap={self.min_nose_gap:.2f}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.setup_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Step back: Arms and shoulders must be visible")

        self.out_of_view_frames = 0

        # Bilateral Upper-Body Kinematics
        l_elbow_ang = calculate_angle(l_sh, l_el, l_wr)
        r_elbow_ang = calculate_angle(r_sh, r_el, r_wr)
        avg_elbow = 0.5 * (l_elbow_ang + r_elbow_ang)
        elbow_diff = abs(l_elbow_ang - r_elbow_ang)

        mid_sh_x, mid_sh_y = 0.5 * (l_sh.x + r_sh.x), 0.5 * (l_sh.y + r_sh.y)
        mid_hip_x, mid_hip_y = 0.5 * (l_hip.x + r_hip.x), 0.5 * (l_hip.y + r_hip.y)
        hips_vis = min(l_hip.visibility, r_hip.visibility) >= HIP_VISIBILITY and 0.0 <= l_hip.y <= 1.05 and 0.0 <= r_hip.y <= 1.05

        avg_upper_arm = max(0.5 * (math.hypot(l_sh.x - l_el.x, l_sh.y - l_el.y) + math.hypot(r_sh.x - r_el.x, r_sh.y - r_el.y)), 0.08)
        raw_torso_h = abs(mid_sh_y - mid_hip_y) if hips_vis else (avg_upper_arm * 1.65)
        torso_h = max(raw_torso_h, 0.18)

        raw_sh_span = abs(l_sh.x - r_sh.x)
        sh_span_ratio = raw_sh_span / torso_h
        is_front = sh_span_ratio >= SETUP_MIN_SHOULDER_SPAN_RATIO
        sh_width = max(raw_sh_span, 0.10)
        torso_to_sh = (raw_torso_h / sh_width) if hips_vis else None

        # Bar height & head clearance proxy (ear fallback if bar occludes nose at TOP)
        bar_y = 0.5 * (l_wr.y + r_wr.y)
        hands_overhead = ((mid_sh_y - bar_y) / torso_h) >= SETUP_WRIST_OVER_SH_RATIO
        ears_vis = min(l_ear.visibility, r_ear.visibility) >= MIN_VISIBILITY
        mid_ear_y = 0.5 * (l_ear.y + r_ear.y)
        if nose.visibility >= MIN_VISIBILITY:
            head_y, head_vis = nose.y, True
        elif ears_vis:
            head_y, head_vis = mid_ear_y, True
        else:
            head_y, head_vis = mid_sh_y, False

        nose_gap = (head_y - bar_y) / torso_h
        wrist_drop = ((bar_y - self.baseline_bar_y) / torso_h) if self.baseline_bar_y is not None else 0.0
        sh_rise = ((self.baseline_shoulder_y - mid_sh_y) / torso_h) if self.baseline_shoulder_y is not None else 0.0

        sway_ratio = (abs(mid_sh_x - mid_hip_x) / sh_width) if hips_vis else 0.0
        sh_tilt = abs(l_sh.y - r_sh.y) / torso_h
        grip_ratio = abs(l_wr.x - r_wr.x) / sh_width
        neck_ratio = ((mid_sh_y - mid_ear_y) / torso_h) if ears_vis else None
        knees_vis = hips_vis and min(l_kn.visibility, r_kn.visibility) >= KNEE_DRIVE_VISIBILITY
        knee_hip_gap = ((min(l_kn.y, r_kn.y) - mid_hip_y) / torso_h) if knees_vis else 1.0

        # 2-frame confirmed values prevent 1-frame MediaPipe jitter from granting free chin clearance
        confirmed_low_elbow = max(avg_elbow, self.prev_elbow) if (self.rep_started and self.prev_elbow is not None) else avg_elbow
        confirmed_low_nose = max(nose_gap, self.prev_nose_gap) if (self.rep_started and self.prev_nose_gap is not None) else nose_gap

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Front View + Overhead Dead Hang + Settled)
        # ---------------------------------------------------------
        if self.prev_setup_bar_y is not None and self.prev_setup_sh_y is not None:
            bar_vel = abs(bar_y - self.prev_setup_bar_y) / torso_h
            sh_vel = abs(mid_sh_y - self.prev_setup_sh_y) / torso_h
            settled = bar_vel <= SETUP_MAX_SETTLE_VELOCITY and sh_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_bar_y, self.prev_setup_sh_y = bar_y, mid_sh_y

        is_resting_setup = is_front and hands_overhead and avg_elbow >= SETUP_MIN_ELBOW_ANGLE
        if is_resting_setup:
            self.setup_frames = (self.setup_frames + 1) if (self.is_ready or settled) else max(0, self.setup_frames - 1)
            if not self.rep_started:
                if self.baseline_bar_y is None or (self.state in ("WAITING", "LOCKED_FAULT") and settled):
                    self.baseline_bar_y = _ema(self.baseline_bar_y, bar_y, 0.12)
                    self.baseline_shoulder_y = _ema(self.baseline_shoulder_y, mid_sh_y, 0.12)
                elif abs(wrist_drop) < 0.12 and settled:
                    self.baseline_bar_y = _ema(self.baseline_bar_y, bar_y, 0.05)
                    self.baseline_shoulder_y = _ema(self.baseline_shoulder_y, mid_sh_y, 0.05)
                if settled or self.baseline_span_ratio is None:
                    self.baseline_span_ratio = _ema(self.baseline_span_ratio, sh_span_ratio, 0.10)
                if torso_to_sh is not None and (settled or self.baseline_torso_to_sh is None):
                    self.baseline_torso_to_sh = _ema(self.baseline_torso_to_sh, torso_to_sh, 0.10)
            if self.setup_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.setup_frames = max(0, self.setup_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_front:
                fb = "Face the camera directly (front view required)"
            elif not hands_overhead:
                fb = "Grab the bar overhead to begin"
            elif avg_elbow < SETUP_MIN_ELBOW_ANGLE:
                fb = "Lower into a controlled dead hang with arms straight to start"
            else:
                fb = "Hold steady dead hang to start..."
            return self._result("WAITING", 0, fb, avg_elbow, sway_ratio, nose_gap)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("PULLING", "TOP", "LOWERING"):
            self.min_elbow = min(self.min_elbow, confirmed_low_elbow)
            self.min_nose_gap = min(self.min_nose_gap, confirmed_low_nose)
            self.max_sway = max(self.max_sway, sway_ratio)
            self.max_elbow_diff = max(self.max_elbow_diff, elbow_diff)
            self.max_sh_rise = max(self.max_sh_rise, sh_rise)

            if self._step_debounce("front", not is_front, DEBOUNCE_FRONT):
                if self.is_front_view:
                    print(f"[PULLUP FAULT] Lost front view: ratio={sh_span_ratio:.2f}", flush=True)
                self.is_front_view = False

            # A. Hands Anchored on Bar (rejects air-pulldowns & letting go early mid-rep; chest-to-bar safe!)
            if self._step_debounce("hand_drop", wrist_drop > MAX_WRIST_DROP_DURING_REP, DEBOUNCE_HAND_ANCHOR):
                if self.hands_anchored:
                    print(f"[PULLUP FAULT] Wrists dropped off bar line: drop={wrist_drop:.2f}", flush=True)
                self.hands_anchored = False

            hands_left_bar = (not hands_overhead) and (wrist_drop > MAX_WRIST_DROP_DURING_REP)
            if self._step_debounce("off_bar", hands_left_bar, DEBOUNCE_HAND_ANCHOR):
                if self.hands_anchored:
                    print(f"[PULLUP FAULT] Hands left bar before completing hang: drop={wrist_drop:.2f}", flush=True)
                self.hands_anchored = False

            # B. Jump-Assisted Launch / Kick-Off Cheat (explosive upward body launch while arms still straight)
            if self.state == "PULLING" and self.prev_sh_y is not None and len(self.frame_buffer) <= 10:
                sh_rise_spd = (self.prev_sh_y - mid_sh_y) / torso_h
                if self._step_debounce("jump", sh_rise_spd > JUMP_LAUNCH_RISE_SPEED and avg_elbow > JUMP_LAUNCH_MIN_ELBOW, 2):
                    if self.no_jump_assist:
                        print(f"[PULLUP FAULT] Jump-assisted launch: rise_spd={sh_rise_spd:.2f}, elbow={avg_elbow:.1f}°", flush=True)
                    self.no_jump_assist = False

            # C. Chin-Craning / Neck-Poking Cheat (head reaches bar while elbows still wide or shoulders barely rose)
            if head_vis and nose_gap <= CHIN_CRANE_MAX_NOSE_GAP and (avg_elbow > CHIN_CRANE_MIN_ELBOW or sh_rise < MIN_SHOULDER_RISE_FOR_TOP):
                if self._step_debounce("crane", True, 3):
                    self.chin_craned = True
            else:
                self._step_debounce("crane", False, 3)

            # D. Knee-Drive Kipping (allows static 90°-bent knees on home bar; only flags knees kicking up to hip height!)
            if self._step_debounce("knee_kip", knees_vis and knee_hip_gap <= KNEE_DRIVE_HIP_MARGIN and self.state in ("PULLING", "TOP"), DEBOUNCE_KIP):
                if self.no_knee_kipping:
                    print(f"[PULLUP FAULT] Knee-drive kipping: knee_hip_gap={knee_hip_gap:.2f}", flush=True)
                self.no_knee_kipping = False

            # E. Lateral Sway, Sagittal Swing & Mid-Pull Torso Twist
            if self._step_debounce("m_sway", sway_ratio > ADVISORY_SWAY_RATIO, DEBOUNCE_DIAG):
                self.mild_flags.add("sway")
            sagittal_kip = (
                torso_to_sh is not None and self.baseline_torso_to_sh is not None
                and torso_to_sh < (self.baseline_torso_to_sh * SAGITTAL_KIP_TORSO_FACTOR)
                and self.state in ("PULLING", "TOP")
            )
            torso_twist = self.baseline_span_ratio is not None and sh_span_ratio < (self.baseline_span_ratio * TORSO_TWIST_RATIO_FACTOR)
            if self._step_debounce("x_sway", sway_ratio > EXTREME_SWAY_RATIO or sagittal_kip or torso_twist, DEBOUNCE_KIP):
                if "sway" not in self.extreme_flags:
                    print(f"[PULLUP FAULT] Kipping/swinging/twisting: sway={sway_ratio:.2f}, sag_kip={sagittal_kip}, twist={torso_twist}", flush=True)
                self.extreme_flags.add("sway")

            # F. Uneven / Chicken-Wing Pull (Advisory + Extreme)
            if self.state in ("PULLING", "TOP"):
                if self._step_debounce("m_asym", sh_tilt > ADVISORY_SHOULDER_TILT_RATIO or elbow_diff > ADVISORY_ELBOW_ASYM_DEG, DEBOUNCE_DIAG):
                    self.mild_flags.add("asymmetry")
                if self._step_debounce("x_asym", sh_tilt > EXTREME_SHOULDER_TILT_RATIO or elbow_diff > EXTREME_ELBOW_ASYM_DEG, DEBOUNCE_EXTREME):
                    if "asymmetry" not in self.extreme_flags:
                        print(f"[PULLUP FAULT] Uneven chicken-wing pull: tilt={sh_tilt:.2f}, elbow_diff={elbow_diff:.1f}°", flush=True)
                    self.extreme_flags.add("asymmetry")

            # G. Top Shoulder Shrug (Advisory + Extreme ear bunching)
            if self.state == "TOP" and neck_ratio is not None:
                if self._step_debounce("m_shrug", neck_ratio < ADVISORY_TOP_SHRUG_NECK_RATIO, 3):
                    self.mild_flags.add("shrug")
                if self._step_debounce("x_shrug", neck_ratio < EXTREME_TOP_SHRUG_NECK_RATIO, 4):
                    if "shrug" not in self.extreme_flags:
                        print(f"[PULLUP FAULT] Severe shoulder shrug at top: neck_ratio={neck_ratio:.2f}", flush=True)
                    self.extreme_flags.add("shrug")

            # H. Grip Width Advisories
            if self._step_debounce("narrow", grip_ratio < ADVISORY_MIN_GRIP_RATIO, DEBOUNCE_GRIP):
                self.mild_flags.add("narrow_grip")
            if self._step_debounce("wide", grip_ratio > ADVISORY_MAX_GRIP_RATIO, DEBOUNCE_GRIP):
                self.mild_flags.add("wide_grip")

            # I. Eccentric Drop Speed (Advisory + Extreme slam drop)
            if self.state == "LOWERING" and self.prev_elbow is not None and self.prev_sh_y is not None:
                drop_spd = avg_elbow - self.prev_elbow
                sh_drop_spd = (mid_sh_y - self.prev_sh_y) / torso_h
                if self._step_debounce("m_drop", drop_spd > ADVISORY_DROP_SPEED_MAX and sh_drop_spd > ADVISORY_SHOULDER_DROP_MIN, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")
                if self._step_debounce("x_drop", drop_spd > EXTREME_DROP_SPEED_MAX and sh_drop_spd > EXTREME_SHOULDER_DROP_MIN, DEBOUNCE_DROP):
                    if "fast_drop" not in self.extreme_flags:
                        print(f"[PULLUP FAULT] Uncontrolled drop slam: elbow={drop_spd:.1f}°/f, sh_drop={sh_drop_spd:.2f}", flush=True)
                    self.extreme_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (NO PING-PONG + CONTINUOUS TURNAROUND)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_resting_setup:
                self.unlock_frames += 1
                self.cnt["repull"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "RESTING", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Pull straight up with control."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and hands_overhead and wrist_drop <= MAX_WRIST_DROP_DURING_REP:
                    self.locked_bent_anchor = max(self.locked_bent_anchor, avg_elbow)
                    if self._step_debounce("repull", (self.locked_bent_anchor - avg_elbow) >= LOCKED_BENT_REPULL_DELTA and avg_elbow < PULLING_START_ELBOW_ANGLE, DEBOUNCE_LOCKED_REPULL):
                        self.locked_bent_anchor = None
                        self._start_new_pull(avg_elbow, nose_gap, sway_ratio, elbow_diff, sh_rise, landmarks, seed_pre_rep=False)
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, avg_elbow, sway_ratio, nose_gap)

        top_clearance = (
            sh_rise >= MIN_SHOULDER_RISE_FOR_TOP
            and (
                (head_vis and confirmed_low_nose <= NOSE_BAR_CLEARANCE_MARGIN and confirmed_low_elbow <= MAX_TOP_ELBOW_ANGLE_WITH_NOSE)
                or (confirmed_low_elbow <= TOP_ELBOW_FALLBACK_ANGLE)
            )
        )

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "RESTING", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Pull up smoothly until your chin clears the bar!"

        elif self.state == "RESTING":
            if not hands_overhead or abs(wrist_drop) > REST_EXIT_WRIST_SHIFT_RATIO:
                self.cnt["pull_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.setup_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Stepped off bar. Grab the bar overhead and hang to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                pull_cond = (
                    (avg_elbow < PULLING_START_ELBOW_ANGLE or (sh_rise >= PULLING_START_SHOULDER_RISE and avg_elbow < 152.0))
                    and wrist_drop <= MAX_WRIST_DROP_DURING_REP
                )
                if self._step_debounce("pull_start", pull_cond, DEBOUNCE_PULL_START):
                    self._start_new_pull(avg_elbow, nose_gap, sway_ratio, elbow_diff, sh_rise, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Pull with your back, keep your core steady..."

        elif self.state == "PULLING" and not started_this_frame:
            if top_clearance:
                self.depth_reached, self.state, self.cnt["rev"] = True, "TOP", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Chin cleared! Lower yourself slowly."
            elif self._step_debounce("rev", (avg_elbow - self.min_elbow) > EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP):
                self.state = "LOWERING"
                self.max_low_elbow = self.stall_peak_elbow = avg_elbow
                self.min_low_sh_rise = sh_rise
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Half rep: Lowering before clearing the bar..."
                print(f"[PULLUP FAULT] Early reversal: min_elbow={self.min_elbow:.1f}°, min_nose_gap={self.min_nose_gap:.2f}", flush=True)

        elif self.state == "TOP" and ((head_vis and nose_gap > LOWERING_START_OFFSET) or avg_elbow > LOWERING_START_ELBOW_ANGLE):
            self.state = "LOWERING"
            self.max_low_elbow = self.stall_peak_elbow = avg_elbow
            self.min_low_sh_rise = sh_rise
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Control the descent back to a hang..."

        elif self.state == "LOWERING":
            confirmed_high_elbow = min(avg_elbow, self.prev_elbow) if self.prev_elbow is not None else avg_elbow
            self.max_low_elbow = max(self.max_low_elbow, confirmed_high_elbow)
            self.min_low_sh_rise = min(self.min_low_sh_rise, sh_rise)
            descended_enough = (self.max_low_elbow - self.min_elbow) >= MIN_DESCENT_FOR_PARTIAL_REP

            if not self.depth_reached and not descended_enough and top_clearance:
                self.depth_reached, self.state = True, "TOP"
                self.stall_frames = self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Chin cleared! Lower yourself slowly."
            else:
                clean_turn = self.max_low_elbow >= REP_COMPLETE_ELBOW_ANGLE and (self.max_low_elbow - avg_elbow) >= TURNAROUND_PULL_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                rebound_cond = (
                    descended_enough and PARTIAL_BOTTOM_REBOUND_MIN_ANGLE <= self.max_low_elbow < REP_COMPLETE_ELBOW_ANGLE
                    and (self.max_low_elbow - avg_elbow) > PARTIAL_BOTTOM_REBOUND_DELTA
                    and ((sh_rise - self.min_low_sh_rise) >= PARTIAL_BOTTOM_REBOUND_RISE_MIN or (self.max_low_elbow - avg_elbow) > PARTIAL_BOTTOM_REBOUND_DELTA + 6.0)
                )
                if self._step_debounce("rebound", rebound_cond, DEBOUNCE_BOTTOM_REBOUND):
                    self.full_extension_bottom = False

                if descended_enough and avg_elbow < REP_COMPLETE_ELBOW_ANGLE and not clean_turn:
                    if avg_elbow >= self.stall_peak_elbow + LOWERING_STALL_PROGRESS_DEG:
                        self.stall_peak_elbow, self.stall_frames = avg_elbow, 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= LOWERING_STALL_FRAMES:
                            self.full_extension_bottom = False
                else:
                    self.stall_frames, self.stall_peak_elbow = 0, avg_elbow

        if self.rep_started and not started_this_frame and self.state in ("PULLING", "TOP", "LOWERING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("RESTING", "PULLING", "TOP", "LOWERING"):
            self.prev_elbow, self.prev_sh_y, self.prev_nose_gap = avg_elbow, mid_sh_y, nose_gap
        else:
            self.prev_elbow = self.prev_sh_y = self.prev_nose_gap = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        bottom_pos_ok = (head_vis and nose_gap >= REP_COMPLETE_MIN_NOSE_GAP) or (not head_vis and sh_rise <= REP_COMPLETE_MAX_SHOULDER_RISE)
        in_hang_bottom = hands_overhead and avg_elbow >= REP_COMPLETE_ELBOW_ANGLE and min(l_elbow_ang, r_elbow_ang) >= REP_COMPLETE_MIN_EACH_ELBOW and bottom_pos_ok

        returned_hang = self._step_debounce("complete", self.rep_started and not started_this_frame and in_hang_bottom, DEBOUNCE_COMPLETE)
        turned_hang = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        dropped_bar = self.cnt.get("off_bar", 0) >= DEBOUNCE_HAND_ANCHOR
        rebounded = (not self.full_extension_bottom) and self.cnt.get("rebound", 0) >= DEBOUNCE_BOTTOM_REBOUND
        stalled = (not self.full_extension_bottom) and self.stall_frames >= LOWERING_STALL_FRAMES

        if self.rep_started and not started_this_frame and self.state in ("LOWERING", "TOP", "PULLING") and (returned_hang or turned_hang or dropped_bar or rebounded or stalled):
            if not self._is_real_attempt() and self.is_front_view and self.hands_anchored and self.full_extension_bottom:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                self.state = "RESTING" if hands_overhead else "WAITING"
                if self.state == "WAITING":
                    self.is_ready, self.setup_frames = False, 0
                    self._clear_baselines()
                return self._result(self.state, 100 if self.state == "RESTING" else 0, self.current_feedback, avg_elbow, sway_ratio, nose_gap)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_front_view:
                reason = "Bad rep: Face the camera directly! Hang to reset."
            elif not self.hands_anchored:
                reason = "Bad rep: Keep hands on the bar until you finish lowering to a hang!"
            elif not self.no_jump_assist:
                reason = "Bad rep: Do not jump into the pull! Start cleanly from a dead hang."
            elif not self.no_knee_kipping:
                reason = "Bad rep: Do not kick or drive your knees up! Strict pull."
            elif not self.depth_reached and self.chin_craned:
                reason = "Bad rep: Do not crane your neck! Pull your chest and shoulders higher."
            elif not self.depth_reached and not self.full_extension_bottom:
                reason = "Bad rep: Half rep and no full stretch! Pull higher and extend fully."
            elif not self.depth_reached:
                reason = "Bad rep: Half rep! Pull higher so your chin clears the bar."
            elif not self.full_extension_bottom:
                reason = "Bad rep: Extend your arms all the way down into a full stretch!"
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged unstable pull-up mechanics.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            lost_setup = (not self.is_front_view) or (not self.hands_anchored)
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[PULLUP REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_elbow={self.min_elbow:.1f}°, min_nose_gap={self.min_nose_gap:.2f}, "
                    f"max_sway={self.max_sway:.2f}, max_el_diff={self.max_elbow_diff:.1f}°, rise={self.max_sh_rise:.2f}",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great Pull-up! Strong height and controlled hang.")
                print(
                    f"[PULLUP REP #{rep_num} -> GOOD REP] {ml_str} | min_elbow={self.min_elbow:.1f}°, "
                    f"min_nose_gap={self.min_nose_gap:.2f}, max_sway={self.max_sway:.2f}, rise={self.max_sh_rise:.2f}",
                    flush=True,
                )

            # Never lock out continuous sets on form/ROM faults; only lock if front view/bar grip was lost or mid-air stall
            self.pre_rep_buffer.clear()
            if lost_setup or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = avg_elbow if (stalled and not lost_setup) else None
                self._reset_rep_tracking()
            elif (turned_hang or (reason is not None and rebounded)) and hands_overhead and is_front:
                self._start_new_pull(avg_elbow, nose_gap, sway_ratio, elbow_diff, sh_rise, landmarks, seed_pre_rep=False)
                self.prev_elbow, self.prev_sh_y, self.prev_nose_gap = avg_elbow, mid_sh_y, nose_gap
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "RESTING", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "RESTING" else int(60 + max(0.0, min(1.0, (REP_COMPLETE_ELBOW_ANGLE - avg_elbow) / 70.0)) * 40)
        if not self.is_front_view: score -= 35
        if not self.hands_anchored: score -= 35
        if not self.no_jump_assist: score -= 30
        if not self.no_knee_kipping: score -= 30
        if not self.full_extension_bottom: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.depth_reached and self.state == "LOWERING": score -= 30

        return self._result(self.state, max(0, score), self.current_feedback, avg_elbow, sway_ratio, nose_gap)
