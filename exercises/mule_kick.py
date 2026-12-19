import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Side View, Quadruped/Bear-Crouch Base + Settled)
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.40
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.52
SETUP_MAX_TORSO_DROP_RATIO = 0.65
SETUP_MAX_HIP_ANGLE = 122.0
SETUP_MIN_SUPPORT_ARM_ANGLE = 135.0
SETUP_MAX_WRIST_SHOULDER_DRIFT = 0.35
SETUP_MAX_SETTLE_VELOCITY = 0.045
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 6
LANDING_COOLDOWN_FRAMES = 5
MIN_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 12
PRE_REP_FRAMES = 4

# 2. Bilateral Two-Foot Lift & ROM Thresholds
MIN_FOOT_LIFT_RATIO = 0.14
DEBOUNCE_KICK_START = 2
MIN_VALID_SINGLE_LIFT = 0.18
MIN_ATTEMPT_FRAMES = 5
FULL_KICK_LIFT_RATIO = 0.38
HIP_HEIGHT_LIFT_FLOOR = 0.26
HALF_KICK_LIFT_RATIO = 0.22
MAX_BILATERAL_ANKLE_SPLIT = 0.28
MAX_BILATERAL_KNEE_SPLIT = 0.28
EARLY_REVERSAL_RATIO_DELTA = 0.08
RETURNING_START_RATIO_DROP = 0.10
REP_COMPLETE_LIFT_RATIO = 0.10
DEBOUNCE_COMPLETE = 2
MAX_WRIST_LIFT_FOR_KICK = 0.28

# 3. Form Diagnostics & Extreme Safety Nets
MIN_KICK_KNEE_BEND_ANGLE = 45.0
MAX_KICK_KNEE_BEND_ANGLE = 145.0
EXTREME_STRAIGHT_LEG_ANGLE = 164.0
ADVISORY_SUPPORT_ARM_ANGLE = 123.0
EXTREME_ARM_BUCKLE_ANGLE = 100.0
ADVISORY_SPINE_COLLAPSE_RATIO = 0.25
EXTREME_SPINE_COLLAPSE_RATIO = 0.45

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 3
DEBOUNCE_SINGLE_FOOT = 3
DEBOUNCE_DIAG = 2
DEBOUNCE_EXTREME = 2
DEBOUNCE_HALF_REP = 3

ML_FAULT_CONFIDENCE_THRESHOLD = 0.72
MIN_STGCN_REP_FRAMES = 4
SEQUENCE_LENGTH = 30
MULE_KICK_MASKED_JOINTS = (15, 19)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("spine", "Bad rep: AI flagged hip/spine collapse! Brace your core tight."),
    ("arms", "Bad rep: AI flagged support arms buckling! Keep arms locked straight."),
    ("knee_bend", "Bad rep: AI flagged legs straightening! Keep knees bent driving heels up."),
)
EXTREME_SAFETY = (
    ("arms", "Bad rep: Support arms collapsed! Keep arms straight under your shoulders."),
    ("spine", "Bad rep: Severe hip/spine collapse! Brace your core and stay off the floor."),
    ("knee_bend", "Bad rep: Legs locked straight into a pike! Keep knees bent during the kick."),
)
GOOD_REMINDERS = (
    ("spine", "Good rep! Reminder: Brace your core tightly to avoid hip sag."),
    ("arms", "Good rep! Reminder: Keep your support arms locked straight under shoulders."),
    ("knee_bend", "Good rep! Reminder: Keep knees tucked and bent as heels drive up."),
)


def _ema(prev, val, alpha=0.10):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class MuleKickTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = None
        self.post_rep_timer = self.cooldown_timer = self.tabletop_frames = self.unlock_frames = 0
        self.out_of_view_frames = self.rest_exit_frames = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Get on all fours sideways to camera: hands under shoulders, ready to kick BOTH feet up"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        resolved = os.path.join("models", "tflite", "st_gcn_mule_kick.tflite")
        if os.path.exists(resolved):
            try:
                self.interpreter = Interpreter(model_path=resolved)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[MULE KICK ST-GCN] Loaded {resolved} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[MULE KICK ERROR] Failed to load {resolved}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[MULE KICK ST-GCN] Model not found at {resolved}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.baseline_ankle_y = self.baseline_hip_y = self.baseline_wrist_y = None
        self.prev_setup_sh = self.prev_setup_hip = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.target_height_reached = self.half_height_reached = False
        self.is_side_view = self.both_feet_lifted = self.hands_planted = self.ml_ok = True
        self.max_lift_ratio = self.max_single_lift = 0.0
        self.min_arm_angle = 180.0
        self.max_kick_knee = self.max_spine_collapse = self.max_ankle_split = 0.0
        self.prev_both_lift = None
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
        return self.max_single_lift >= MIN_VALID_SINGLE_LIFT and len(self.frame_buffer) >= MIN_ATTEMPT_FRAMES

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
        for l_ntu, r_ntu, l_mp, r_mp in ((13, 17, 25, 26), (14, 18, 27, 28)):
            lv, rv = landmarks[l_mp].visibility, landmarks[r_mp].visibility
            if lv < 0.40 and rv >= 0.45:
                ntu[l_ntu, :2] = ntu[r_ntu, :2]
            elif rv < 0.40 and lv >= 0.45:
                ntu[r_ntu, :2] = ntu[l_ntu, :2]
        ntu[0] = (ntu[12] + ntu[16]) * 0.5
        ntu[2] = (ntu[4] + ntu[8]) * 0.5
        ntu[1] = (ntu[0] + ntu[2]) * 0.5
        ntu[20] = ntu[2]
        return ntu

    def _prepare_stgcn_sequence(self, rep_frames):
        """Canonical 2D sagittal torso normalization (90th-pct torso scale, Z=0, clipped ±5.0) matching prepare_fit3d_data.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)
        seq[:, MULE_KICK_MASKED_JOINTS, :] = 0.0

        an_y = 0.5 * (seq[:, 14, 1] + seq[:, 18, 1])
        low_mask = an_y >= np.median(an_y)
        sh_dx = float(np.mean(seq[low_mask, 2, 0] - seq[low_mask, 0, 0])) if np.any(low_mask) else float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
        head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
        cue = sh_dx if abs(sh_dx) >= 0.02 else head_dx
        facing_sign = 1.0 if cue >= 0.0 else -1.0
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
            print(f"[MULE KICK ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[MULE KICK ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _result(self, state, form_score, feedback, knee=0.0, hip=0.0, depth=False):
        return {
            "exercise": "Mule Kick",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "knee_angle": round(knee, 1),
            "hip_angle": round(hip, 1),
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

        l_core = (l_sh, l_el, l_wr, l_hip, l_kn, l_an)
        r_core = (r_sh, r_el, r_wr, r_hip, r_kn, r_an)
        l_vis_min = min(p.visibility for p in (l_sh, l_hip, l_kn, l_an))
        r_vis_min = min(p.visibility for p in (r_sh, r_hip, r_kn, r_an))

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1
        if self.cooldown_timer > 0:
            self.cooldown_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping frame_buffer
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_both_lift = self.prev_setup_sh = self.prev_setup_hip = None
            self.cnt["kick_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and self.hands_planted and (self.is_side_view or self.state in ("TOP", "RETURNING")):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    self.current_feedback = "Bad rep: Finish landing inside the frame!"
                    print(f"[MULE KICK REP #{self.good_reps + self.bad_reps} -> BAD REP] Reason: {self.current_feedback} | {ml_str}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.tabletop_frames = self.unlock_frames = self.cooldown_timer = self.rest_exit_frames = 0
                self.active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Step back: show full side profile on the floor")

        self.out_of_view_frames = 0

        # Active-side lock
        if not self.rep_started or self.active_side is None:
            self.active_side = "RIGHT" if sum(p.visibility for p in r_core) >= sum(p.visibility for p in l_core) else "LEFT"
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_both_lift = "LEFT", None
            self.prev_setup_sh = self.prev_setup_hip = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_both_lift = "RIGHT", None
            self.prev_setup_sh = self.prev_setup_hip = None

        sh, el, wr, hip, kn, an = r_core if self.active_side == "RIGHT" else l_core

        # Core quadruped / bear-crouch geometry (scale-invariant torso normalization)
        torso_len = max(math.hypot(sh.x - hip.x, sh.y - hip.y), 0.20)
        span_ratio = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = span_ratio < SETUP_MAX_SHOULDER_SPAN_RATIO
        is_side_active = span_ratio < ACTIVE_MAX_SHOULDER_SPAN_RATIO

        support_arm_angle = calculate_angle(sh, el, wr)
        wrist_sh_drift = abs(wr.x - sh.x) / torso_len
        arms_properly_stacked = support_arm_angle >= SETUP_MIN_SUPPORT_ARM_ANGLE and wrist_sh_drift <= SETUP_MAX_WRIST_SHOULDER_DRIFT and wr.y > sh.y

        # Bilateral hip & knee angles
        l_hip_ang, r_hip_ang = calculate_angle(l_sh, l_hip, l_kn), calculate_angle(r_sh, r_hip, r_kn)
        l_kn_ang, r_kn_ang = calculate_angle(l_hip, l_kn, l_an), calculate_angle(r_hip, r_kn, r_an)

        both_ankles_vis = l_an.visibility > 0.40 and r_an.visibility > 0.40
        both_knees_vis = l_kn.visibility > 0.40 and r_kn.visibility > 0.40

        if both_ankles_vis:
            avg_hip_angle = (l_hip_ang + r_hip_ang) * 0.5
            avg_knee_angle = (l_kn_ang + r_kn_ang) * 0.5
            lowest_ankle_y, highest_ankle_y = max(l_an.y, r_an.y), min(l_an.y, r_an.y)
            ankle_split_ratio = abs(l_an.y - r_an.y) / torso_len
        else:
            avg_hip_angle = r_hip_ang if self.active_side == "RIGHT" else l_hip_ang
            avg_knee_angle = r_kn_ang if self.active_side == "RIGHT" else l_kn_ang
            lowest_ankle_y = highest_ankle_y = an.y
            ankle_split_ratio = 0.0

        knee_split_ratio = (abs(l_kn.y - r_kn.y) / torso_len) if both_knees_vis else 0.0

        # Two-foot vertical lift relative to floor baseline
        floor_ankle_y = self.baseline_ankle_y if self.baseline_ankle_y is not None else lowest_ankle_y
        both_feet_lift_ratio = max(0.0, (floor_ankle_y - lowest_ankle_y) / torso_len)
        single_foot_lift_ratio = max(0.0, (floor_ankle_y - highest_ankle_y) / torso_len)
        confirmed_both_lift = min(both_feet_lift_ratio, self.prev_both_lift) if (self.rep_started and self.prev_both_lift is not None) else both_feet_lift_ratio
        both_heels_near_hip = lowest_ankle_y <= (hip.y + 0.20 * torso_len)
        wrist_lift_ratio = (self.baseline_wrist_y - wr.y) / torso_len if self.baseline_wrist_y is not None else 0.0

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Side View + Hands Under Shoulders + Settled Base)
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

        is_horizontal = (abs(sh.y - hip.y) / torso_len) < SETUP_MAX_TORSO_DROP_RATIO
        knees_loaded = (l_hip_ang < SETUP_MAX_HIP_ANGLE) or (r_hip_ang < SETUP_MAX_HIP_ANGLE)
        feet_on_floor = both_feet_lift_ratio <= REP_COMPLETE_LIFT_RATIO and single_foot_lift_ratio <= MIN_FOOT_LIFT_RATIO
        is_tabletop = is_side_setup and is_horizontal and knees_loaded and arms_properly_stacked and feet_on_floor

        if is_tabletop:
            self.tabletop_frames = (self.tabletop_frames + 1) if (self.is_ready or settled) else max(0, self.tabletop_frames - 1)
            # Update floor baselines ONLY while settled on the floor (never overwrite during landing bounce!)
            if not self.rep_started and self.cooldown_timer == 0 and settled:
                self.baseline_ankle_y = _ema(self.baseline_ankle_y, lowest_ankle_y, 0.10)
                self.baseline_hip_y = _ema(self.baseline_hip_y, hip.y, 0.10)
                self.baseline_wrist_y = _ema(self.baseline_wrist_y, wr.y, 0.10)
            elif not self.rep_started and self.baseline_ankle_y is None:
                self.baseline_ankle_y = lowest_ankle_y
                self.baseline_hip_y, self.baseline_wrist_y = hip.y, wr.y
            if self.tabletop_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.tabletop_frames = max(0, self.tabletop_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Turn sideways to camera on all fours"
            elif not is_horizontal:
                fb = "Place hands on floor and keep back flat"
            elif not arms_properly_stacked:
                fb = "Stack wrists directly under shoulders with straight arms"
            else:
                fb = "Bend knees with both feet on the floor to begin"
            return self._result("WAITING", 0, fb, avg_knee_angle, avg_hip_angle)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("KICKING", "TOP", "RETURNING"):
            self.max_lift_ratio = max(self.max_lift_ratio, confirmed_both_lift)
            self.max_single_lift = max(self.max_single_lift, single_foot_lift_ratio)
            self.min_arm_angle = min(self.min_arm_angle, support_arm_angle)
            if both_feet_lift_ratio > 0.20:
                self.max_kick_knee = max(self.max_kick_knee, avg_knee_angle)
            self.max_ankle_split = max(self.max_ankle_split, ankle_split_ratio)

            if self._step_debounce("side", not is_side_active, DEBOUNCE_PROFILE):
                if self.is_side_view:
                    print(f"[MULE KICK FAULT] Lost side view: ratio={span_ratio:.2f}", flush=True)
                self.is_side_view = False

            if self._step_debounce("hand_lift", wrist_lift_ratio > MAX_WRIST_LIFT_FOR_KICK or wr.y < sh.y, 4):
                if self.hands_planted:
                    print(f"[MULE KICK FAULT] Hands lifted off floor: lift={wrist_lift_ratio:.2f}", flush=True)
                self.hands_planted = False

            # Two-foot lift identity guard: catches 1-leg donkey kicks without penalizing slight stagger when BOTH feet are high!
            one_foot_left_down = (
                both_ankles_vis
                and single_foot_lift_ratio > 0.22
                and (
                    both_feet_lift_ratio < 0.10
                    or (both_feet_lift_ratio < 0.24 and (ankle_split_ratio > MAX_BILATERAL_ANKLE_SPLIT or knee_split_ratio > MAX_BILATERAL_KNEE_SPLIT))
                )
            )
            if self._step_debounce("single_foot", one_foot_left_down, DEBOUNCE_SINGLE_FOOT):
                if self.both_feet_lifted:
                    print(
                        f"[MULE KICK FAULT] Only 1 foot lifted! ankle_split={ankle_split_ratio:.2f}, "
                        f"low_lift={both_feet_lift_ratio:.2f}, high_lift={single_foot_lift_ratio:.2f}",
                        flush=True,
                    )
                self.both_feet_lifted = False

            if both_feet_lift_ratio > 0.20:
                bad_knee_bend = not (MIN_KICK_KNEE_BEND_ANGLE <= avg_knee_angle <= MAX_KICK_KNEE_BEND_ANGLE)
                if self._step_debounce("m_knee", bad_knee_bend, DEBOUNCE_DIAG):
                    self.mild_flags.add("knee_bend")
                if self._step_debounce("x_knee", avg_knee_angle > EXTREME_STRAIGHT_LEG_ANGLE, DEBOUNCE_EXTREME):
                    self.extreme_flags.add("knee_bend")

            if self._step_debounce("m_arm", support_arm_angle < ADVISORY_SUPPORT_ARM_ANGLE, DEBOUNCE_DIAG):
                self.mild_flags.add("arms")
            if self._step_debounce("x_arm", support_arm_angle < EXTREME_ARM_BUCKLE_ANGLE, DEBOUNCE_EXTREME):
                self.extreme_flags.add("arms")

            hip_collapse_ratio = ((hip.y - self.baseline_hip_y) / torso_len) if self.baseline_hip_y is not None else 0.0
            self.max_spine_collapse = max(self.max_spine_collapse, hip_collapse_ratio)
            if self._step_debounce("m_spine", hip_collapse_ratio > ADVISORY_SPINE_COLLAPSE_RATIO, DEBOUNCE_DIAG):
                self.mild_flags.add("spine")
            if self._step_debounce("x_spine", hip_collapse_ratio > EXTREME_SPINE_COLLAPSE_RATIO, DEBOUNCE_EXTREME):
                self.extreme_flags.add("spine")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (TABLETOP -> KICKING -> TOP -> RETURNING)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_tabletop:
                self.unlock_frames += 1
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames = "TABLETOP", 0
                    self.cooldown_timer = LANDING_COOLDOWN_FRAMES
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Press through hands and kick BOTH feet up."
            else:
                self.unlock_frames = 0
            return self._result(self.state, 0, self.current_feedback, avg_knee_angle, avg_hip_angle)

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "TABLETOP", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Press into hands and kick BOTH feet up toward the ceiling!"

        elif self.state == "TABLETOP":
            left_base = (not is_horizontal) or (wrist_lift_ratio > MAX_WRIST_LIFT_FOR_KICK) or (wr.y < sh.y) or (not is_side_active)
            if left_base:
                self.cnt["kick_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.tabletop_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Resting. Return to all fours sideways to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                kick_cond = self.cooldown_timer == 0 and single_foot_lift_ratio >= MIN_FOOT_LIFT_RATIO and wrist_lift_ratio <= MAX_WRIST_LIFT_FOR_KICK
                if self._step_debounce("kick_start", kick_cond, DEBOUNCE_KICK_START):
                    seed_frames = list(self.pre_rep_buffer)
                    self._reset_rep_tracking()
                    self.state, self.rep_started, started_this_frame = "KICKING", True, True
                    self.max_lift_ratio, self.max_single_lift = both_feet_lift_ratio, single_foot_lift_ratio
                    self.frame_buffer.extend(seed_frames)
                    self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Drive BOTH heels high into the air, keep arms locked..."

        elif self.state == "KICKING" and not started_this_frame:
            hit_full_height = self.both_feet_lifted and (
                confirmed_both_lift >= FULL_KICK_LIFT_RATIO
                or (both_heels_near_hip and confirmed_both_lift >= HIP_HEIGHT_LIFT_FLOOR)
            )
            if hit_full_height:
                self.state, self.target_height_reached, self.cnt["rev"] = "TOP", True, 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Great two-foot kick height! Land softly on the balls of your feet."
            else:
                early_drop = (self.max_lift_ratio - both_feet_lift_ratio) > EARLY_REVERSAL_RATIO_DELTA or (single_foot_lift_ratio < MIN_FOOT_LIFT_RATIO and self.max_single_lift > 0.14)
                if self._step_debounce("rev", early_drop, DEBOUNCE_HALF_REP):
                    if self.max_lift_ratio >= HALF_KICK_LIFT_RATIO:
                        self.half_height_reached = True
                    self.state = "RETURNING"
                    self.current_feedback = "Incomplete kick height! Feet dropping early..."
                    print(f"[MULE KICK FAULT] Early reversal before full two-foot height: max_lift={self.max_lift_ratio:.2f} (required>={FULL_KICK_LIFT_RATIO})", flush=True)

        elif self.state == "TOP" and (self.max_lift_ratio - both_feet_lift_ratio) >= RETURNING_START_RATIO_DROP:
            self.state = "RETURNING"
            if self.post_rep_timer == 0:
                self.current_feedback = "Land softly on both feet with knees bent..."

        if self.rep_started and not started_this_frame and self.state in ("KICKING", "TOP", "RETURNING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        self.prev_both_lift = both_feet_lift_ratio if self.state in ("TABLETOP", "KICKING", "TOP", "RETURNING") else None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION (WHEN BOTH FEET LAND)
        # ---------------------------------------------------------
        landed = self._step_debounce(
            "complete",
            self.rep_started and not started_this_frame and single_foot_lift_ratio <= REP_COMPLETE_LIFT_RATIO,
            DEBOUNCE_COMPLETE,
        )
        aborted_stand = (not self.hands_planted) and self.cnt.get("hand_lift", 0) >= 4

        if self.rep_started and not started_this_frame and self.state in ("RETURNING", "TOP", "KICKING") and (landed or aborted_stand):
            # Ignore standing-up to quit / tiny resting foot shift without a real kick attempt
            if aborted_stand and not self._is_real_attempt():
                self.state, self.is_ready = "WAITING", False
                self.tabletop_frames = self.rest_exit_frames = 0
                self._clear_baselines()
                self._reset_rep_tracking()
                return self._result("WAITING", 0, "Resting. Return to all fours sideways to resume.", avg_knee_angle, avg_hip_angle)

            if self.max_single_lift < MIN_VALID_SINGLE_LIFT and not self.target_height_reached and self.both_feet_lifted and self.is_side_view and self.hands_planted:
                self._reset_rep_tracking()
                self.state = "TABLETOP"
                return self._result("TABLETOP", 100, self.current_feedback, avg_knee_angle, avg_hip_angle)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Stay sideways to camera! Return to start to reset."
            elif not self.hands_planted:
                reason = "Bad rep: Keep hands planted on the floor throughout the mule kick!"
            elif not self.both_feet_lifted:
                reason = "Bad rep: Kick with BOTH feet together! Do not leave one foot on the floor."
            elif not self.target_height_reached:
                reason = (
                    "Bad rep: Half rep! Kick both heels higher up toward the ceiling."
                    if (self.max_lift_ratio >= HALF_KICK_LIFT_RATIO or self.half_height_reached)
                    else "Bad rep: Kick was too low! Drive both feet higher off the floor."
                )
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged posture breakdown during the mule kick.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + 1
            lost_setup = (not self.is_side_view) or (not self.hands_planted)
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[MULE KICK REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"max_lift={self.max_lift_ratio:.2f}, max_single={self.max_single_lift:.2f}, "
                    f"min_arm={self.min_arm_angle:.1f}°, kick_knee={self.max_kick_knee:.1f}°, "
                    f"spine={self.max_spine_collapse:.2f}, split={self.max_ankle_split:.2f}",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Perfect Two-Foot Mule Kick! Great bilateral lift and soft landing.")
                print(
                    f"[MULE KICK REP #{rep_num} -> GOOD REP] {ml_str} | "
                    f"max_lift={self.max_lift_ratio:.2f}, max_single={self.max_single_lift:.2f}, "
                    f"min_arm={self.min_arm_angle:.1f}°, kick_knee={self.max_kick_knee:.1f}°, "
                    f"spine={self.max_spine_collapse:.2f}, split={self.max_ankle_split:.2f}",
                    flush=True,
                )

            # Never lock out continuous floor reps on form/ROM faults; only lock if side view or hands were lost
            self.pre_rep_buffer.clear()
            if lost_setup:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self._reset_rep_tracking()
            else:
                self.state = "TABLETOP"
                self.cooldown_timer = LANDING_COOLDOWN_FRAMES
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100
        if not self.is_side_view: score -= 35
        if not self.hands_planted: score -= 35
        if not self.both_feet_lifted: score -= 45
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.target_height_reached and self.state == "RETURNING": score -= 30

        return self._result(self.state, max(0, score), self.current_feedback, avg_knee_angle, avg_hip_angle, self.target_height_reached)
