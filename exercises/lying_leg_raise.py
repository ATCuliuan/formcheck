import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Supine Lying, Side View, Bilateral Legs Extended Low + Settled)
REQUIRE_SINGLE_NEAR_LEG = False
SETUP_LEG_RAISE_ANGLE_MAX = 42.0
SETUP_KNEE_STRAIGHT_MIN = 132.0
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.42
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.54
SETUP_HORIZONTAL_RATIO = 0.50
SETUP_MAX_SETTLE_VELOCITY = 0.055
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 3
MIN_VISIBILITY = 0.35
ANKLE_VISIBILITY = 0.50
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 18
STAND_EXIT_HIP_LIFT_RATIO = 0.35
MAX_HOLLOW_CURL_COMPENSATION = 28.0
PRE_REP_FRAMES = 5

# 2. Optional Single-Leg Guard & Form Diagnostics / Extreme Safety Nets
MAX_OTHER_LEG_RAISE_ANGLE = 42.0
OTHER_LEG_KNEE_LIFT_RATIO = 0.22
ADVISORY_KNEE_BEND_ANGLE = 132.0
EXTREME_KNEE_BEND_ANGLE = 108.0
ADVISORY_LUMBAR_ARCH_RATIO = 0.24
EXTREME_LUMBAR_ARCH_RATIO = 0.38
ADVISORY_OVER_RAISE_ANGLE = 110.0
EXTREME_OVER_RAISE_ANGLE = 125.0
ADVISORY_LEG_SPLIT_RATIO = 0.34
EXTREME_LEG_SPLIT_RATIO = 0.50
SPLIT_MIN_BOTH_VIS = 0.75
SPLIT_MAX_VIS_GAP = 0.15
SPLIT_MIN_THIGH_DIFF_DEG = 30.0
ADVISORY_DROP_SPEED_MAX = 24.0
EXTREME_DROP_SPEED_MAX = 36.0
ADVISORY_ANKLE_DROP_MIN = 0.06

# 3. Raise Progression, Continuous Turnaround & Bottom Hover Thresholds (Slant-Invariant)
ASCENDING_START_ANGLE = 36.0
DEBOUNCE_ASCEND_START = 2
MIN_VALID_REP_PEAK_ANGLE = 44.0
MIN_ATTEMPT_FRAMES = 6
FULL_TOP_MIN_ANGLE = 72.0
DESCENDING_TRIGGER_DELTA = 14.0
TOP_DESCENDING_DELTA = 8.0
REP_COMPLETE_ANGLE = 38.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_RISE_DELTA = 8.0
DEBOUNCE_TURNAROUND = 2
MIN_DESCENT_FOR_PARTIAL_REP = 18.0
PARTIAL_BOTTOM_REBOUND_MAX_ANGLE = 66.0
PARTIAL_BOTTOM_REBOUND_DELTA = 12.0
DEBOUNCE_BOTTOM_REBOUND = 3
DESCENDING_STALL_FRAMES = 26
DESCENDING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_RELIFT_DELTA = 12.0
DEBOUNCE_LOCKED_RELIFT = 2
ANGLE_SMOOTHING_ALPHA = 0.65

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 4
DEBOUNCE_OTHER_LEG = 4
DEBOUNCE_DIAG = 4
DEBOUNCE_EXTREME = 3
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 4

ML_FAULT_CONFIDENCE_THRESHOLD = 0.70
MIN_STGCN_REP_FRAMES = 4
SEQUENCE_LENGTH = 30
LYING_LEG_RAISE_MASKED_JOINTS = (3, 5, 6, 7, 9, 10, 11, 21, 22, 23, 24)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("knee_bend", "Bad rep: AI flagged bent knees! Keep your legs straighter."),
    ("over_raise", "Bad rep: AI flagged swinging legs past 90°! Stop at vertical."),
    ("leg_split", "Bad rep: AI flagged uneven legs! Keep both legs squeezed together."),
    ("lumbar_arch", "Bad rep: AI flagged lower back arching! Press your lower back flat into the floor."),
)
EXTREME_SAFETY = (
    ("knee_bend", "Bad rep: Knees bent too far! Keep your legs straight as you lift."),
    ("over_raise", "Bad rep: Legs swung way past 90°! Stop at vertical and lower with control."),
    ("leg_split", "Bad rep: Legs split apart! Raise and lower both legs together."),
    ("lumbar_arch", "Bad rep: Severe lower back arch! Press your lower back flat into the floor."),
    ("fast_drop", "Bad rep: Dropped legs too fast! Control the lowering phase."),
)
GOOD_REMINDERS = (
    ("lumbar_arch", "Good rep! Reminder: Press your lower back firmly into the floor."),
    ("knee_bend", "Good rep! Reminder: Keep your knees slightly straighter."),
    ("over_raise", "Good rep! Reminder: Stop right at 90 degrees without swinging past vertical."),
    ("leg_split", "Good rep! Reminder: Keep both legs squeezed evenly together."),
    ("fast_drop", "Good rep! Reminder: Lower your legs slower without dropping them."),
)


def _ema(prev, val, alpha=0.15):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class LyingLegRaiseTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.locked_side = self.locked_bent_anchor = self.smoothed_raise_angle = None
        self.ready_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Lie flat on your back sideways to camera with legs straight"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_lying_leg_raise.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[LYING LEG RAISE ST-GCN] Loaded {model_path} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[LYING LEG RAISE ERROR] Failed to load {model_path}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[LYING LEG RAISE ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.baseline_rest_flex = self.baseline_rel_hip_y = self.baseline_hip_y = None
        self.prev_setup_hip = self.prev_setup_kn = self.prev_setup_side = None
        self.smoothed_raise_angle = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.top_reached = False
        self.full_return_bottom = self.is_side_view = self.is_lying_supine = self.other_leg_stationary = self.ml_ok = True
        self.max_raise_angle = self.max_hip_lift = self.desc_base_angle = 0.0
        self.min_knee = self.min_desc_angle = self.stall_trough_angle = 180.0
        self.stall_frames = 0
        self.prev_raise_angle = self.prev_ankle_y = self.prev_knee = None
        self.mild_flags = set()
        self.extreme_flags = set()
        self.cnt = {}
        self.frame_buffer = []

    def _step_debounce(self, key, cond, limit):
        val = (self.cnt.get(key, 0) + 1) if cond else max(0, self.cnt.get(key, 0) - 1)
        self.cnt[key] = val
        return val >= limit

    def _is_real_attempt(self):
        if self.top_reached:
            return True
        return self.max_raise_angle >= MIN_VALID_REP_PEAK_ANGLE and len(self.frame_buffer) >= MIN_ATTEMPT_FRAMES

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

        # Side-view far-leg occlusion guard: mirror the camera-facing near leg onto the occluded far leg
        # unless BOTH legs have high, matched visibility (so MediaPipe far-leg lag never poisons ST-GCN, while true unoccluded leg splits remain visible!)
        near_is_right = (self.locked_side == "RIGHT") if self.locked_side is not None else (
            (landmarks[26].visibility + landmarks[28].visibility) >= (landmarks[25].visibility + landmarks[27].visibility)
        )
        for l_ntu, r_ntu, l_mp, r_mp in ((13, 17, 25, 26), (14, 18, 27, 28), (15, 19, 31, 32)):
            lv, rv = landmarks[l_mp].visibility, landmarks[r_mp].visibility
            if near_is_right:
                if rv >= 0.45 and (lv < SPLIT_MIN_BOTH_VIS or (rv - lv) > SPLIT_MAX_VIS_GAP):
                    ntu[l_ntu, :2] = ntu[r_ntu, :2]
            else:
                if lv >= 0.45 and (rv < SPLIT_MIN_BOTH_VIS or (lv - rv) > SPLIT_MAX_VIS_GAP):
                    ntu[r_ntu, :2] = ntu[l_ntu, :2]

        ntu[0] = (ntu[12] + ntu[16]) * 0.5
        ntu[2] = (ntu[4] + ntu[8]) * 0.5
        ntu[1] = (ntu[0] + ntu[2]) * 0.5
        ntu[20] = ntu[2]
        return ntu

    def _prepare_stgcn_sequence(self, rep_frames):
        """Canonical 2D sagittal torso normalization (90th-pct torso scale, Z=0, arm-masked, mirror-invariant, clipped ±5.0) matching prepare_raw_video.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)

        hip_dx = float(np.mean(seq[:, 0, 0] - seq[:, 2, 0]))
        kn_dx = float(np.mean(0.5 * (seq[:, 13, 0] + seq[:, 17, 0]) - seq[:, 2, 0]))
        facing_sign = (1.0 if hip_dx >= 0.0 else -1.0) if abs(hip_dx) >= 0.015 else (1.0 if kn_dx >= 0.0 else -1.0)

        if facing_sign < 0.0:
            for l_i, r_i in LR_SWAP_PAIRS:
                tmp = seq[:, l_i, :].copy()
                seq[:, l_i, :] = seq[:, r_i, :]
                seq[:, r_i, :] = tmp

        torso_lens = np.linalg.norm(seq[:, 0, :2] - seq[:, 2, :2], axis=1)
        scale = max(float(np.percentile(torso_lens, 90)), 0.05)

        seq[:, LYING_LEG_RAISE_MASKED_JOINTS, :] = 0.0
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
            print(f"[LYING LEG RAISE ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[LYING LEG RAISE ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_raise(self, raise_angle, landmarks, seed_pre_rep=True):
        p_ang, p_ay, p_kn = self.prev_raise_angle, self.prev_ankle_y, self.prev_knee
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_raise_angle, self.prev_ankle_y, self.prev_knee = p_ang, p_ay, p_kn
        self.state, self.rep_started = "ASCENDING", True
        self.max_raise_angle = min(raise_angle, p_ang) if p_ang is not None else raise_angle
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, raise_ang=0.0, knee=0.0, depth=False):
        return {
            "exercise": "Lying Leg Raise",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "raise_angle": round(raise_ang, 1),
            "knee_angle": round(knee, 1),
            "depth_reached": depth,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        PL = self.mp_pose.PoseLandmark
        l_core = (landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.LEFT_HIP.value], landmarks[PL.LEFT_KNEE.value])
        r_core = (landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_HIP.value], landmarks[PL.RIGHT_KNEE.value])
        l_sh, r_sh, l_kn, r_kn = l_core[0], r_core[0], l_core[2], r_core[2]
        l_an, r_an = landmarks[PL.LEFT_ANKLE.value], landmarks[PL.RIGHT_ANKLE.value]
        l_vis_min, r_vis_min = min(p.visibility for p in l_core), min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: per-joint min visibility on sh/hip/kn (ankles optional if briefly cropped at top)
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_raise_angle = self.prev_ankle_y = self.prev_knee = self.prev_setup_hip = self.prev_setup_kn = None
            self.cnt["asc_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.top_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Finish lowering your legs before stepping out of view!"
                    print(f"[LYING LEG RAISE REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | {ml_str} | max_angle={self.max_raise_angle:.1f}°", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.ready_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = self.locked_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Step back: Show full side profile lying down")

        self.out_of_view_frames = 0

        # Active camera-facing side lock with continuity resets on side switch
        l_score = sum(p.visibility for p in l_core) - (l_core[1].z + l_core[2].z)
        r_score = sum(p.visibility for p in r_core) - (r_core[1].z + r_core[2].z)
        if self.locked_side is None:
            use_right = r_score >= l_score
        elif self.locked_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.locked_side = "LEFT"
            self.prev_raise_angle = self.prev_ankle_y = self.prev_setup_hip = self.prev_setup_kn = None
            use_right = False
        elif self.locked_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.locked_side = "RIGHT"
            self.prev_raise_angle = self.prev_ankle_y = self.prev_setup_hip = self.prev_setup_kn = None
            use_right = True
        else:
            use_right = self.locked_side == "RIGHT"

        if use_right:
            (sh, hip, kn), an, (o_sh, o_hip, o_kn) = r_core, r_an, l_core
        else:
            (sh, hip, kn), an, (o_sh, o_hip, o_kn) = l_core, l_an, r_core

        # Slant-tolerant lying-down & side-profile geometry
        dx_torso, dy_torso = abs(sh.x - hip.x), abs(sh.y - hip.y)
        torso_len = max(math.hypot(dx_torso, dy_torso), 0.18)
        is_lying_horizontal = dx_torso > (dy_torso * SETUP_HORIZONTAL_RATIO)
        sh_span_ratio = math.hypot(l_sh.x - r_sh.x, l_sh.y - r_sh.y) / torso_len
        is_side_setup = sh_span_ratio < SETUP_MAX_SHOULDER_SPAN_RATIO
        is_side_active = sh_span_ratio < ACTIVE_MAX_SHOULDER_SPAN_RATIO

        # 100% Camera-Slant-Invariant body-relative hip flexion (calibrated at resting hollow-body baseline)
        raw_body_hip_flex = 180.0 - calculate_angle(sh, hip, kn)
        curl_comp = max(0.0, min(self.baseline_rest_flex - 12.0, MAX_HOLLOW_CURL_COMPENSATION)) if self.baseline_rest_flex is not None else 0.0
        raw_raise = max(0.0, raw_body_hip_flex - curl_comp)
        self.smoothed_raise_angle = raw_raise if self.smoothed_raise_angle is None else (ANGLE_SMOOTHING_ALPHA * raw_raise + (1.0 - ANGLE_SMOOTHING_ALPHA) * self.smoothed_raise_angle)
        raise_angle = self.smoothed_raise_angle

        ankle_reliable = an.visibility >= ANKLE_VISIBILITY and 0.02 <= an.y <= 0.98 and 0.0 <= an.x <= 1.0
        knee_angle = calculate_angle(hip, kn, an) if ankle_reliable else 170.0
        confirmed_high_angle = min(raise_angle, self.prev_raise_angle) if (self.rep_started and self.prev_raise_angle is not None) else raise_angle
        confirmed_low_knee = max(knee_angle, self.prev_knee) if (self.rep_started and ankle_reliable and self.prev_knee is not None) else knee_angle

        other_leg_vis = o_hip.visibility > 0.35 and o_kn.visibility > 0.35 and 0.0 <= o_kn.y <= 1.05
        other_raise_angle = max(0.0, (180.0 - calculate_angle(o_sh, o_hip, o_kn)) - curl_comp) if other_leg_vis else 0.0

        # Occlusion-safe bilateral leg split check: requires BOTH legs clearly unoccluded (high & matched visibility)
        # AND genuine thigh-angle divergence so MediaPipe far-leg lag behind the near leg never false-triggers!
        both_an_clear = (
            min(l_an.visibility, r_an.visibility) >= SPLIT_MIN_BOTH_VIS
            and abs(l_an.visibility - r_an.visibility) <= SPLIT_MAX_VIS_GAP
            and 0.02 <= l_an.y <= 0.98 and 0.02 <= r_an.y <= 0.98
        )
        both_kn_clear = (
            min(l_kn.visibility, r_kn.visibility) >= SPLIT_MIN_BOTH_VIS
            and abs(l_kn.visibility - r_kn.visibility) <= SPLIT_MAX_VIS_GAP
        )
        thigh_diff_deg = abs(raise_angle - other_raise_angle) if other_leg_vis else 0.0
        if both_an_clear and both_kn_clear and thigh_diff_deg >= SPLIT_MIN_THIGH_DIFF_DEG:
            leg_split_ratio = abs(l_an.y - r_an.y) / torso_len
        else:
            leg_split_ratio = 0.0

        # Translation-invariant lumbar arch + stand-up quit detector
        rel_hip_y = (hip.y - sh.y) / torso_len
        hip_lift_ratio = max(0.0, self.baseline_rel_hip_y - rel_hip_y) if self.baseline_rel_hip_y is not None else 0.0
        hip_stand_lift = ((self.baseline_hip_y - hip.y) / torso_len) if self.baseline_hip_y is not None else 0.0
        stood_or_sat_up = (hip_stand_lift > STAND_EXIT_HIP_LIFT_RATIO) or (not is_lying_horizontal and dy_torso > dx_torso)

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Supine Horizontal + Side View + Settled)
        # ---------------------------------------------------------
        setup_angle_ok = (raise_angle <= SETUP_LEG_RAISE_ANGLE_MAX) if self.baseline_rest_flex is not None else (raw_body_hip_flex <= SETUP_LEG_RAISE_ANGLE_MAX + 15.0)
        legs_down_setup = setup_angle_ok and (not REQUIRE_SINGLE_NEAR_LEG or other_raise_angle <= SETUP_LEG_RAISE_ANGLE_MAX)
        is_bottom_returned = raise_angle <= REP_COMPLETE_ANGLE and (not REQUIRE_SINGLE_NEAR_LEG or other_raise_angle <= REP_COMPLETE_ANGLE) and is_lying_horizontal
        is_setup_ready = is_side_setup and is_lying_horizontal and legs_down_setup and knee_angle >= SETUP_KNEE_STRAIGHT_MIN

        if self.prev_setup_side != use_right:
            self.prev_setup_hip = self.prev_setup_kn = None
            self.prev_setup_side = use_right

        if self.prev_setup_hip is not None and self.prev_setup_kn is not None:
            h_vel = math.hypot(hip.x - self.prev_setup_hip[0], hip.y - self.prev_setup_hip[1]) / torso_len
            k_vel = math.hypot(kn.x - self.prev_setup_kn[0], kn.y - self.prev_setup_kn[1]) / torso_len
            settled = h_vel <= SETUP_MAX_SETTLE_VELOCITY and k_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_hip, self.prev_setup_kn = (hip.x, hip.y), (kn.x, kn.y)

        if is_setup_ready:
            self.ready_frames = (self.ready_frames + 1) if (self.is_ready or settled) else max(0, self.ready_frames - 1)
            if not self.rep_started and (settled or self.baseline_rest_flex is None) and (not self.is_ready or raw_body_hip_flex <= (self.baseline_rest_flex or 999.0) + 3.0):
                self.baseline_rest_flex = _ema(self.baseline_rest_flex, raw_body_hip_flex, 0.15)
                self.baseline_rel_hip_y = _ema(self.baseline_rel_hip_y, rel_hip_y, 0.15)
                self.baseline_hip_y = _ema(self.baseline_hip_y, hip.y, 0.15)
            if self.ready_frames >= SETUP_MIN_READY_FRAMES:
                if not self.is_ready:
                    self.locked_side = "RIGHT" if use_right else "LEFT"
                    mode_str = "single near-camera leg" if REQUIRE_SINGLE_NEAR_LEG else "bilateral two-leg raise"
                    print(f"[LYING LEG RAISE SETUP] Locked onto {self.locked_side} side ({mode_str}) | rest_flex={self.baseline_rest_flex:.1f}°", flush=True)
                self.is_ready = True
        else:
            self.ready_frames = max(0, self.ready_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Turn sideways to camera (side view required)"
            elif not is_lying_horizontal:
                fb = "Lie flat on your back on the floor to begin"
            elif knee_angle < SETUP_KNEE_STRAIGHT_MIN:
                fb = "Keep legs extended straight out to start"
            else:
                fb = "Lower both legs close to the floor and hold steady to start"
            return self._result("WAITING", 0, fb, raise_angle, knee_angle)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if REQUIRE_SINGLE_NEAR_LEG and other_leg_vis and other_raise_angle > MAX_OTHER_LEG_RAISE_ANGLE and ((hip.y - o_kn.y) / torso_len > OTHER_LEG_KNEE_LIFT_RATIO):
            if self._step_debounce("other_leg", True, DEBOUNCE_OTHER_LEG):
                if self.other_leg_stationary:
                    print(f"[LYING LEG RAISE FAULT] Far-side leg raised ({other_raise_angle:.1f}°)", flush=True)
                self.other_leg_stationary = False
                if not self.rep_started and self.state == "RESTING":
                    self.rep_started, self.state = True, "DESCENDING"
                    self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))
        else:
            self._step_debounce("other_leg", False, DEBOUNCE_OTHER_LEG)

        if self.rep_started and self.state in ("ASCENDING", "TOP", "DESCENDING"):
            self.max_raise_angle = max(self.max_raise_angle, confirmed_high_angle)
            if ankle_reliable:
                self.min_knee = min(self.min_knee, confirmed_low_knee)
            self.max_hip_lift = max(self.max_hip_lift, hip_lift_ratio)

            # Clean abort if user sits/stands up off the mat to quit (zero phantom Bad Reps!)
            if self._step_debounce("stand_abort", stood_or_sat_up, 4):
                self.state, self.is_ready = "WAITING", False
                self.ready_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = self.locked_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
                self.current_feedback = "Stood/sat up. Lie flat sideways on your back to resume."
                return self._result("WAITING", 0, self.current_feedback, raise_angle, knee_angle)

            if self._step_debounce("profile", not is_side_active or not is_lying_horizontal, DEBOUNCE_PROFILE):
                if not is_lying_horizontal:
                    if self.is_lying_supine:
                        print("[LYING LEG RAISE FAULT] Left lying flat floor position!", flush=True)
                    self.is_lying_supine = False
                else:
                    if self.is_side_view:
                        print(f"[LYING LEG RAISE FAULT] Lost side profile: ratio={sh_span_ratio:.2f}", flush=True)
                    self.is_side_view = False

            if self._step_debounce("m_arch", hip_lift_ratio > ADVISORY_LUMBAR_ARCH_RATIO, DEBOUNCE_DIAG):
                self.mild_flags.add("lumbar_arch")
            if self._step_debounce("x_arch", hip_lift_ratio > EXTREME_LUMBAR_ARCH_RATIO, DEBOUNCE_EXTREME):
                if "lumbar_arch" not in self.extreme_flags:
                    print(f"[LYING LEG RAISE FAULT] Severe lower back arch: arch={hip_lift_ratio:.2f}", flush=True)
                self.extreme_flags.add("lumbar_arch")

            if ankle_reliable:
                if self._step_debounce("m_knee", confirmed_low_knee < ADVISORY_KNEE_BEND_ANGLE, DEBOUNCE_DIAG):
                    self.mild_flags.add("knee_bend")
                if self._step_debounce("x_knee", confirmed_low_knee < EXTREME_KNEE_BEND_ANGLE, DEBOUNCE_EXTREME):
                    if "knee_bend" not in self.extreme_flags:
                        print(f"[LYING LEG RAISE FAULT] Severe knee bend cheat: knee={confirmed_low_knee:.1f}°", flush=True)
                    self.extreme_flags.add("knee_bend")
            else:
                self._step_debounce("m_knee", False, DEBOUNCE_DIAG)
                self._step_debounce("x_knee", False, DEBOUNCE_EXTREME)

            if self._step_debounce("m_over", raise_angle > ADVISORY_OVER_RAISE_ANGLE, DEBOUNCE_DIAG):
                self.mild_flags.add("over_raise")
            if self._step_debounce("x_over", raise_angle > EXTREME_OVER_RAISE_ANGLE, DEBOUNCE_EXTREME):
                if "over_raise" not in self.extreme_flags:
                    print(f"[LYING LEG RAISE FAULT] Severe over-raise past 90°: angle={raise_angle:.1f}°", flush=True)
                self.extreme_flags.add("over_raise")

            if not REQUIRE_SINGLE_NEAR_LEG:
                if self._step_debounce("m_split", leg_split_ratio > ADVISORY_LEG_SPLIT_RATIO, DEBOUNCE_DIAG):
                    self.mild_flags.add("leg_split")
                if self._step_debounce("x_split", leg_split_ratio > EXTREME_LEG_SPLIT_RATIO, DEBOUNCE_EXTREME):
                    if "leg_split" not in self.extreme_flags:
                        print(f"[LYING LEG RAISE FAULT] Severe leg split: split={leg_split_ratio:.2f}", flush=True)
                    self.extreme_flags.add("leg_split")

            if self.state == "DESCENDING" and ankle_reliable and self.prev_raise_angle is not None and self.prev_ankle_y is not None:
                drop_spd = self.prev_raise_angle - raise_angle
                an_drop_spd = (an.y - self.prev_ankle_y) / torso_len
                if self._step_debounce("m_drop", drop_spd > ADVISORY_DROP_SPEED_MAX and an_drop_spd > ADVISORY_ANKLE_DROP_MIN, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")
                if self._step_debounce("x_drop", drop_spd > EXTREME_DROP_SPEED_MAX and an_drop_spd > ADVISORY_ANKLE_DROP_MIN, DEBOUNCE_DROP):
                    if "fast_drop" not in self.extreme_flags:
                        print(f"[LYING LEG RAISE FAULT] Fast leg slam drop: spd={drop_spd:.1f}°/f", flush=True)
                    self.extreme_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (CONTINUOUS BOTTOM TURNAROUND + ZERO SWALLOWED REPS)
        # ---------------------------------------------------------
        started_this_frame = False
        leg_cue = f"only your {self.locked_side.lower()} (camera-facing) leg" if (REQUIRE_SINGLE_NEAR_LEG and self.locked_side) else "both legs together"

        if self.state == "LOCKED_FAULT":
            if is_setup_ready:
                self.unlock_frames += 1
                self.cnt["relift"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "RESTING", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = f"Reset complete! Raise {leg_cue} straight up to 90°."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and is_side_active and is_lying_horizontal:
                    self.locked_bent_anchor = min(self.locked_bent_anchor, raise_angle)
                    if self._step_debounce("relift", (raise_angle - self.locked_bent_anchor) >= LOCKED_BENT_RELIFT_DELTA and raise_angle > ASCENDING_START_ANGLE, DEBOUNCE_LOCKED_RELIFT):
                        self.locked_bent_anchor = None
                        self._start_new_raise(raise_angle, landmarks, seed_pre_rep=False)
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, raise_angle, knee_angle)

        is_full_top = confirmed_high_angle >= FULL_TOP_MIN_ANGLE

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "RESTING", 0
            if self.post_rep_timer == 0:
                self.current_feedback = f"Press lower back flat and raise {leg_cue} to 90°!"

        elif self.state == "RESTING":
            if not is_side_active or not is_lying_horizontal or stood_or_sat_up:
                self.cnt["asc_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES or (stood_or_sat_up and self.rest_exit_frames >= 4):
                    self.state, self.is_ready = "WAITING", False
                    self.ready_frames = self.rest_exit_frames = 0
                    self.locked_side = None
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Stepped away. Lie flat sideways on your back to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                if self._step_debounce("asc_start", raise_angle > ASCENDING_START_ANGLE, DEBOUNCE_ASCEND_START):
                    self._start_new_raise(raise_angle, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Raise legs upward smoothly to 90°..."

        elif self.state == "ASCENDING" and not started_this_frame:
            if is_full_top:
                self.top_reached, self.state, self.cnt["rev"] = True, "TOP", 0
                if self.post_rep_timer == 0 and "over_raise" not in self.extreme_flags:
                    self.current_feedback = "90° reached! Lower legs slowly with lower back pressed flat."
            elif self._step_debounce("rev", (self.max_raise_angle - raise_angle) > DESCENDING_TRIGGER_DELTA, DEBOUNCE_HALF_REP):
                self.state, self.desc_base_angle = "DESCENDING", self.max_raise_angle
                self.min_desc_angle = self.stall_trough_angle = raise_angle
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Incomplete raise! Lowering legs early..."
                print(f"[LYING LEG RAISE FAULT] Early reversal before 90°: max_angle={self.max_raise_angle:.1f}°", flush=True)

        elif self.state == "TOP" and (self.max_raise_angle - raise_angle) > TOP_DESCENDING_DELTA:
            self.state, self.desc_base_angle = "DESCENDING", self.max_raise_angle
            self.min_desc_angle = self.stall_trough_angle = raise_angle
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0 and "over_raise" not in self.extreme_flags:
                self.current_feedback = "Control the descent back to a low hover..."

        elif self.state == "DESCENDING":
            self.min_desc_angle = min(self.min_desc_angle, raise_angle)
            descended_enough = (self.desc_base_angle - self.min_desc_angle) >= MIN_DESCENT_FOR_PARTIAL_REP

            if not self.top_reached and not descended_enough and is_full_top:
                self.top_reached, self.state = True, "TOP"
                self.stall_frames = self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "90° reached! Lower legs slowly with lower back pressed flat."
            else:
                clean_turn = descended_enough and self.min_desc_angle <= REP_COMPLETE_ANGLE and (raise_angle - self.min_desc_angle) >= TURNAROUND_RISE_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                rebound_cond = descended_enough and REP_COMPLETE_ANGLE < self.min_desc_angle <= PARTIAL_BOTTOM_REBOUND_MAX_ANGLE and (raise_angle - self.min_desc_angle) > PARTIAL_BOTTOM_REBOUND_DELTA
                if self._step_debounce("rebound", rebound_cond, DEBOUNCE_BOTTOM_REBOUND):
                    self.full_return_bottom = False

                if descended_enough and not is_bottom_returned and not clean_turn:
                    if raise_angle <= self.stall_trough_angle - DESCENDING_STALL_PROGRESS_DEG:
                        self.stall_trough_angle, self.stall_frames = raise_angle, 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= DESCENDING_STALL_FRAMES:
                            self.full_return_bottom = False
                else:
                    self.stall_frames, self.stall_trough_angle = 0, raise_angle

        if self.rep_started and not started_this_frame and self.state in ("ASCENDING", "TOP", "DESCENDING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("RESTING", "ASCENDING", "TOP", "DESCENDING"):
            self.prev_raise_angle = raise_angle
            self.prev_ankle_y = an.y if ankle_reliable else None
            self.prev_knee = knee_angle if ankle_reliable else None
        else:
            self.prev_raise_angle = self.prev_ankle_y = self.prev_knee = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_bot = self._step_debounce("complete", self.rep_started and not started_this_frame and is_bottom_returned, DEBOUNCE_COMPLETE)
        turned_bot = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_return_bottom) and self.cnt.get("rebound", 0) >= DEBOUNCE_BOTTOM_REBOUND
        stalled = (not self.full_return_bottom) and self.stall_frames >= DESCENDING_STALL_FRAMES

        if self.rep_started and not started_this_frame and self.state in ("DESCENDING", "TOP", "ASCENDING") and (returned_bot or turned_bot or rebounded or stalled):
            if not self._is_real_attempt() and self.other_leg_stationary and self.is_side_view and self.is_lying_supine and self.full_return_bottom:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                self.state = "RESTING"
                return self._result("RESTING", 100, self.current_feedback, raise_angle, knee_angle)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_lying_supine:
                reason = "Bad rep: Stay lying flat on your back! Lie down to reset."
            elif REQUIRE_SINGLE_NEAR_LEG and not self.other_leg_stationary:
                reason = f"Bad rep: Only raise the {self.locked_side.lower()} (camera-facing) leg! Keep back leg down."
            elif not self.is_side_view:
                reason = "Bad rep: Stay sideways to camera! Lie flat to reset."
            elif not self.top_reached and not self.full_return_bottom:
                reason = "Bad rep: Half raise and did not lower legs back down! Use full range."
            elif not self.top_reached:
                reason = "Bad rep: Half rep! Raise legs all the way to 90 degrees before lowering."
            elif not self.full_return_bottom:
                reason = "Bad rep: Lower your legs all the way back down to a low hover!"
            elif "knee_bend" in self.extreme_flags:
                reason = "Bad rep: Knees bent too far! Keep your legs straight as you lift."
            elif "over_raise" in self.extreme_flags:
                reason = "Bad rep: Legs swung way past 90°! Stop at vertical and lower with control."
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI detected core arch or leg-raise posture breakdown.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            lost_setup = (not self.is_side_view) or (not self.is_lying_supine)
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[LYING LEG RAISE REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"max_angle={self.max_raise_angle:.1f}°, min_desc={self.min_desc_angle:.1f}°, "
                    f"min_knee={self.min_knee:.1f}°, max_arch={self.max_hip_lift:.2f}",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great 90° leg raise! Solid abdominal control.")
                print(
                    f"[LYING LEG RAISE REP #{rep_num} -> GOOD REP] {ml_str} | max_angle={self.max_raise_angle:.1f}°, "
                    f"min_desc={self.min_desc_angle:.1f}°, min_knee={self.min_knee:.1f}°, max_arch={self.max_hip_lift:.2f}",
                    flush=True,
                )

            # Never lock out continuous sets on form/ROM faults; only lock if side view/supine lost or mid-air stall
            self.pre_rep_buffer.clear()
            if lost_setup or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = raise_angle if (stalled and not lost_setup) else None
                self._reset_rep_tracking()
            elif (turned_bot or (reason is not None and rebounded)) and is_side_active and is_lying_horizontal:
                self._start_new_raise(raise_angle, landmarks, seed_pre_rep=False)
                self.prev_raise_angle = raise_angle
                self.prev_ankle_y = an.y if ankle_reliable else None
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "RESTING", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "RESTING" else int(60 + max(0.0, min(1.0, (raise_angle - REP_COMPLETE_ANGLE) / 55.0)) * 40)
        if not self.is_lying_supine: score -= 40
        if REQUIRE_SINGLE_NEAR_LEG and not self.other_leg_stationary: score -= 45
        if not self.is_side_view: score -= 35
        if not self.full_return_bottom: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.top_reached and self.state == "DESCENDING": score -= 30

        return self._result(self.state, max(0, score), self.current_feedback, raise_angle, knee_angle, self.top_reached)
