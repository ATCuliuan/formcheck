import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Bench-Dip Identity Guard (Straight-Leg Side View + Settled)
REQUIRE_STRAIGHT_LEGS = True
SETUP_MAX_SIDE_SPAN_RATIO = 0.48
ACTIVE_MAX_SIDE_SPAN_RATIO = 0.58
SETUP_MIN_ELBOW_ANGLE = 142.0
SETUP_MIN_THIGH_FORWARD_RATIO = 0.28
SETUP_MIN_WRIST_BELOW_SHOULDER = 0.40
SETUP_MAX_WRIST_HIP_Y_GAP = 0.48
SETUP_MAX_WRIST_IN_FRONT_OF_HIP = 0.18
SETUP_MAX_HIP_DRIFT_RATIO = 1.45
SETUP_MAX_TORSO_LEAN_DEG = 38.0
SETUP_MAX_SETTLE_VELOCITY = 0.065
SETUP_MIN_READY_FRAMES = 5
UNLOCK_RESET_FRAMES = 4
MIN_VISIBILITY = 0.35
LEG_VISIBILITY = 0.40
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_WRIST_SHIFT = 0.22
REST_EXIT_FRAMES = 10
PRE_REP_FRAMES = 5

# 2. Identity, Straight-Leg Guard & Aspect-Corrected Form Diagnostics / Extreme Safety Nets
MIN_STRAIGHT_LEG_KNEE_ANGLE = 138.0
MAX_WRIST_LIFT_DURING_REP = 0.26
MAX_WRIST_SLIDE_START_RATIO = 0.16
MAX_ELBOW_FORWARD_RATIO = 0.16
MIN_FACING_NOSE_OFFSET = 0.05

ADVISORY_SHRUG_FACTOR = 0.65
ADVISORY_MIN_NECK_RATIO = 0.10
EXTREME_SHRUG_FACTOR = 0.42
EXTREME_MIN_NECK_RATIO = 0.02
ADVISORY_HIP_DRIFT = 1.35
EXTREME_HIP_DRIFT = 1.70
ADVISORY_UPPER_ARM_RATIO = 0.36
EXTREME_UPPER_ARM_RATIO = 0.25
ADVISORY_TORSO_LEAN_DEG = 26.0
EXTREME_TORSO_LEAN_DEG = 42.0
EXTREME_MIN_SAFE_ELBOW = 46.0
EXTREME_SHOULDER_BELOW_ELBOW = 0.15

# 3. ROM, Small-Dip Detection & Continuous Turnaround
DESCENT_START_REL_ELBOW_DROP = 12.0
DESCENT_START_SHOULDER_DROP = 0.022
DESCENT_START_HIP_DROP = 0.020
DESCENT_START_DEEP_ELBOW_ANGLE = 134.0
DEBOUNCE_DESCENT_START = 3
MIN_VALID_REP_ELBOW_DROP = 12.0
MIN_VALID_REP_SHOULDER_DROP = 0.024
MIN_VALID_REP_HIP_DROP = 0.022
MIN_ATTEMPT_FRAMES = 6
BOTTOM_TARGET_ANGLE = 108.0
MIN_SHOULDER_DROP_FOR_DEPTH = 0.09
DEEP_DROP_ELBOW_MAX = 112.0
DEEP_DROP_SHOULDER_MIN = 0.32
ASCENDING_START_ANGLE = 110.0
ASCENDING_MIN_RISE_DELTA = 8.0
EARLY_REVERSAL_DELTA = 6.0
EARLY_REVERSAL_SHOULDER_RISE = 0.025
REP_COMPLETE_ANGLE = 144.0
TOP_RETURN_MARGIN_DEG = 7.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_DROP_DELTA = 8.0
DEBOUNCE_TURNAROUND = 2
MIN_ASCENT_FOR_PARTIAL_REP = 14.0
PARTIAL_TOP_REBOUND_MIN_ANGLE = 112.0
PARTIAL_TOP_REBOUND_DELTA = 10.0
DEBOUNCE_TOP_REBOUND = 3
ASCENDING_STALL_FRAMES = 24
ASCENDING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_REDROP_DELTA = 14.0
DEBOUNCE_LOCKED_REDROP = 3

# 4. ST-GCN Settings (Aspect-Ratio-Invariant 2D Sagittal Matching prepare_raw_video.py: tricep_dips)
ML_FAULT_CONFIDENCE_THRESHOLD = 0.70
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
TRICEP_DIPS_MASKED_JOINTS = (7, 11, 15, 19, 21, 22, 23, 24)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("shrug", "Bad rep: AI flagged shoulder shrugging! Push shoulders down away from your ears."),
    ("drift", "Bad rep: AI flagged hips drifting forward! Keep your back close to the chair."),
    ("lean", "Bad rep: AI flagged torso hunching! Keep your chest proud and upright."),
    ("flare", "Bad rep: AI flagged elbows flaring out! Point elbows straight back."),
)
EXTREME_SAFETY = (
    ("depth", "Bad rep: Dipped dangerously deep! Stop around 90 degrees to protect shoulders."),
    ("shrug", "Bad rep: Severe shoulder collapse! Press shoulders down away from your ears."),
    ("drift", "Bad rep: Hips way too far forward! Keep hips grazing close to the chair."),
    ("lean", "Bad rep: Severe torso hunch! Keep your chest lifted and torso upright."),
    ("flare", "Bad rep: Elbows flared way out wide! Point elbows straight back."),
)
GOOD_REMINDERS = (
    ("shrug", "Good rep! Reminder: Keep your shoulders pressed down away from your ears."),
    ("drift", "Good rep! Reminder: Keep hips grazing close to the chair."),
    ("lean", "Good rep! Reminder: Keep chest proud and torso upright."),
    ("flare", "Good rep! Reminder: Point your elbows straight back behind you."),
)


def _ema(prev, val, alpha=0.10):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class TricepsDipsTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = self.locked_bent_anchor = None
        self.setup_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Sit sideways on chair edge with legs straight, plant hands behind hips, and lock arms"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        candidates = (
            os.path.join("models", "tflite", "st_gcn_tricep_dips.tflite"),
            os.path.join("models", "tflite", "st_gcn_triceps_dips.tflite"),
        )
        for path in candidates:
            if os.path.exists(path):
                try:
                    self.interpreter = Interpreter(model_path=path)
                    self.interpreter.allocate_tensors()
                    self.input_details = self.interpreter.get_input_details()
                    self.output_details = self.interpreter.get_output_details()
                    print(f"[TRICEPS DIPS ST-GCN] Loaded {path} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
                    break
                except Exception as exc:
                    print(f"[TRICEPS DIPS ERROR] Failed to load {path}: {exc}", flush=True)
                    self.interpreter = None
        if self.interpreter is None:
            print(f"[TRICEPS DIPS ST-GCN] Model not found at {candidates}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.base_top_elbow = self.base_neck = self.base_wrist_x = self.base_wrist_y = self.base_shoulder_y = self.base_hip_y = None
        self.prev_setup_wrist = self.prev_setup_sh_y = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.depth_reached = False
        self.full_lockout_top = self.is_side_view = self.hands_planted = self.elbows_behind_torso = self.lower_body_straight = self.ml_ok = True
        self.rep_start_elbow = self.base_top_elbow if self.base_top_elbow is not None else 165.0
        self.min_elbow = self.min_knee = self.ascent_base_elbow = 180.0
        self.min_neck = 1.0
        self.max_sh_drop = self.max_hip_drop = self.max_hip_drift = self.max_torso_lean = self.max_asc_elbow = self.stall_peak_elbow = 0.0
        self.stall_frames = 0
        self.prev_elbow = self.prev_knee = None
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
            len(self.frame_buffer) >= MIN_ATTEMPT_FRAMES
            and (self.rep_start_elbow - self.min_elbow) >= MIN_VALID_REP_ELBOW_DROP
            and self.max_sh_drop >= MIN_VALID_REP_SHOULDER_DROP
            and self.max_hip_drop >= MIN_VALID_REP_HIP_DROP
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

        # Side-view far-leg occlusion lock: mirror camera-facing near knee & ankle onto occluded far leg
        near_is_right = (self.active_side == "RIGHT") if self.active_side is not None else (
            (landmarks[24].visibility + landmarks[26].visibility + landmarks[28].visibility)
            >= (landmarks[23].visibility + landmarks[25].visibility + landmarks[27].visibility)
        )
        for l_ntu, r_ntu, l_mp, r_mp in ((13, 17, 25, 26), (14, 18, 27, 28)):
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
        """Aspect-ratio-invariant 2D sagittal normalization (X/p90_thigh_dx, Y/p90_torso_dy, Z=0, keeps Head+Legs, mirror-invariant, clipped ±5.0) matching prepare_raw_video.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)

        kn_dx = float(np.mean(0.5 * (seq[:, 13, 0] + seq[:, 17, 0]) - seq[:, 0, 0]))
        head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
        facing_sign = (1.0 if kn_dx >= 0.0 else -1.0) if abs(kn_dx) >= 0.015 else (1.0 if head_dx >= 0.0 else -1.0)

        if facing_sign < 0.0:
            for l_i, r_i in LR_SWAP_PAIRS:
                tmp = seq[:, l_i, :].copy()
                seq[:, l_i, :] = seq[:, r_i, :]
                seq[:, r_i, :] = tmp

        mid_kn_x = 0.5 * (seq[:, 13, 0] + seq[:, 17, 0])
        scale_x = max(float(np.percentile(np.abs(mid_kn_x - seq[:, 0, 0]), 90)), 0.04)
        scale_y = max(float(np.percentile(np.abs(seq[:, 0, 1] - seq[:, 2, 1]), 90)), 0.05)

        seq[:, TRICEP_DIPS_MASKED_JOINTS, :] = 0.0
        norm_seq = np.zeros_like(seq, dtype=np.float32)
        for i in range(SEQUENCE_LENGTH):
            frame = seq[i]
            cx, cy = float(frame[2, 0]), float(frame[2, 1])
            for j in range(25):
                if np.any(frame[j] != 0.0):
                    norm_seq[i, j, 0] = np.clip(facing_sign * (frame[j, 0] - cx) / scale_x, -5.0, 5.0)
                    norm_seq[i, j, 1] = np.clip((frame[j, 1] - cy) / scale_y, -5.0, 5.0)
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
            n_span = float(np.mean(np.abs(seq[:, 4, 0] - seq[:, 8, 0])))
            n_wrx = float(np.mean(0.5 * (seq[:, 6, 0] + seq[:, 10, 0])))
            n_anx = float(np.mean(0.5 * (seq[:, 14, 0] + seq[:, 18, 0])))
            n_nk = float(np.percentile(seq[:, 2, 1] - seq[:, 3, 1], 10))
            print(f"[TRICEPS DIPS ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f} | in_span={n_span:.2f}, in_wrX={n_wrx:+.2f}, in_anX={n_anx:+.2f}, in_nk={n_nk:+.2f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[TRICEPS DIPS ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_dip(self, elbow, sh_drop, hip_drop, hip_drift, torso_lean, landmarks, seed_pre_rep=True):
        p_el, p_kn = self.prev_elbow, self.prev_knee
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_elbow, self.prev_knee = p_el, p_kn
        self.state, self.rep_started = "DESCENDING", True
        self.rep_start_elbow = max(
            self.base_top_elbow if self.base_top_elbow is not None else elbow,
            p_el if p_el is not None else elbow,
        )
        self.min_elbow = max(elbow, p_el) if p_el is not None else elbow
        self.max_sh_drop = max(0.0, sh_drop)
        self.max_hip_drop = max(0.0, hip_drop)
        self.max_hip_drift = hip_drift
        self.max_torso_lean = torso_lean
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, elbow=0.0, knee=0.0, drift=0.0, lean=0.0, depth=False):
        return {
            "exercise": "Triceps Dips",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "elbow_angle": round(elbow, 1),
            "knee_angle": round(knee, 1),
            "hip_drift": round(drift, 2),
            "torso_lean": round(lean, 1),
            "depth_reached": depth,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        PL = self.mp_pose.PoseLandmark
        nose = landmarks[PL.NOSE.value]
        l_ear, r_ear = landmarks[PL.LEFT_EAR.value], landmarks[PL.RIGHT_EAR.value]
        l_core = (
            landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.LEFT_ELBOW.value],
            landmarks[PL.LEFT_WRIST.value], landmarks[PL.LEFT_HIP.value],
        )
        r_core = (
            landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_ELBOW.value],
            landmarks[PL.RIGHT_WRIST.value], landmarks[PL.RIGHT_HIP.value],
        )
        l_sh, l_el, l_wr, l_hip = l_core
        r_sh, r_el, r_wr, r_hip = r_core
        l_kn, r_kn = landmarks[PL.LEFT_KNEE.value], landmarks[PL.RIGHT_KNEE.value]
        l_an, r_an = landmarks[PL.LEFT_ANKLE.value], landmarks[PL.RIGHT_ANKLE.value]
        l_vis_min, r_vis_min = min(p.visibility for p in l_core), min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce (survives 1-frame blinks without wiping frame_buffer)
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow = self.prev_knee = self.prev_setup_wrist = self.prev_setup_sh_y = None
            self.cnt["desc_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.depth_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Finish locking out at the top before stepping out of view!"
                    print(f"[TRICEPS DIPS REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | {ml_str}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.setup_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = self.active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Step back: Full side profile must be visible")

        self.out_of_view_frames = 0

        # Active-side lock across full 6-joint side profile (keeps camera-facing near leg locked!)
        if not self.rep_started or self.active_side is None:
            r_side_vis = sum(p.visibility for p in (*r_core, r_kn, r_an))
            l_side_vis = sum(p.visibility for p in (*l_core, l_kn, l_an))
            new_side = "RIGHT" if r_side_vis >= l_side_vis else "LEFT"
            if self.active_side is not None and new_side != self.active_side:
                self.prev_elbow = self.prev_knee = self.prev_setup_wrist = self.prev_setup_sh_y = None
            self.active_side = new_side
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side = "LEFT"
            self.prev_elbow = self.prev_knee = self.prev_setup_wrist = self.prev_setup_sh_y = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side = "RIGHT"
            self.prev_elbow = self.prev_knee = self.prev_setup_wrist = self.prev_setup_sh_y = None

        ear, (sh, el, wr, hip), kn, an = (r_ear, r_core, r_kn, r_an) if self.active_side == "RIGHT" else (l_ear, l_core, l_kn, l_an)

        # Core side-view kinematics + aspect-ratio-corrected hip_drift & torso_lean
        elbow = calculate_angle(sh, el, wr)
        torso_h = max(abs(sh.y - hip.y), 0.16)
        kn_vis = kn.visibility >= LEG_VISIBILITY and 0.0 <= kn.y <= 1.05
        an_vis = an.visibility >= LEG_VISIBILITY and 0.0 <= an.y <= 1.05
        knee = calculate_angle(hip, kn, an) if (kn_vis and an_vis) else None

        thigh_dx = max(abs(kn.x - hip.x), 0.06) if kn_vis else torso_h
        x_scale = thigh_dx if (kn_vis and abs(kn.x - hip.x) >= 0.06) else torso_h

        span_ratio = abs(l_sh.x - r_sh.x) / torso_h
        is_side_setup = span_ratio <= SETUP_MAX_SIDE_SPAN_RATIO
        is_side_active = span_ratio <= ACTIVE_MAX_SIDE_SPAN_RATIO

        confirmed_low_elbow = max(elbow, self.prev_elbow) if (self.rep_started and self.prev_elbow is not None) else elbow
        confirmed_low_knee = (
            max(knee, self.prev_knee)
            if (self.rep_started and knee is not None and self.prev_knee is not None)
            else knee
        )

        nose_dx = (nose.x - sh.x) / torso_h
        kn_dir_dx = (kn.x - hip.x) if kn_vis else 0.0
        facing_known = (kn_vis and abs(kn_dir_dx) >= 0.02) or (nose.visibility >= MIN_VISIBILITY and abs(nose_dx) >= MIN_FACING_NOSE_OFFSET)
        facing_dir = (1.0 if kn_dir_dx >= 0.0 else -1.0) if (kn_vis and abs(kn_dir_dx) >= 0.02) else (1.0 if nose_dx >= 0.0 else -1.0)

        elbow_fwd = ((el.x - sh.x) * facing_dir) / x_scale if facing_known else 0.0
        hip_drift = abs(hip.x - wr.x) / x_scale
        # Forward hunch only (positive when shoulders lean forward past hips; natural backward top-lockout tilt is 0° hunch!)
        fwd_dx = max(0.0, (sh.x - hip.x) * facing_dir) if facing_known else abs(sh.x - hip.x)
        torso_lean = math.degrees(math.atan2(fwd_dx / (x_scale / 0.88), 1.0)) if (kn_vis and abs(kn.x - hip.x) >= 0.06) else math.degrees(math.atan2(fwd_dx, torso_h))
        neck_ratio = ((sh.y - ear.y) / torso_h) if ear.visibility >= MIN_VISIBILITY else None
        upper_arm_ratio = math.hypot(sh.x - el.x, sh.y - el.y) / torso_h
        sh_below_el = (sh.y - el.y) / torso_h

        # Bench dip pose identity + clean stood_up quit detection (0 phantom Bad Reps!)
        hands_below_sh = (wr.y - sh.y) / torso_h >= SETUP_MIN_WRIST_BELOW_SHOULDER
        wrists_at_bench = (abs(wr.y - hip.y) / torso_h) <= SETUP_MAX_WRIST_HIP_Y_GAP
        wrists_behind_hips = (((wr.x - hip.x) * facing_dir) / x_scale <= SETUP_MAX_WRIST_IN_FRONT_OF_HIP) if facing_known else True

        if kn_vis:
            hip_flex = calculate_angle(sh, hip, kn)
            thigh_fwd = (((kn.x - hip.x) * facing_dir) if facing_known else abs(kn.x - hip.x)) / torso_h
            an_fwd = ((((an.x - hip.x) * facing_dir) if facing_known else abs(an.x - hip.x)) / torso_h) if an_vis else thigh_fwd
            # Straight-leg bench dips form a reverse diagonal (hip_flex 155°-180°) with legs projecting far forward!
            # Standing upright stacks knees/ankles vertically underneath hips (tiny thigh_fwd & an_fwd).
            stood_up = hip_flex > 152.0 and thigh_fwd < 0.25 and an_fwd < 0.35 and (not an_vis or (an.y - hip.y) / torso_h > 0.85)
            in_dip_hip_pose = (not stood_up) and thigh_fwd >= SETUP_MIN_THIGH_FORWARD_RATIO
        else:
            in_dip_hip_pose, stood_up = True, False

        legs_straight_setup = (not REQUIRE_STRAIGHT_LEGS) or (knee is None) or (knee >= MIN_STRAIGHT_LEG_KNEE_ANGLE)

        # Relative displacement from resting baselines
        wrist_lift = (self.base_wrist_y - wr.y) / torso_h if self.base_wrist_y is not None else 0.0
        wrist_drift = math.hypot(wr.x - self.base_wrist_x, wr.y - self.base_wrist_y) / torso_h if self.base_wrist_x is not None else 0.0
        sh_drop = (sh.y - self.base_shoulder_y) / torso_h if self.base_shoulder_y is not None else 0.0
        hip_drop = (hip.y - self.base_hip_y) / torso_h if self.base_hip_y is not None else 0.0

        # Stillness lock during setup
        if self.prev_setup_side != self.active_side:
            self.prev_setup_wrist = self.prev_setup_sh_y = None
            self.prev_setup_side = self.active_side

        if self.prev_setup_wrist is not None and self.prev_setup_sh_y is not None:
            wr_vel = math.hypot(wr.x - self.prev_setup_wrist[0], wr.y - self.prev_setup_wrist[1]) / torso_h
            sh_vel = abs(sh.y - self.prev_setup_sh_y) / torso_h
            settled = wr_vel <= SETUP_MAX_SETTLE_VELOCITY and sh_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_wrist, self.prev_setup_sh_y = (wr.x, wr.y), sh.y

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Straight-Leg Bench Dip Support + Settled)
        # ---------------------------------------------------------
        top_return_thresh = max(REP_COMPLETE_ANGLE, self.base_top_elbow - TOP_RETURN_MARGIN_DEG) if self.base_top_elbow is not None else REP_COMPLETE_ANGLE
        is_arm_lockout = elbow >= top_return_thresh
        is_dip_pose = (
            is_side_setup and in_dip_hip_pose and legs_straight_setup
            and hands_below_sh and wrists_at_bench and wrists_behind_hips
            and elbow >= SETUP_MIN_ELBOW_ANGLE and hip_drift <= SETUP_MAX_HIP_DRIFT_RATIO
            and torso_lean <= SETUP_MAX_TORSO_LEAN_DEG and (not stood_up)
        )

        if is_dip_pose:
            self.setup_frames = (self.setup_frames + 1) if (self.is_ready or settled) else max(0, self.setup_frames - 1)
            at_top = self.base_top_elbow is None or elbow >= (self.base_top_elbow - 5.0)
            if not self.rep_started and (not self.is_ready or (at_top and settled)):
                self.base_top_elbow = _ema(self.base_top_elbow, elbow, 0.10)
                if neck_ratio is not None and neck_ratio > 0.05:
                    self.base_neck = _ema(self.base_neck, neck_ratio, 0.10)
                if self.base_wrist_y is None or self.state in ("WAITING", "LOCKED_FAULT") or wrist_drift < 0.12:
                    a = 0.15 if (self.base_wrist_y is None or self.state in ("WAITING", "LOCKED_FAULT")) else 0.08
                    self.base_wrist_x = _ema(self.base_wrist_x, wr.x, a)
                    self.base_wrist_y = _ema(self.base_wrist_y, wr.y, a)
                    self.base_shoulder_y = _ema(self.base_shoulder_y, sh.y, a)
                    self.base_hip_y = _ema(self.base_hip_y, hip.y, a)
            if self.setup_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.setup_frames = max(0, self.setup_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Turn sideways to the camera (side view required)"
            elif not in_dip_hip_pose:
                fb = "Sit on chair/bench edge with legs straight out in front to begin"
            elif not legs_straight_setup:
                fb = "Extend your legs straight out in front (do not bend knees)"
            elif not (hands_below_sh and wrists_at_bench and wrists_behind_hips):
                fb = "Plant hands on the chair edge behind/beside your hips"
            elif elbow < SETUP_MIN_ELBOW_ANGLE:
                fb = "Press your arms straight at the top to begin"
            elif hip_drift > SETUP_MAX_HIP_DRIFT_RATIO:
                fb = "Scoot your hips closer to the chair edge to begin"
            elif torso_lean > SETUP_MAX_TORSO_LEAN_DEG:
                fb = "Lift your chest upright to begin"
            else:
                fb = "Hold steady in starting dip position..."
            return self._result("WAITING", 0, fb, elbow, knee or 0.0, hip_drift, torso_lean)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("DESCENDING", "BOTTOM", "ASCENDING"):
            self.min_elbow = min(self.min_elbow, confirmed_low_elbow)
            self.max_sh_drop = max(self.max_sh_drop, sh_drop)
            self.max_hip_drop = max(self.max_hip_drop, hip_drop)
            self.max_hip_drift = max(self.max_hip_drift, hip_drift)
            self.max_torso_lean = max(self.max_torso_lean, torso_lean)
            if confirmed_low_knee is not None:
                self.min_knee = min(self.min_knee, confirmed_low_knee)
            if neck_ratio is not None:
                self.min_neck = min(self.min_neck, neck_ratio)

            # Clean abort when user stands up to walk to laptop and press 'q' (0 phantom Bad Reps!)
            if self._step_debounce("stand_abort", stood_up, 4):
                self.state, self.is_ready = "WAITING", False
                self.setup_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = None
                self._clear_baselines()
                self._reset_rep_tracking()
                self.current_feedback = "Stood up. Set hands on chair with straight legs to resume."
                return self._result("WAITING", 0, self.current_feedback, elbow, knee or 0.0, hip_drift, torso_lean)

            if self._step_debounce("side", not is_side_active, 4):
                if self.is_side_view:
                    print(f"[TRICEPS DIPS FAULT] Lost side view: ratio={span_ratio:.2f}", flush=True)
                self.is_side_view = False

            if self._step_debounce("hand_lift", (not stood_up) and (wrist_lift > MAX_WRIST_LIFT_DURING_REP or wr.y < sh.y), 4):
                if self.hands_planted:
                    print(f"[TRICEPS DIPS FAULT] Wrists lifted off chair: lift={wrist_lift:.2f}", flush=True)
                self.hands_planted = False

            if self._step_debounce("elbow_fwd", facing_known and confirmed_low_elbow < 125.0 and elbow_fwd > MAX_ELBOW_FORWARD_RATIO, 5):
                if self.elbows_behind_torso:
                    print(f"[TRICEPS DIPS FAULT] Elbows bent forward in front of torso! fwd={elbow_fwd:.2f}", flush=True)
                self.elbows_behind_torso = False

            if self._step_debounce("leg_bend", REQUIRE_STRAIGHT_LEGS and confirmed_low_knee is not None and confirmed_low_knee < MIN_STRAIGHT_LEG_KNEE_ANGLE, 3):
                if self.lower_body_straight:
                    print(f"[TRICEPS DIPS FAULT] Lower body bent (knees bent): knee={confirmed_low_knee:.1f}° (min={MIN_STRAIGHT_LEG_KNEE_ANGLE}°)", flush=True)
                self.lower_body_straight = False

            mild_shrug = neck_ratio is not None and (
                (self.base_neck is not None and neck_ratio < self.base_neck * ADVISORY_SHRUG_FACTOR) or neck_ratio < ADVISORY_MIN_NECK_RATIO
            )
            severe_shrug = neck_ratio is not None and (
                (self.base_neck is not None and neck_ratio < self.base_neck * EXTREME_SHRUG_FACTOR) or neck_ratio < EXTREME_MIN_NECK_RATIO
            )
            if self._step_debounce("m_shrug", mild_shrug, 4): self.mild_flags.add("shrug")
            if self._step_debounce("x_shrug", severe_shrug, 5): self.extreme_flags.add("shrug")
            if self._step_debounce("m_drift", hip_drift > ADVISORY_HIP_DRIFT, 4): self.mild_flags.add("drift")
            if self._step_debounce("x_drift", hip_drift > EXTREME_HIP_DRIFT, 5): self.extreme_flags.add("drift")
            if self._step_debounce("m_flare", confirmed_low_elbow < 130.0 and upper_arm_ratio < ADVISORY_UPPER_ARM_RATIO, 4): self.mild_flags.add("flare")
            if self._step_debounce("x_flare", confirmed_low_elbow < 130.0 and upper_arm_ratio < EXTREME_UPPER_ARM_RATIO, 5): self.extreme_flags.add("flare")
            if self._step_debounce("m_lean", torso_lean > ADVISORY_TORSO_LEAN_DEG, 4): self.mild_flags.add("lean")
            if self._step_debounce("x_lean", torso_lean > EXTREME_TORSO_LEAN_DEG, 5): self.extreme_flags.add("lean")
            if self._step_debounce("x_depth", confirmed_low_elbow < EXTREME_MIN_SAFE_ELBOW or sh_below_el > EXTREME_SHOULDER_BELOW_ELBOW, 5):
                self.extreme_flags.add("depth")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (PHASE SEGMENTATION, SMALL DIPS & TURNAROUND)
        # ---------------------------------------------------------
        started_this_frame = False
        elbow_drop = (self.base_top_elbow - elbow) if self.base_top_elbow is not None else 0.0
        wrists_anchored = (
            wrist_lift <= MAX_WRIST_LIFT_DURING_REP and wrist_drift <= MAX_WRIST_SLIDE_START_RATIO
            and hands_below_sh and wrists_behind_hips
        )
        corroborated_dip = wrists_anchored and in_dip_hip_pose and (not stood_up) and (
            (elbow_drop >= DESCENT_START_REL_ELBOW_DROP and sh_drop >= DESCENT_START_SHOULDER_DROP and hip_drop >= DESCENT_START_HIP_DROP)
            or (elbow <= DESCENT_START_DEEP_ELBOW_ANGLE and sh_drop >= DESCENT_START_SHOULDER_DROP)
        )

        if self.state == "LOCKED_FAULT":
            if is_dip_pose:
                self.unlock_frames += 1
                self.cnt["redrop"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "RESTING", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Keep legs straight and lower hips straight down."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and is_side_active and in_dip_hip_pose and wrists_anchored and (not stood_up):
                    self.locked_bent_anchor = max(self.locked_bent_anchor, elbow)
                    if self._step_debounce("redrop", (self.locked_bent_anchor - elbow) >= LOCKED_BENT_REDROP_DELTA, DEBOUNCE_LOCKED_REDROP):
                        self.locked_bent_anchor = None
                        self._start_new_dip(elbow, sh_drop, hip_drop, hip_drift, torso_lean, landmarks, seed_pre_rep=False)
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, elbow, knee or 0.0, hip_drift, torso_lean)

        is_full_depth = (
            (confirmed_low_elbow <= BOTTOM_TARGET_ANGLE and sh_drop >= MIN_SHOULDER_DROP_FOR_DEPTH)
            or (confirmed_low_elbow <= DEEP_DROP_ELBOW_MAX and sh_drop >= DEEP_DROP_SHOULDER_MIN)
        )

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "RESTING", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Ready! Lower slowly straight down along the chair."

        elif self.state == "RESTING":
            left_pose = (
                stood_up or abs(wrist_lift) > REST_EXIT_WRIST_SHIFT or wrist_drift > REST_EXIT_WRIST_SHIFT
                or not hands_below_sh or not wrists_behind_hips or not in_dip_hip_pose or not is_side_active
            )
            if left_pose:
                self.cnt["desc_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES or (stood_up and self.rest_exit_frames >= 4):
                    self.state, self.is_ready, self.setup_frames, self.rest_exit_frames = "WAITING", False, 0, 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Position changed. Set hands on chair with straight legs to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                # Allows starting dip even if user bends knees right before descending so bent-knee cheats are caught!
                if self._step_debounce("desc_start", corroborated_dip, DEBOUNCE_DESCENT_START):
                    self._start_new_dip(elbow, sh_drop, hip_drop, hip_drift, torso_lean, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Lower under control, elbows straight back..."

        elif self.state == "DESCENDING" and not started_this_frame:
            if is_full_depth:
                self.depth_reached, self.state, self.cnt["rev"] = True, "BOTTOM", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Good depth! Press back up smoothly."
            elif self._step_debounce(
                "rev",
                (elbow - self.min_elbow) >= EARLY_REVERSAL_DELTA or (self.max_sh_drop - sh_drop) >= EARLY_REVERSAL_SHOULDER_RISE,
                3,
            ):
                self.state = "ASCENDING"
                self.ascent_base_elbow = self.min_elbow
                self.max_asc_elbow = self.stall_peak_elbow = elbow
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                self.current_feedback = "Half rep: Going up before reaching full dip depth!"
                print(f"[TRICEPS DIPS FAULT] Early reversal before depth: min_elbow={self.min_elbow:.1f}°, sh_drop={self.max_sh_drop:.2f}", flush=True)

        elif self.state == "BOTTOM" and elbow > ASCENDING_START_ANGLE and (elbow - self.min_elbow) >= ASCENDING_MIN_RISE_DELTA:
            self.state = "ASCENDING"
            self.ascent_base_elbow = self.min_elbow
            self.max_asc_elbow = self.stall_peak_elbow = elbow
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Drive up through your palms to full lockout..."

        elif self.state == "ASCENDING":
            confirmed_high_elbow = min(elbow, self.prev_elbow) if self.prev_elbow is not None else elbow
            self.max_asc_elbow = max(self.max_asc_elbow, confirmed_high_elbow)
            ascended_enough = (self.max_asc_elbow - self.ascent_base_elbow) >= MIN_ASCENT_FOR_PARTIAL_REP
            if not self.depth_reached and not ascended_enough and is_full_depth:
                self.depth_reached, self.state, self.stall_frames = True, "BOTTOM", 0
                self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Good depth! Press back up smoothly."
            else:
                clean_turn = (
                    self.max_asc_elbow >= top_return_thresh
                    and (self.max_asc_elbow - elbow) >= TURNAROUND_DROP_DELTA
                    and sh_drop >= DESCENT_START_SHOULDER_DROP
                )
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                rebound_cond = (
                    ascended_enough
                    and PARTIAL_TOP_REBOUND_MIN_ANGLE <= self.max_asc_elbow < top_return_thresh
                    and (self.max_asc_elbow - elbow) > PARTIAL_TOP_REBOUND_DELTA
                )
                if self._step_debounce("rebound", rebound_cond, DEBOUNCE_TOP_REBOUND):
                    self.full_lockout_top = False

                if ascended_enough and not is_arm_lockout and not clean_turn:
                    if elbow >= self.stall_peak_elbow + ASCENDING_STALL_PROGRESS_DEG:
                        self.stall_peak_elbow, self.stall_frames = elbow, 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= ASCENDING_STALL_FRAMES:
                            self.full_lockout_top = False
                else:
                    self.stall_frames, self.stall_peak_elbow = 0, elbow

        if self.rep_started and not started_this_frame and self.state in ("DESCENDING", "BOTTOM", "ASCENDING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("RESTING", "DESCENDING", "BOTTOM", "ASCENDING"):
            self.prev_elbow, self.prev_knee = elbow, knee
        else:
            self.prev_elbow = self.prev_knee = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_top = self._step_debounce("complete", self.rep_started and not started_this_frame and is_arm_lockout and (not stood_up) and in_dip_hip_pose, DEBOUNCE_COMPLETE)
        turned_top = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_lockout_top) and self.cnt.get("rebound", 0) >= DEBOUNCE_TOP_REBOUND
        stalled = (not self.full_lockout_top) and self.stall_frames >= ASCENDING_STALL_FRAMES
        aborted_lift = (not self.hands_planted) and self.cnt.get("hand_lift", 0) >= 4

        if (
            self.rep_started and not started_this_frame
            and self.state in ("ASCENDING", "BOTTOM", "DESCENDING")
            and (returned_top or turned_top or rebounded or stalled or aborted_lift)
        ):
            if not self._is_real_attempt() and self.is_side_view and self.hands_planted and self.lower_body_straight and self.full_lockout_top:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                self.state = "RESTING"
                return self._result("RESTING", 100, self.current_feedback, elbow, knee or 0.0, hip_drift, torso_lean)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Keep a side profile to the camera! Hold top to reset."
            elif not self.hands_planted:
                reason = "Bad rep: Keep hands planted on the chair and complete the dip!"
            elif not self.elbows_behind_torso:
                reason = "Bad rep: Bend elbows backward behind your body, not forward!"
            elif not self.depth_reached and not self.full_lockout_top:
                reason = "Bad rep: Half dip and no full lockout! Lower to 90° and lock out at the top."
            elif not self.depth_reached:
                reason = "Bad rep: Half rep! Lower deeper until elbows approach 90 degrees."
            elif not self.full_lockout_top:
                reason = "Bad rep: Press all the way up to straight-arm lockout at the top!"
            elif not self.lower_body_straight:
                reason = "Bad rep: Keep your lower body straight! Extend your legs straight without bending knees."
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged poor dip posture or shoulder breakdown.")

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            lost_setup = (not self.is_side_view) or (not self.hands_planted)
            elbow_drop_total = self.rep_start_elbow - self.min_elbow
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[TRICEPS DIPS REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_elbow={self.min_elbow:.1f}° (drop={elbow_drop_total:.1f}°), sh_drop={self.max_sh_drop:.2f}, "
                    f"min_knee={self.min_knee:.1f}°, drift={self.max_hip_drift:.2f}, lean={self.max_torso_lean:.1f}°",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great Triceps Dip! Clean depth, straight lower body, and shoulder control.")
                print(
                    f"[TRICEPS DIPS REP #{rep_num} -> GOOD REP] {ml_str} | min_elbow={self.min_elbow:.1f}°, "
                    f"sh_drop={self.max_sh_drop:.2f}, min_knee={self.min_knee:.1f}°, drift={self.max_hip_drift:.2f}, lean={self.max_torso_lean:.1f}°",
                    flush=True,
                )

            # Never lock out continuous dips on form/ROM faults; only lock if setup lost or stalled mid-ascent
            self.pre_rep_buffer.clear()
            if lost_setup or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = elbow if (stalled and not lost_setup) else None
                self._reset_rep_tracking()
            elif (turned_top or (reason is not None and rebounded)) and is_side_active and in_dip_hip_pose and wrists_anchored and (not stood_up):
                self._start_new_dip(elbow, sh_drop, hip_drop, hip_drift, torso_lean, landmarks, seed_pre_rep=False)
                self.prev_elbow, self.prev_knee = elbow, knee
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "RESTING", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "RESTING" else int(60 + max(0.0, min(1.0, (REP_COMPLETE_ANGLE - elbow) / 50.0)) * 40)
        if not self.is_side_view: score -= 35
        if not self.hands_planted: score -= 35
        if not self.elbows_behind_torso: score -= 35
        if not self.lower_body_straight: score -= 35
        if not self.full_lockout_top: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.depth_reached and self.state == "ASCENDING": score -= 30

        return self._result(self.state, max(0, score), self.current_feedback, elbow, knee or 0.0, hip_drift, torso_lean, self.depth_reached)
