import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Side View, Hands on Chest, Standing Tall + Settled)
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.45
SETUP_MAX_HIP_SPAN_RATIO = 0.42
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.56
ACTIVE_MAX_HIP_SPAN_RATIO = 0.52
SETUP_KNEE_MIN_ANGLE = 150.0
SETUP_HIP_MIN_ANGLE = 145.0
SETUP_MAX_SETTLE_VELOCITY = 0.050
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 4
MIN_VISIBILITY = 0.35
EAR_VISIBILITY = 0.35
WRIST_VISIBILITY = 0.35
FOOT_VISIBILITY = 0.40
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 14
PRE_REP_FRAMES = 5

# 2. Hands-on-Chest Identity Guard & Scale-Invariant Form Diagnostics
# Enforces bent elbows + wrists kept close to chest (catches BOTH straight arms in front and dropped arms in 16:9 side view)
MAX_HAND_CHEST_TOUCH_RATIO = 0.45
MAX_CHEST_ELBOW_ANGLE = 135.0
MAX_HAND_CHEST_RATIO = 0.62
MAX_WRIST_FWD_REACH_RATIO = 0.48
DEBOUNCE_HANDS_CHEST = 4
ADVISORY_TORSO_FORWARD_TILT = 40.0
EXTREME_TORSO_FORWARD_TILT = 46.0
ADVISORY_MIN_SPINE_ANGLE = 122.0
EXTREME_MIN_SPINE_ANGLE = 108.0
ADVISORY_HEEL_LIFT_RATIO = 0.07
EXTREME_HEEL_LIFT_RATIO = 0.11
ADVISORY_FOOT_STAGGER_RATIO = 0.45
MAX_HIP_ANGLE_AT_BOTTOM = 122.0
ADVISORY_DROP_SPEED_MAX = 24.0
ADVISORY_HIP_DROP_SPEED_MIN = 0.08

# 3. Squat Depth, Attempt Gate, Half-Rep, Rebound & Turnaround Thresholds
DESCENDING_START_KNEE_ANGLE = 142.0
DEBOUNCE_DESCENT_START = 3
MIN_VALID_REP_FLEXION_ANGLE = 134.0
MIN_ATTEMPT_FRAMES = 6
FULL_DEPTH_MAX_KNEE_ANGLE = 92.0
PARALLEL_HIP_KNEE_Y_RATIO = 0.08
HALF_DEPTH_MAX_KNEE_ANGLE = 132.0
ASCENDING_START_KNEE_ANGLE = 100.0
ASCENDING_MIN_RISE_DELTA = 8.0
EARLY_REVERSAL_DELTA = 10.0
REP_COMPLETE_KNEE_ANGLE = 150.0
REP_COMPLETE_HIP_ANGLE = 145.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_DROP_DELTA = 10.0
DEBOUNCE_TURNAROUND = 2
MIN_ASCENT_FOR_PARTIAL_REP = 20.0
PARTIAL_TOP_REBOUND_MIN_ANGLE = 118.0
PARTIAL_TOP_REBOUND_DELTA = 12.0
PARTIAL_TOP_REBOUND_DROP_MIN = 0.06
DEBOUNCE_TOP_REBOUND = 3
ASCENDING_STALL_FRAMES = 26
ASCENDING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_RESQUAT_DELTA = 14.0
DEBOUNCE_LOCKED_RESQUAT = 3

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 4
DEBOUNCE_DIAG = 4
DEBOUNCE_EXTREME = 4
DEBOUNCE_HEEL = 2
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 4

ML_FAULT_CONFIDENCE_THRESHOLD = 0.68
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
SQUAT_MASKED_JOINTS = (5, 6, 7, 9, 10, 11, 20, 21, 22, 23, 24)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("torso_lean", "Bad rep: AI flagged chest collapsing forward! Keep your chest proud."),
    ("spine_round", "Bad rep: AI flagged spine rounding! Keep your back neutral and eyes forward."),
    ("heel_lift", "Bad rep: AI flagged heels lifting! Keep your weight grounded through midfoot."),
)
EXTREME_SAFETY = (
    ("torso_lean", "Bad rep: Chest leaned too far forward! Keep torso upright and chest proud."),
    ("spine_round", "Bad rep: Severe spine rounding! Keep your spine neutral and look straight ahead."),
    ("heel_lift", "Bad rep: Heels lifted off the floor! Drive through your heels and midfoot."),
)
GOOD_REMINDERS = (
    ("torso_lean", "Good rep! Reminder: Keep your chest slightly more upright at the bottom."),
    ("spine_round", "Good rep! Reminder: Keep your head neutral and spine tall."),
    ("heel_lift", "Good rep! Reminder: Keep your heels planted flat on the floor."),
    ("feet", "Good rep! Reminder: Keep both feet aligned evenly."),
    ("fast_drop", "Good rep! Reminder: Control your descent a little slower into the squat."),
)


def _ema(prev, val, alpha=0.10):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class SquatTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = self.locked_bent_anchor = None
        self.standing_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Stand sideways to camera with hands on your chest"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_squat.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[SQUAT ST-GCN] Loaded {model_path} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[SQUAT ST-GCN] Failed to load {model_path}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[SQUAT ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.baseline_heel_y = self.baseline_heel_toe_dy = None
        self.prev_setup_sh = self.prev_setup_hip = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.depth_reached = self.half_depth_reached = self.hip_hinged_back = False
        self.full_lockout_top = self.is_side_view = self.hands_on_chest = self.ml_ok = True
        self.min_knee = self.min_hip = self.min_spine = self.ascent_base_knee = 180.0
        self.max_torso_tilt = self.max_heel_lift = self.max_asc_knee = self.stall_peak_knee = 0.0
        self.min_asc_hip_y = 1.0
        self.stall_frames = 0
        self.prev_knee = self.prev_hip_y = None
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
        return self.min_knee <= MIN_VALID_REP_FLEXION_ANGLE and len(self.frame_buffer) >= MIN_ATTEMPT_FRAMES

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

        # Side-view far-leg occlusion guard: mirror near knee/ankle/toe if far leg is occluded
        for l_ntu, r_ntu, l_mp, r_mp in ((13, 17, 25, 26), (14, 18, 27, 28), (15, 19, 31, 32)):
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
        """Canonical 2D sagittal torso normalization (90th-pct torso scale, Z=0, mirror-invariant, clipped ±5.0) matching prepare_raw_video.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)

        kn_dx = float(np.mean(0.5 * (seq[:, 13, 0] + seq[:, 17, 0]) - seq[:, 0, 0]))
        toe_dx = float(np.mean(0.5 * (seq[:, 15, 0] + seq[:, 19, 0]) - 0.5 * (seq[:, 14, 0] + seq[:, 18, 0])))
        head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
        cue = kn_dx + 0.5 * toe_dx
        facing_sign = (1.0 if cue >= 0.0 else -1.0) if abs(cue) >= 0.015 else (1.0 if head_dx >= 0.0 else -1.0)

        if facing_sign < 0.0:
            for l_i, r_i in LR_SWAP_PAIRS:
                tmp = seq[:, l_i, :].copy()
                seq[:, l_i, :] = seq[:, r_i, :]
                seq[:, r_i, :] = tmp

        torso_lens = np.linalg.norm(seq[:, 0, :2] - seq[:, 2, :2], axis=1)
        scale = max(float(np.percentile(torso_lens, 90)), 0.05)

        seq[:, SQUAT_MASKED_JOINTS, :] = 0.0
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
            print(f"[SQUAT ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[SQUAT ST-GCN] Inference error: {exc}", flush=True)
            return None, None

    def _start_new_squat(self, knee_angle, hip_angle, torso_tilt, spine_angle, ear_vis, landmarks, seed_pre_rep=True):
        p_kn, p_hy = self.prev_knee, self.prev_hip_y
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_knee, self.prev_hip_y = p_kn, p_hy
        self.state, self.rep_started = "DESCENDING", True
        self.min_knee = max(knee_angle, p_kn) if p_kn is not None else knee_angle
        self.min_hip = hip_angle
        self.max_torso_tilt = torso_tilt
        self.min_spine = spine_angle if ear_vis else 180.0
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, knee=0.0, depth=False):
        return {
            "exercise": "Squat",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "knee_angle": round(knee, 1),
            "depth_reached": depth,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        PL = self.mp_pose.PoseLandmark
        l_ear, r_ear = landmarks[PL.LEFT_EAR.value], landmarks[PL.RIGHT_EAR.value]
        l_el, r_el = landmarks[PL.LEFT_ELBOW.value], landmarks[PL.RIGHT_ELBOW.value]
        l_wr, r_wr = landmarks[PL.LEFT_WRIST.value], landmarks[PL.RIGHT_WRIST.value]
        l_hl, r_hl = landmarks[PL.LEFT_HEEL.value], landmarks[PL.RIGHT_HEEL.value]
        l_to, r_to = landmarks[PL.LEFT_FOOT_INDEX.value], landmarks[PL.RIGHT_FOOT_INDEX.value]
        l_core = (landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.LEFT_HIP.value], landmarks[PL.LEFT_KNEE.value], landmarks[PL.LEFT_ANKLE.value])
        r_core = (landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_HIP.value], landmarks[PL.RIGHT_KNEE.value], landmarks[PL.RIGHT_ANKLE.value])
        l_sh, r_sh, l_hip, r_hip, l_an, r_an = l_core[0], r_core[0], l_core[1], r_core[1], l_core[3], r_core[3]
        l_vis_min, r_vis_min = min(p.visibility for p in l_core), min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: per-joint min visibility on core sh/hip/kn/an; survives blinks without wiping buffers
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_knee = self.prev_hip_y = self.prev_setup_sh = self.prev_setup_hip = None
            self.cnt["desc_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.depth_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Finish standing back up before stepping out of view!"
                    print(f"[SQUAT REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | {ml_str} | min_knee={self.min_knee:.1f}°, min_hip={self.min_hip:.1f}°", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.standing_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = self.active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Step back and stand sideways: show full side profile")

        self.out_of_view_frames = 0

        # Active-side lock with full continuity resets on side switch
        if not self.rep_started or self.active_side is None:
            new_side = "RIGHT" if sum(p.visibility for p in r_core) > sum(p.visibility for p in l_core) else "LEFT"
            if self.active_side is not None and new_side != self.active_side:
                self.prev_knee = self.prev_hip_y = self.prev_setup_sh = self.prev_setup_hip = None
            self.active_side = new_side
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side = "LEFT"
            self.prev_knee = self.prev_hip_y = self.prev_setup_sh = self.prev_setup_hip = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side = "RIGHT"
            self.prev_knee = self.prev_hip_y = self.prev_setup_sh = self.prev_setup_hip = None

        ear, el, wr, hl, to, (sh, hip, kn, an) = (r_ear, r_el, r_wr, r_hl, r_to, r_core) if self.active_side == "RIGHT" else (l_ear, l_el, l_wr, l_hl, l_to, l_core)

        # Core sagittal squat kinematics
        knee_angle = calculate_angle(hip, kn, an)
        hip_angle = calculate_angle(sh, hip, kn)
        spine_angle = calculate_angle(ear, sh, hip)
        elbow_angle = calculate_angle(sh, el, wr)
        ear_vis = ear.visibility >= EAR_VISIBILITY

        torso_len = max(math.hypot(sh.x - hip.x, sh.y - hip.y), 0.20)
        sh_aspect = abs(l_sh.x - r_sh.x) / torso_len
        hip_aspect = abs(l_hip.x - r_hip.x) / torso_len
        is_side_setup = sh_aspect < SETUP_MAX_SHOULDER_SPAN_RATIO and hip_aspect < SETUP_MAX_HIP_SPAN_RATIO
        is_side_active = sh_aspect < ACTIVE_MAX_SHOULDER_SPAN_RATIO and hip_aspect < ACTIVE_MAX_HIP_SPAN_RATIO

        confirmed_low_knee = max(knee_angle, self.prev_knee) if (self.rep_started and self.prev_knee is not None) else knee_angle

        # Scale-invariant Hands-on-Chest check: ALWAYS requires bent elbows (<=128°), close chest distance, and no straight forward reach
        up_chest_x, up_chest_y = 0.75 * sh.x + 0.25 * hip.x, 0.75 * sh.y + 0.25 * hip.y
        mid_chest_x, mid_chest_y = 0.50 * sh.x + 0.50 * hip.x, 0.50 * sh.y + 0.50 * hip.y
        hand_chest_ratio = min(
            math.hypot(wr.x - sh.x, wr.y - sh.y),
            math.hypot(wr.x - up_chest_x, wr.y - up_chest_y),
            math.hypot(wr.x - mid_chest_x, wr.y - mid_chest_y),
        ) / torso_len
        wrist_fwd_ratio = abs(wr.x - up_chest_x) / torso_len
        if wr.visibility >= WRIST_VISIBILITY:
            wr_not_dropped = wr.y <= (hip.y + 0.04 * torso_len)
            touching_chest = hand_chest_ratio <= MAX_HAND_CHEST_TOUCH_RATIO and wrist_fwd_ratio <= MAX_WRIST_FWD_REACH_RATIO
            folded_near_chest = (
                elbow_angle <= MAX_CHEST_ELBOW_ANGLE
                and hand_chest_ratio <= MAX_HAND_CHEST_RATIO
                and wrist_fwd_ratio <= MAX_WRIST_FWD_REACH_RATIO
            )
            is_hands_on_chest = wr_not_dropped and (touching_chest or folded_near_chest)
        else:
            is_hands_on_chest = True

        torso_tilt = math.degrees(math.atan2(abs(sh.x - hip.x), max(abs(hip.y - sh.y), 0.05)))
        both_an_vis = l_an.visibility > 0.50 and r_an.visibility > 0.50
        foot_stagger_ratio = (abs(l_an.x - r_an.x) / torso_len) if both_an_vis else 0.0

        # True heel-lift tracking using MediaPipe HEEL (29/30) + FOOT_INDEX (31/32), falling back cleanly to ankle
        heel_vis = hl.visibility >= FOOT_VISIBILITY and 0.0 <= hl.y <= 1.05
        toe_vis = to.visibility >= FOOT_VISIBILITY and 0.0 <= to.y <= 1.05
        heel_ref_y = hl.y if heel_vis else an.y
        heel_rise_abs = ((self.baseline_heel_y - heel_ref_y) / torso_len) if self.baseline_heel_y is not None else 0.0
        heel_toe_dy = ((to.y - hl.y) / torso_len) if (heel_vis and toe_vis) else None
        heel_pitch_rise = (heel_toe_dy - self.baseline_heel_toe_dy) if (heel_toe_dy is not None and self.baseline_heel_toe_dy is not None) else 0.0
        heel_lift_ratio = max(0.0, heel_rise_abs, heel_pitch_rise)

        is_thigh_parallel = (
            confirmed_low_knee <= FULL_DEPTH_MAX_KNEE_ANGLE
            or (hip.y >= (kn.y - PARALLEL_HIP_KNEE_Y_RATIO * torso_len) and confirmed_low_knee <= 102.0)
        )

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Side View + Hands on Chest + Standing Tall + Settled)
        # ---------------------------------------------------------
        is_standing_lockout = knee_angle >= REP_COMPLETE_KNEE_ANGLE and hip_angle >= REP_COMPLETE_HIP_ANGLE
        is_setup_ready = is_side_setup and is_hands_on_chest and knee_angle >= SETUP_KNEE_MIN_ANGLE and hip_angle >= SETUP_HIP_MIN_ANGLE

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

        if is_setup_ready:
            self.standing_frames = (self.standing_frames + 1) if (self.is_ready or settled) else max(0, self.standing_frames - 1)
            if not self.rep_started:
                if settled or self.baseline_heel_y is None:
                    self.baseline_heel_y = _ema(self.baseline_heel_y, heel_ref_y, 0.10)
                if heel_toe_dy is not None and (settled or self.baseline_heel_toe_dy is None):
                    self.baseline_heel_toe_dy = _ema(self.baseline_heel_toe_dy, heel_toe_dy, 0.10)
            if self.standing_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.standing_frames = max(0, self.standing_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Stand sideways to camera (side view required)"
            elif not is_hands_on_chest:
                fb = "Place and keep your hands on your chest to begin"
            elif knee_angle < SETUP_KNEE_MIN_ANGLE or hip_angle < SETUP_HIP_MIN_ANGLE:
                fb = "Stand tall with straight legs and hips to begin"
            else:
                fb = "Hold steady sideways with hands on chest to begin..."
            return self._result("WAITING", 0, fb, knee_angle)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("DESCENDING", "BOTTOM", "ASCENDING"):
            self.min_knee = min(self.min_knee, confirmed_low_knee)
            self.min_hip = min(self.min_hip, hip_angle)
            self.max_torso_tilt = max(self.max_torso_tilt, torso_tilt)
            self.max_heel_lift = max(self.max_heel_lift, heel_lift_ratio)
            if ear_vis:
                self.min_spine = min(self.min_spine, spine_angle)
            if hip_angle <= MAX_HIP_ANGLE_AT_BOTTOM:
                self.hip_hinged_back = True

            if self._step_debounce("profile", not is_side_active, DEBOUNCE_PROFILE):
                if self.is_side_view:
                    print(f"[SQUAT FAULT] Lost side view: sh_aspect={sh_aspect:.2f}, hip_aspect={hip_aspect:.2f}", flush=True)
                self.is_side_view = False

            if self._step_debounce("hands", not is_hands_on_chest, DEBOUNCE_HANDS_CHEST):
                if self.hands_on_chest:
                    print(f"[SQUAT FAULT] Hands left chest: ratio={hand_chest_ratio:.2f}, fwd={wrist_fwd_ratio:.2f}, elbow={elbow_angle:.1f}°", flush=True)
                self.hands_on_chest = False

            if self._step_debounce("m_torso", torso_tilt > ADVISORY_TORSO_FORWARD_TILT, DEBOUNCE_DIAG):
                self.mild_flags.add("torso_lean")
            if self._step_debounce("x_torso", torso_tilt > EXTREME_TORSO_FORWARD_TILT, DEBOUNCE_EXTREME):
                if "torso_lean" not in self.extreme_flags:
                    print(f"[SQUAT FAULT] Forward chest collapse: tilt={torso_tilt:.1f}°", flush=True)
                self.extreme_flags.add("torso_lean")

            if ear_vis:
                if self._step_debounce("m_spine", spine_angle < ADVISORY_MIN_SPINE_ANGLE, DEBOUNCE_DIAG):
                    self.mild_flags.add("spine_round")
                if self._step_debounce("x_spine", spine_angle < EXTREME_MIN_SPINE_ANGLE, DEBOUNCE_EXTREME):
                    if "spine_round" not in self.extreme_flags:
                        print(f"[SQUAT FAULT] Severe spine rounding: spine={spine_angle:.1f}°", flush=True)
                    self.extreme_flags.add("spine_round")

            if self.baseline_heel_y is not None:
                if self._step_debounce("m_heel", heel_lift_ratio > ADVISORY_HEEL_LIFT_RATIO, DEBOUNCE_DIAG):
                    self.mild_flags.add("heel_lift")
                if self._step_debounce("x_heel", heel_lift_ratio > EXTREME_HEEL_LIFT_RATIO, DEBOUNCE_HEEL):
                    if "heel_lift" not in self.extreme_flags:
                        print(f"[SQUAT FAULT] Heels lifted off floor: lift={heel_lift_ratio:.2f}", flush=True)
                    self.extreme_flags.add("heel_lift")

            if both_an_vis and self._step_debounce("m_feet", foot_stagger_ratio > ADVISORY_FOOT_STAGGER_RATIO, DEBOUNCE_DIAG):
                self.mild_flags.add("feet")

            if self.state == "DESCENDING" and self.prev_knee is not None and self.prev_hip_y is not None:
                drop_spd = self.prev_knee - knee_angle
                hip_drop = (hip.y - self.prev_hip_y) / torso_len
                if self._step_debounce("m_drop", drop_spd > ADVISORY_DROP_SPEED_MAX and hip_drop > ADVISORY_HIP_DROP_SPEED_MIN, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (NO PING-PONG + CONTINUOUS TURNAROUND)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_setup_ready:
                self.unlock_frames += 1
                self.cnt["resquat"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "STANDING", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Keep hands on chest and squat to parallel."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and is_side_active:
                    self.locked_bent_anchor = max(self.locked_bent_anchor, knee_angle)
                    if self._step_debounce("resquat", (self.locked_bent_anchor - knee_angle) >= LOCKED_BENT_RESQUAT_DELTA and knee_angle < DESCENDING_START_KNEE_ANGLE, DEBOUNCE_LOCKED_RESQUAT):
                        self.locked_bent_anchor = None
                        self._start_new_squat(knee_angle, hip_angle, torso_tilt, spine_angle, ear_vis, landmarks, seed_pre_rep=False)
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, knee_angle)

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "STANDING", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Keep hands on chest, hinge hips back, and sink into squat!"

        elif self.state == "STANDING":
            if not is_side_active:
                self.cnt["desc_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.standing_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Stepped away. Stand sideways with hands on chest to resume."
            else:
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                # Allow descending while sideways even if hands were dropped or extended forward (catches arms-off-chest BAD REP!)
                if self._step_debounce("desc_start", knee_angle < DESCENDING_START_KNEE_ANGLE, DEBOUNCE_DESCENT_START):
                    self.rest_exit_frames = 0
                    self._start_new_squat(knee_angle, hip_angle, torso_tilt, spine_angle, ear_vis, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Sit hips back into an invisible chair, keep hands on chest..."
                elif not is_hands_on_chest:
                    self.rest_exit_frames += 1
                    if self.rest_exit_frames >= REST_EXIT_FRAMES:
                        self.state, self.is_ready = "WAITING", False
                        self.standing_frames = self.rest_exit_frames = 0
                        self._clear_baselines()
                        self._reset_rep_tracking()
                        self.current_feedback = "Resting. Stand sideways with hands on chest to resume."
                else:
                    self.rest_exit_frames = 0

        elif self.state == "DESCENDING" and not started_this_frame:
            if is_thigh_parallel and self.hip_hinged_back:
                self.depth_reached, self.state, self.cnt["rev"] = True, "BOTTOM", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Parallel depth reached! Drive forcefully through your heels."
            elif self._step_debounce("rev", (knee_angle - self.min_knee) > EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP):
                if self.min_knee <= HALF_DEPTH_MAX_KNEE_ANGLE:
                    self.half_depth_reached = True
                self.state, self.ascent_base_knee = "ASCENDING", self.min_knee
                self.max_asc_knee = self.stall_peak_knee = knee_angle
                self.min_asc_hip_y = hip.y
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Incomplete squat: Rising before parallel..."
                print(f"[SQUAT FAULT] Early reversal before parallel depth: min_knee={self.min_knee:.1f}°, min_hip={self.min_hip:.1f}°", flush=True)

        elif self.state == "BOTTOM" and knee_angle > ASCENDING_START_KNEE_ANGLE and (knee_angle - self.min_knee) >= ASCENDING_MIN_RISE_DELTA:
            self.state, self.ascent_base_knee = "ASCENDING", self.min_knee
            self.max_asc_knee = self.stall_peak_knee = knee_angle
            self.min_asc_hip_y = hip.y
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Drive hips straight up, keep hands on chest!"

        elif self.state == "ASCENDING":
            confirmed_high_knee = min(knee_angle, self.prev_knee) if self.prev_knee is not None else knee_angle
            self.max_asc_knee = max(self.max_asc_knee, confirmed_high_knee)
            self.min_asc_hip_y = min(self.min_asc_hip_y, hip.y)
            ascended_enough = (self.max_asc_knee - self.ascent_base_knee) >= MIN_ASCENT_FOR_PARTIAL_REP

            if not self.depth_reached and not ascended_enough and is_thigh_parallel and self.hip_hinged_back:
                self.depth_reached, self.half_depth_reached, self.state = True, False, "BOTTOM"
                self.stall_frames = self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Parallel depth reached! Drive forcefully through your heels."
            else:
                clean_turn = self.max_asc_knee >= REP_COMPLETE_KNEE_ANGLE and (self.max_asc_knee - knee_angle) >= TURNAROUND_DROP_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                hip_drop_from_peak = (hip.y - self.min_asc_hip_y) / torso_len
                rebound_cond = (
                    ascended_enough and PARTIAL_TOP_REBOUND_MIN_ANGLE <= self.max_asc_knee < REP_COMPLETE_KNEE_ANGLE
                    and (self.max_asc_knee - knee_angle) > PARTIAL_TOP_REBOUND_DELTA
                    and (hip_drop_from_peak >= PARTIAL_TOP_REBOUND_DROP_MIN or (self.max_asc_knee - knee_angle) > PARTIAL_TOP_REBOUND_DELTA + 6.0)
                )
                if self._step_debounce("rebound", rebound_cond, DEBOUNCE_TOP_REBOUND):
                    self.full_lockout_top = False

                if ascended_enough and not is_standing_lockout and not clean_turn:
                    if knee_angle >= self.stall_peak_knee + ASCENDING_STALL_PROGRESS_DEG:
                        self.stall_peak_knee, self.stall_frames = knee_angle, 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= ASCENDING_STALL_FRAMES:
                            self.full_lockout_top = False
                else:
                    self.stall_frames, self.stall_peak_knee = 0, knee_angle

        if self.rep_started and not started_this_frame and self.state in ("DESCENDING", "BOTTOM", "ASCENDING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("STANDING", "DESCENDING", "BOTTOM", "ASCENDING"):
            self.prev_knee, self.prev_hip_y = knee_angle, hip.y
        else:
            self.prev_knee = self.prev_hip_y = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_top = self._step_debounce("complete", self.rep_started and not started_this_frame and is_standing_lockout, DEBOUNCE_COMPLETE)
        turned_top = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_lockout_top) and self.cnt.get("rebound", 0) >= DEBOUNCE_TOP_REBOUND
        stalled = (not self.full_lockout_top) and self.stall_frames >= ASCENDING_STALL_FRAMES

        if self.rep_started and not started_this_frame and self.state in ("ASCENDING", "BOTTOM", "DESCENDING") and (returned_top or turned_top or rebounded or stalled):
            if not self._is_real_attempt() and self.is_side_view and self.hands_on_chest and self.full_lockout_top:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                if is_side_active:
                    self.state = "STANDING"
                    return self._result("STANDING", 100, self.current_feedback, knee_angle)
                self.state, self.is_ready, self.standing_frames = "WAITING", False, 0
                self._clear_baselines()
                return self._result("WAITING", 0, "Stepped away. Stand sideways with hands on chest to resume.", knee_angle)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Stand sideways to the camera! Stand tall to reset."
            elif not self.hands_on_chest:
                reason = "Bad rep: Keep your hands on your chest! Do not drop or extend arms."
            elif "torso_lean" in self.extreme_flags:
                reason = "Bad rep: Chest leaned too far forward! Keep torso upright and chest proud."
            elif not self.depth_reached and not self.full_lockout_top:
                reason = "Bad rep: Half rep and no full lockout! Squat to parallel and stand tall."
            elif not self.depth_reached:
                if not self.hip_hinged_back and self.min_knee <= FULL_DEPTH_MAX_KNEE_ANGLE:
                    reason = "Bad rep: Hinge your hips backward into an invisible chair!"
                elif self.min_knee <= HALF_DEPTH_MAX_KNEE_ANGLE or self.half_depth_reached:
                    reason = "Bad rep: Half rep! Lower until your thighs are parallel to the floor."
                else:
                    reason = "Bad rep: Squat was too shallow! Lower until thighs are parallel."
            elif not self.full_lockout_top:
                reason = "Bad rep: Stand all the way up and lock out your hips at the top!"
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged poor squat torso or knee mechanics.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            lost_profile = not self.is_side_view
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[SQUAT REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_knee={self.min_knee:.1f}°, min_hip={self.min_hip:.1f}°, "
                    f"max_torso={self.max_torso_tilt:.1f}°, min_spine={self.min_spine:.1f}°, heel_lift={self.max_heel_lift:.2f}",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great Squat! Hands stayed on chest with parallel depth and strong lockout.")
                print(
                    f"[SQUAT REP #{rep_num} -> GOOD REP] {ml_str} | min_knee={self.min_knee:.1f}°, "
                    f"min_hip={self.min_hip:.1f}°, max_torso={self.max_torso_tilt:.1f}°, min_spine={self.min_spine:.1f}°, heel_lift={self.max_heel_lift:.2f}",
                    flush=True,
                )

            # Never lock out continuous sets on form/ROM/hands faults; only lock if side view was lost or mid-air stall
            self.pre_rep_buffer.clear()
            if lost_profile or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = knee_angle if (stalled and not lost_profile) else None
                self._reset_rep_tracking()
            elif (turned_top or (reason is not None and rebounded)) and is_side_active:
                self._start_new_squat(knee_angle, hip_angle, torso_tilt, spine_angle, ear_vis, landmarks, seed_pre_rep=False)
                self.prev_knee, self.prev_hip_y = knee_angle, hip.y
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "STANDING", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "STANDING" else int(max(0.0, min(1.0, (160.0 - knee_angle) / 60.0)) * 100)
        if not self.is_side_view: score -= 35
        if not self.hands_on_chest: score -= 35
        if not self.full_lockout_top: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.depth_reached and self.state == "ASCENDING": score -= 25

        return self._result(self.state, max(0, score), self.current_feedback, knee_angle, self.depth_reached)
