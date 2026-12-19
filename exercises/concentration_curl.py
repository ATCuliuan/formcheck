import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Front / Slight 3/4 View, Seated, Extended Working Arm + Settled)
SETUP_MIN_SHOULDER_SPAN_RATIO = 0.38
ACTIVE_MIN_SHOULDER_SPAN_RATIO = 0.30
SETUP_MAX_SEATED_THIGH_DROP = 0.78
ACTIVE_MAX_SEATED_THIGH_DROP = 0.85
STAND_UP_THIGH_DROP = 0.88
MAX_SEATED_KNEE_ANGLE = 142.0
SETUP_ELBOW_MIN_ANGLE = 130.0
SETUP_ARM_WRIST_BELOW_ELBOW = 0.15
SETUP_MAX_SETTLE_VELOCITY = 0.065
SETUP_MIN_READY_FRAMES = 5
UNLOCK_RESET_FRAMES = 4
MIN_VISIBILITY = 0.35
KNEE_VISIBILITY = 0.35
EAR_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 14
PRE_REP_FRAMES = 8

# 2. Masked-Joint Thigh-Brace Identity Guards (ST-GCN Masks Knees/Legs!) & Non-Muting Form Diagnostics
MAX_ELBOW_ABOVE_THIGH_RATIO = 0.27       # Elbow perched ON TOP of thigh/knee instead of braced on inner side
MIN_ELBOW_INSIDE_KNEE_RATIO = -0.06      # Elbow resting OUTSIDE working leg instead of inner side of thigh
DEBOUNCE_PLACEMENT = 6
ADVISORY_ELBOW_LIFT_RATIO = 0.16
EXTREME_ELBOW_LIFT_RATIO = 0.36
ADVISORY_UPPER_ARM_SWING_DEG = 20.0
EXTREME_UPPER_ARM_SWING_DEG = 38.0
EXTREME_MIN_VERTICAL_DROP_RATIO = 0.12
ADVISORY_OUTWARD_WRIST_RATIO = 0.32
EXTREME_OUTWARD_WRIST_RATIO = 0.58
ADVISORY_TORSO_SWAY_DELTA = 0.24
EXTREME_TORSO_SWAY_DELTA = 0.44
ADVISORY_SHRUG_EAR_RATIO = 0.72
ADVISORY_ECCENTRIC_DROP_SPEED = 30.0
ADVISORY_WRIST_DROP_MIN = 0.06

# 3. Curl ROM, Foreshortening-Proof Peak, Turnaround & Incomplete-Extension Thresholds
CURL_START_ELBOW_ANGLE = 122.0
DEBOUNCE_CURL_START = 2
MIN_VALID_REP_FLEXION_ANGLE = 112.0
MIN_ACTIVE_REP_FRAMES = 6
MIN_ATTEMPT_FRAMES = 6
FULL_CURL_PEAK_ANGLE = 74.0
MIN_TOP_WRIST_ABOVE_ELBOW_RATIO = 0.20
HALF_CURL_THRESHOLD_ANGLE = 104.0
LOWERING_START_ELBOW_ANGLE = 84.0
LOWERING_MIN_RISE_DELTA = 8.0
EARLY_REVERSAL_DELTA = 12.0
REP_COMPLETE_ELBOW_ANGLE = 130.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_DROP_DELTA = 8.0
DEBOUNCE_TURNAROUND = 2
MIN_DESCENT_FOR_PARTIAL_REP = 18.0
PARTIAL_BOTTOM_REBOUND_MIN_ANGLE = 90.0
PARTIAL_BOTTOM_REBOUND_DELTA = 14.0
PARTIAL_BOTTOM_REBOUND_RISE_MIN = 0.05
DEBOUNCE_BOTTOM_REBOUND = 3
LOWERING_STALL_FRAMES = 26
LOWERING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_RECURL_DELTA = 14.0
DEBOUNCE_LOCKED_RECURL = 3

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 4
DEBOUNCE_DIAG = 4
DEBOUNCE_EXTREME = 5
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 4

ML_FAULT_CONFIDENCE_THRESHOLD = 0.70
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
CONCENTRATION_CURL_MASKED_JOINTS = (3, 5, 6, 7, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 24)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("elbow_lift", "Bad rep: AI flagged elbow lifting off your thigh! Keep triceps pinned down."),
    ("sway", "Bad rep: AI flagged torso swinging! Keep your upper body still."),
    ("outward", "Bad rep: AI flagged outward curl drift! Curl smoothly toward your shoulder."),
    ("shrug", "Bad rep: AI flagged shoulder shrugging! Keep traps relaxed and down."),
)
EXTREME_SAFETY = (
    ("elbow_lift", "Bad rep: Elbow lifted way off your inner thigh! Pin triceps firmly against leg."),
    ("outward", "Bad rep: Curled far outward away from body! Curl straight up toward shoulder."),
    ("sway", "Bad rep: Severe torso heave! Brace your non-working hand on your thigh."),
)
GOOD_REMINDERS = (
    ("elbow_lift", "Good rep! Reminder: Keep your elbow pressed firmly into your inner thigh."),
    ("sway", "Good rep! Reminder: Keep your torso steady without rocking."),
    ("outward", "Good rep! Reminder: Curl straighter up toward your chest/shoulder."),
    ("shrug", "Good rep! Reminder: Relax your shoulder and avoid shrugging."),
    ("fast_drop", "Good rep! Reminder: Lower the dumbbell slower for better tension."),
)


def _ema(prev, val, alpha=0.15):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class ConcentrationCurlTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = self.last_active_side = self.locked_bent_anchor = None
        self.left_armed_frames = self.right_armed_frames = 0
        self.ready_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Sit facing camera, brace elbow on inner thigh, let working arm hang down"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_concentration_curl.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[CONCENTRATION CURL ST-GCN] Loaded {model_path} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[CONCENTRATION CURL ERROR] Failed to load {model_path}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[CONCENTRATION CURL ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.baselines = {
            "LEFT": {"ear_ratio": None, "tilt": None, "elbow_drop": None, "torso_x": None},
            "RIGHT": {"ear_ratio": None, "tilt": None, "elbow_drop": None, "torso_x": None},
        }
        self.prev_setup_sh = {"LEFT": None, "RIGHT": None}
        self.prev_setup_el = {"LEFT": None, "RIGHT": None}
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.peak_contraction_reached = self.half_curl_reached = False
        self.full_extension_bottom = self.is_front_view = self.ml_ok = True
        self.elbow_above_thigh = self.elbow_outside_thigh = False
        self.active_side = None
        self.min_elbow = self.lowering_base_elbow = 180.0
        self.min_in_knee = 1.0
        self.max_abv_thigh = -1.0
        self.max_elbow_lift = self.max_uarm_swing = self.max_torso_sway = self.max_lowering_elbow = self.max_lowering_wr_y = self.stall_peak_elbow = 0.0
        self.stall_frames = self.active_rep_frames = 0
        self.prev_elbow = self.prev_wrist_y = None
        self.mild_flags = set()
        self.extreme_flags = set()
        self.cnt = {}
        self.frame_buffer = []

    def _step_debounce(self, key, cond, limit):
        val = (self.cnt.get(key, 0) + 1) if cond else max(0, self.cnt.get(key, 0) - 1)
        self.cnt[key] = val
        return val >= limit

    def _is_real_attempt(self):
        if self.peak_contraction_reached and self.active_rep_frames >= 5:
            return True
        if self.active_rep_frames < MIN_ACTIVE_REP_FRAMES:
            return False
        return self.min_elbow <= MIN_VALID_REP_FLEXION_ANGLE and len(self.frame_buffer) >= MIN_ATTEMPT_FRAMES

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

    def _prepare_stgcn_sequence(self, rep_frames, active_side=None):
        """Aspect-ratio-invariant & working-arm-canonical 2D front-view normalization (X/p90_sh_w, Y/p90_arm_vert, Z=0, working arm -> RIGHT 8,9,10, clipped ±5.0) matching prepare_raw_video.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)

        if active_side is None:
            ba_l, bc_l = seq[:, 4, :2] - seq[:, 5, :2], seq[:, 6, :2] - seq[:, 5, :2]
            el_l = np.degrees(np.arccos(np.clip(np.sum(ba_l * bc_l, -1) / (np.linalg.norm(ba_l, axis=-1) * np.linalg.norm(bc_l, axis=-1) + 1e-6), -1.0, 1.0)))
            ba_r, bc_r = seq[:, 8, :2] - seq[:, 9, :2], seq[:, 10, :2] - seq[:, 9, :2]
            el_r = np.degrees(np.arccos(np.clip(np.sum(ba_r * bc_r, -1) / (np.linalg.norm(ba_r, axis=-1) * np.linalg.norm(bc_r, axis=-1) + 1e-6), -1.0, 1.0)))
            work_left = float(np.percentile(el_l, 95) - np.percentile(el_l, 5)) > float(np.percentile(el_r, 95) - np.percentile(el_r, 5))
        else:
            work_left = (active_side == "LEFT")

        if work_left:
            cx_arr = seq[:, 2:3, 0].copy()
            seq[:, :, 0] = 2.0 * cx_arr - seq[:, :, 0]
            for l_i, r_i in LR_SWAP_PAIRS:
                tmp = seq[:, l_i, :].copy()
                seq[:, l_i, :] = seq[:, r_i, :]
                seq[:, r_i, :] = tmp

        x_sign = 1.0 if float(np.mean(seq[:, 4, 0] - seq[:, 8, 0])) >= 0.0 else -1.0
        scale_x = max(float(np.percentile(np.abs(seq[:, 4, 0] - seq[:, 8, 0]), 90)), 0.04)
        arm_vert = np.abs(seq[:, 9, 1] - seq[:, 8, 1]) + np.abs(seq[:, 10, 1] - seq[:, 9, 1])
        scale_y = max(float(np.percentile(arm_vert, 90)), 0.05)

        seq[:, CONCENTRATION_CURL_MASKED_JOINTS, :] = 0.0
        norm_seq = np.zeros_like(seq, dtype=np.float32)
        for i in range(SEQUENCE_LENGTH):
            frame = seq[i]
            cx, cy = float(frame[2, 0]), float(frame[2, 1])
            for j in range(25):
                if np.any(frame[j] != 0.0):
                    norm_seq[i, j, 0] = np.clip(x_sign * (frame[j, 0] - cx) / scale_x, -5.0, 5.0)
                    norm_seq[i, j, 1] = np.clip((frame[j, 1] - cy) / scale_y, -5.0, 5.0)
                    norm_seq[i, j, 2] = 0.0
        return norm_seq

    def _evaluate_rep_with_stgcn(self):
        if self.interpreter is None or len(self.frame_buffer) < MIN_STGCN_REP_FRAMES:
            return None, None
        try:
            seq = self._prepare_stgcn_sequence(self.frame_buffer, active_side=self.active_side)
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
            n_ely = float(seq[:, 9, 1].min())
            n_elyr = float(np.ptp(seq[:, 9, 1]))
            n_wrxo = float((-seq[:, 10, 0]).max())
            n_hipxr = float(np.ptp(seq[:, 0, 0]))
            print(f"[CONCENTRATION CURL ST-GCN] {tag} ({len(self.frame_buffer)} frames, {self.active_side}): p_bad={p_bad:.3f}, p_good={p_good:.3f} | in_elY={n_ely:+.2f}, in_elYr={n_elyr:.2f}, in_wrXo={n_wrxo:+.2f}, in_hipXr={n_hipxr:.2f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[CONCENTRATION CURL ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _compute_arm_metrics(self, side, landmarks, torso_h, sh_w, avg_sh_x, avg_hip_x):
        PL = self.mp_pose.PoseLandmark
        if side == "RIGHT":
            ear = landmarks[PL.RIGHT_EAR.value]
            sh, opp_sh = landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.LEFT_SHOULDER.value]
            el, wr, hip, kn = landmarks[PL.RIGHT_ELBOW.value], landmarks[PL.RIGHT_WRIST.value], landmarks[PL.RIGHT_HIP.value], landmarks[PL.RIGHT_KNEE.value]
        else:
            ear = landmarks[PL.LEFT_EAR.value]
            sh, opp_sh = landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.RIGHT_SHOULDER.value]
            el, wr, hip, kn = landmarks[PL.LEFT_ELBOW.value], landmarks[PL.LEFT_WRIST.value], landmarks[PL.LEFT_HIP.value], landmarks[PL.LEFT_KNEE.value]

        vis_min = min(sh.visibility, el.visibility, wr.visibility, hip.visibility)
        elbow_angle = calculate_angle(sh, el, wr)
        uarm_len = max(math.hypot(sh.x - el.x, sh.y - el.y), 0.10)
        uarm_tilt = math.degrees(math.atan2(sh.x - el.x, max(abs(el.y - sh.y), 0.05)))
        vert_drop = (el.y - sh.y) / uarm_len
        el_drop_torso = (el.y - sh.y) / torso_h
        wr_below_el = (wr.y - el.y) / uarm_len
        wr_above_el = (el.y - wr.y) / uarm_len

        inward_dir_x = 1.0 if (opp_sh.x - sh.x) >= 0.0 else -1.0
        outward_dir_x = -inward_dir_x
        # Aspect-ratio-invariant horizontal metrics scaled by shoulder width sh_w
        outward_wr = ((el.x - wr.x) * inward_dir_x) / sh_w
        ear_vis = ear.visibility >= EAR_VISIBILITY
        ear_ratio = abs(sh.y - ear.y) / torso_h
        torso_lean_x = (avg_sh_x - avg_hip_x) / sh_w

        # Elbow-to-Thigh Placement Geometry (ST-GCN masks knees -> kinematics guards inner-thigh vs on-top-of-thigh / outside-leg!)
        kn_vis = kn.visibility >= KNEE_VISIBILITY and 0.0 <= kn.y <= 1.05
        if kn_vis:
            in_knee = ((kn.x - el.x) * outward_dir_x) / sh_w
            dx_th = kn.x - hip.x
            t_th = max(0.35, min(1.0, (el.x - hip.x) / dx_th)) if abs(dx_th) >= (0.08 * sh_w) else 0.70
            thigh_y = hip.y + t_th * (kn.y - hip.y)
            abv_thigh = (thigh_y - el.y) / torso_h
        else:
            in_knee = abv_thigh = None

        # Stillness check for clean baseline calibration
        prev_s, prev_e = self.prev_setup_sh[side], self.prev_setup_el[side]
        if prev_s is not None and prev_e is not None:
            settled = (
                math.hypot(sh.x - prev_s[0], sh.y - prev_s[1]) / torso_h <= SETUP_MAX_SETTLE_VELOCITY
                and math.hypot(el.x - prev_e[0], el.y - prev_e[1]) / torso_h <= SETUP_MAX_SETTLE_VELOCITY
            )
        else:
            settled = False
        self.prev_setup_sh[side], self.prev_setup_el[side] = (sh.x, sh.y), (el.x, el.y)

        is_hanging = (
            vis_min >= MIN_VISIBILITY
            and elbow_angle >= SETUP_ELBOW_MIN_ANGLE
            and wr_below_el >= SETUP_ARM_WRIST_BELOW_ELBOW
            and vert_drop >= 0.25
        )
        return {
            "side": side,
            "vis_min": vis_min,
            "elbow_angle": elbow_angle,
            "uarm_tilt": uarm_tilt,
            "vert_drop": vert_drop,
            "el_drop_torso": el_drop_torso,
            "wr_above_el": wr_above_el,
            "outward_wr": outward_wr,
            "ear_vis": ear_vis,
            "ear_ratio": ear_ratio,
            "torso_lean_x": torso_lean_x,
            "wrist_y": wr.y,
            "in_knee": in_knee,
            "abv_thigh": abv_thigh,
            "settled": settled,
            "is_hanging": is_hanging,
        }

    def _update_side_baseline(self, side, m):
        b = self.baselines[side]
        if m["ear_vis"]:
            b["ear_ratio"] = _ema(b["ear_ratio"], m["ear_ratio"])
        b["tilt"] = _ema(b["tilt"], m["uarm_tilt"])
        b["elbow_drop"] = _ema(b["elbow_drop"], m["el_drop_torso"])
        b["torso_x"] = _ema(b["torso_x"], m["torso_lean_x"])

    def _start_new_curl(self, side, elbow_angle, landmarks, seed_pre_rep=True):
        p_el, p_wy = self.prev_elbow, self.prev_wrist_y
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_elbow, self.prev_wrist_y = p_el, p_wy
        self.state, self.rep_started = "CURLING", True
        self.active_side = self.last_active_side = side
        self.min_elbow = max(elbow_angle, p_el) if p_el is not None else elbow_angle
        self.active_rep_frames = 1
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, el=0.0, active_arm=None, depth=False):
        out = {
            "exercise": "Concentration Curl",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "elbow_angle": round(el, 1),
            "depth_reached": depth,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }
        if active_arm is not None:
            out["active_arm"] = active_arm
        return out

    def process_frame(self, landmarks):
        PL = self.mp_pose.PoseLandmark
        l_sh, r_sh = landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.RIGHT_SHOULDER.value]
        l_el, r_el = landmarks[PL.LEFT_ELBOW.value], landmarks[PL.RIGHT_ELBOW.value]
        l_wr, r_wr = landmarks[PL.LEFT_WRIST.value], landmarks[PL.RIGHT_WRIST.value]
        l_hip, r_hip = landmarks[PL.LEFT_HIP.value], landmarks[PL.RIGHT_HIP.value]
        l_kn, r_kn = landmarks[PL.LEFT_KNEE.value], landmarks[PL.RIGHT_KNEE.value]
        l_an, r_an = landmarks[PL.LEFT_ANKLE.value], landmarks[PL.RIGHT_ANKLE.value]

        l_vis_min = min(l_sh.visibility, l_el.visibility, l_wr.visibility, l_hip.visibility)
        r_vis_min = min(r_sh.visibility, r_el.visibility, r_wr.visibility, r_hip.visibility)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce (per-joint min visibility on sh/el/wr/hip)
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow = self.prev_wrist_y = None
            self.cnt["curl_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_front_view or self.peak_contraction_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Finish lowering your arm before stepping out of view!"
                    print(f"[CONCENTRATION CURL REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | {ml_str} | min_elbow={self.min_elbow:.1f}°", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.ready_frames = self.unlock_frames = self.rest_exit_frames = self.left_armed_frames = self.right_armed_frames = 0
                self.locked_bent_anchor = self.last_active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Sit facing camera and show curling arm and knees clearly")

        self.out_of_view_frames = 0

        # 1. Front View & Seated Posture Geometry
        avg_sh_x, avg_sh_y = 0.5 * (l_sh.x + r_sh.x), 0.5 * (l_sh.y + r_sh.y)
        avg_hip_x, avg_hip_y = 0.5 * (l_hip.x + r_hip.x), 0.5 * (l_hip.y + r_hip.y)
        torso_h = max(abs(avg_hip_y - avg_sh_y), 0.14)
        sh_w = max(abs(l_sh.x - r_sh.x), 0.06)
        sh_span = abs(l_sh.x - r_sh.x) / torso_h
        is_front_setup = sh_span >= SETUP_MIN_SHOULDER_SPAN_RATIO
        is_front_active = sh_span >= ACTIVE_MIN_SHOULDER_SPAN_RATIO

        knees_in = [
            (k, h, a)
            for (k, h, a) in ((l_kn, l_hip, l_an), (r_kn, r_hip, r_an))
            if k.visibility >= KNEE_VISIBILITY and 0.0 <= k.y <= 1.05
        ]
        if knees_in:
            min_thigh_drop = min(max(0.0, k.y - avg_hip_y) / torso_h for (k, _, _) in knees_in)
            kn_angles = [calculate_angle(h, k, a) for (k, h, a) in knees_in if a.visibility >= KNEE_VISIBILITY and 0.0 <= a.y <= 1.05]
            bent_knee = any(ka <= MAX_SEATED_KNEE_ANGLE for ka in kn_angles)
            is_seated_setup = (min_thigh_drop <= SETUP_MAX_SEATED_THIGH_DROP) or bent_knee
            is_seated_active = (min_thigh_drop <= ACTIVE_MAX_SEATED_THIGH_DROP) or bent_knee
            stood_up = (not bent_knee) and (min_thigh_drop > STAND_UP_THIGH_DROP)
        else:
            is_seated_setup = is_seated_active = False
            stood_up = True

        # 2. Independent Bilateral Arm Metrics & Unilateral Arming
        arm_m = {
            "LEFT": self._compute_arm_metrics("LEFT", landmarks, torso_h, sh_w, avg_sh_x, avg_hip_x),
            "RIGHT": self._compute_arm_metrics("RIGHT", landmarks, torso_h, sh_w, avg_sh_x, avg_hip_x),
        }

        if not self.rep_started:
            for side, attr in (("LEFT", "left_armed_frames"), ("RIGHT", "right_armed_frames")):
                if is_front_setup and is_seated_setup and arm_m[side]["is_hanging"]:
                    setattr(self, attr, min(getattr(self, attr) + 1, 30))
                    if arm_m[side]["settled"] or self.baselines[side]["elbow_drop"] is None:
                        self._update_side_baseline(side, arm_m[side])
                else:
                    setattr(self, attr, max(0, getattr(self, attr) - 1))

        left_armed, right_armed = self.left_armed_frames >= 3, self.right_armed_frames >= 3
        any_hanging = arm_m["LEFT"]["is_hanging"] or arm_m["RIGHT"]["is_hanging"]
        any_settled = (arm_m["LEFT"]["is_hanging"] and arm_m["LEFT"]["settled"]) or (arm_m["RIGHT"]["is_hanging"] and arm_m["RIGHT"]["settled"])

        if self.rep_started and self.active_side is not None:
            cur_side = self.active_side
        elif self.state == "LOCKED_FAULT" and self.last_active_side is not None:
            cur_side = self.last_active_side
        elif right_armed and not left_armed:
            cur_side = "RIGHT"
        elif left_armed and not right_armed:
            cur_side = "LEFT"
        elif self.last_active_side is not None:
            cur_side = self.last_active_side
        else:
            cur_side = "RIGHT" if arm_m["RIGHT"]["elbow_angle"] >= arm_m["LEFT"]["elbow_angle"] else "LEFT"

        m = arm_m[cur_side]
        elbow_angle = m["elbow_angle"]
        base = self.baselines[cur_side]
        confirmed_low_elbow = max(elbow_angle, self.prev_elbow) if (self.rep_started and self.prev_elbow is not None) else elbow_angle

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Front View + Seated + Hanging Working Arm + Settled)
        # ---------------------------------------------------------
        is_setup_ready = is_front_setup and is_seated_setup and any_hanging and (not stood_up)
        if is_setup_ready:
            self.ready_frames = (self.ready_frames + 1) if (self.is_ready or any_settled) else max(0, self.ready_frames - 1)
            if self.ready_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.ready_frames = max(0, self.ready_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_front_setup:
                fb = "Face the camera directly (front view required)"
            elif not is_seated_setup:
                fb = "Sit down on a bench or chair (keep knees visible) to start"
            elif not any_hanging:
                fb = "Brace elbow on inner thigh and let working arm hang down to start"
            else:
                fb = "Hold steady seated with working arm hanging down..."
            return self._result("WAITING", 0, fb, elbow_angle, cur_side)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("CURLING", "TOP", "LOWERING"):
            self.min_elbow = min(self.min_elbow, confirmed_low_elbow)

            # Clean abort when user stands up out of the chair to walk to laptop & press 'q' (0 phantom Bad Reps!)
            if self._step_debounce("stand_abort", stood_up or (not is_seated_active), 3):
                self.state, self.is_ready = "WAITING", False
                self.ready_frames = self.unlock_frames = self.rest_exit_frames = self.left_armed_frames = self.right_armed_frames = 0
                self.locked_bent_anchor = None
                self._clear_baselines()
                self._reset_rep_tracking()
                self.current_feedback = "Stood up. Sit facing camera with arm hanging down to resume."
                return self._result("WAITING", 0, self.current_feedback, elbow_angle, cur_side)

            if self._step_debounce("profile", not is_front_active, DEBOUNCE_PROFILE):
                if self.is_front_view:
                    print(f"[CONCENTRATION CURL FAULT] Lost front view: ratio={sh_span:.2f}", flush=True)
                self.is_front_view = False

            # Masked-Joint Identity Guard: Elbow must brace on INNER side of thigh (not perched ON TOP of thigh or OUTSIDE leg!)
            if m["abv_thigh"] is not None:
                self.max_abv_thigh = max(self.max_abv_thigh, m["abv_thigh"])
                if self._step_debounce("abv_thigh", m["abv_thigh"] > MAX_ELBOW_ABOVE_THIGH_RATIO, DEBOUNCE_PLACEMENT):
                    if not self.elbow_above_thigh:
                        print(f"[CONCENTRATION CURL FAULT] Elbow resting ABOVE thigh instead of inner side: abv_th={m['abv_thigh']:+.2f}", flush=True)
                    self.elbow_above_thigh = True
            if m["in_knee"] is not None:
                self.min_in_knee = min(self.min_in_knee, m["in_knee"])
                if self._step_debounce("out_knee", sh_span >= 0.40 and m["in_knee"] < MIN_ELBOW_INSIDE_KNEE_RATIO, DEBOUNCE_PLACEMENT):
                    if not self.elbow_outside_thigh:
                        print(f"[CONCENTRATION CURL FAULT] Elbow OUTSIDE leg instead of inner thigh: in_kn={m['in_knee']:+.2f}", flush=True)
                    self.elbow_outside_thigh = True

            el_lift = max(0.0, base["elbow_drop"] - m["el_drop_torso"]) if base["elbow_drop"] is not None else 0.0
            swing = abs(m["uarm_tilt"] - base["tilt"]) if base["tilt"] is not None else 0.0
            sway = abs(m["torso_lean_x"] - base["torso_x"]) if base["torso_x"] is not None else 0.0
            self.max_elbow_lift = max(self.max_elbow_lift, el_lift)
            self.max_uarm_swing = max(self.max_uarm_swing, swing)
            self.max_torso_sway = max(self.max_torso_sway, sway)

            if self._step_debounce("m_el", el_lift > ADVISORY_ELBOW_LIFT_RATIO or swing > ADVISORY_UPPER_ARM_SWING_DEG, DEBOUNCE_DIAG):
                self.mild_flags.add("elbow_lift")
            if self._step_debounce("x_el", el_lift > EXTREME_ELBOW_LIFT_RATIO or swing > EXTREME_UPPER_ARM_SWING_DEG or m["vert_drop"] < EXTREME_MIN_VERTICAL_DROP_RATIO, DEBOUNCE_EXTREME):
                if "elbow_lift" not in self.extreme_flags:
                    print(f"[CONCENTRATION CURL FAULT] Severe elbow unpinning off thigh! lift={el_lift:.2f}, swing={swing:.1f}°, drop={m['vert_drop']:.2f}", flush=True)
                self.extreme_flags.add("elbow_lift")

            if self._step_debounce("m_out", m["outward_wr"] > ADVISORY_OUTWARD_WRIST_RATIO, DEBOUNCE_DIAG):
                self.mild_flags.add("outward")
            if self._step_debounce("x_out", m["outward_wr"] > EXTREME_OUTWARD_WRIST_RATIO, DEBOUNCE_EXTREME):
                if "outward" not in self.extreme_flags:
                    print(f"[CONCENTRATION CURL FAULT] Severe outward curl away from chest: out={m['outward_wr']:.2f}", flush=True)
                self.extreme_flags.add("outward")

            if self._step_debounce("m_sway", sway > ADVISORY_TORSO_SWAY_DELTA, DEBOUNCE_DIAG):
                self.mild_flags.add("sway")
            if self._step_debounce("x_sway", sway > EXTREME_TORSO_SWAY_DELTA, DEBOUNCE_EXTREME):
                if "sway" not in self.extreme_flags:
                    print(f"[CONCENTRATION CURL FAULT] Severe torso heave/rocking: delta={sway:.2f}", flush=True)
                self.extreme_flags.add("sway")

            shrug_cond = m["ear_vis"] and base["ear_ratio"] is not None and m["ear_ratio"] < (base["ear_ratio"] * ADVISORY_SHRUG_EAR_RATIO)
            if self._step_debounce("m_shrug", shrug_cond, DEBOUNCE_DIAG):
                self.mild_flags.add("shrug")

            if self.state == "LOWERING" and self.prev_elbow is not None and self.prev_wrist_y is not None:
                drop_spd = elbow_angle - self.prev_elbow
                wr_drop = (m["wrist_y"] - self.prev_wrist_y) / torso_h
                if self._step_debounce("m_drop", drop_spd > ADVISORY_ECCENTRIC_DROP_SPEED and wr_drop > ADVISORY_WRIST_DROP_MIN, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (UNILATERAL AUTO-LOCK + CONTINUOUS TURNAROUND)
        # ---------------------------------------------------------
        started_this_frame = False
        is_arm_extended = elbow_angle >= REP_COMPLETE_ELBOW_ANGLE

        if self.state == "LOCKED_FAULT":
            if is_setup_ready:
                self.unlock_frames += 1
                self.cnt["recurl"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "EXTENDED", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Curl smoothly up toward your chest."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and self.last_active_side is not None and is_front_active and is_seated_active and (not stood_up):
                    cur_e = arm_m[self.last_active_side]["elbow_angle"]
                    self.locked_bent_anchor = max(self.locked_bent_anchor, cur_e)
                    if self._step_debounce("recurl", (self.locked_bent_anchor - cur_e) >= LOCKED_BENT_RECURL_DELTA and cur_e < CURL_START_ELBOW_ANGLE, DEBOUNCE_LOCKED_RECURL):
                        self.locked_bent_anchor = None
                        self._start_new_curl(self.last_active_side, cur_e, landmarks, seed_pre_rep=False)
                        cur_side = self.last_active_side
                        m = arm_m[cur_side]
                        elbow_angle = m["elbow_angle"]
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, elbow_angle, cur_side)

        is_peak_contraction = confirmed_low_elbow <= FULL_CURL_PEAK_ANGLE and m["wr_above_el"] >= MIN_TOP_WRIST_ABOVE_ELBOW_RATIO

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "EXTENDED", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Pin elbow to inner thigh and curl smoothly toward your chest!"

        elif self.state == "EXTENDED":
            if (not is_front_active) or (not is_seated_active) or stood_up:
                self.cnt["curl_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES or (stood_up and self.rest_exit_frames >= 3):
                    self.state, self.is_ready = "WAITING", False
                    self.ready_frames = self.rest_exit_frames = self.left_armed_frames = self.right_armed_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Stepped away. Sit facing camera with arm hanging to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                cands = []
                if right_armed and arm_m["RIGHT"]["elbow_angle"] < CURL_START_ELBOW_ANGLE:
                    cands.append(("RIGHT", arm_m["RIGHT"]["elbow_angle"]))
                if left_armed and arm_m["LEFT"]["elbow_angle"] < CURL_START_ELBOW_ANGLE:
                    cands.append(("LEFT", arm_m["LEFT"]["elbow_angle"]))
                if self._step_debounce("curl_start", bool(cands), DEBOUNCE_CURL_START):
                    chosen = min(cands, key=lambda x: x[1])[0]
                    self._start_new_curl(chosen, arm_m[chosen]["elbow_angle"], landmarks, seed_pre_rep=True)
                    cur_side = chosen
                    m = arm_m[cur_side]
                    elbow_angle = m["elbow_angle"]
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = f"Curling ({chosen.lower()} arm)... keep elbow pinned to thigh!"

        elif self.state == "CURLING" and not started_this_frame:
            if is_peak_contraction:
                self.peak_contraction_reached, self.state, self.cnt["rev"] = True, "TOP", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Great bicep squeeze! Lower slowly with control."
            elif self._step_debounce("rev", (elbow_angle - self.min_elbow) > EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP) and self.min_elbow <= MIN_VALID_REP_FLEXION_ANGLE:
                if self.min_elbow <= HALF_CURL_THRESHOLD_ANGLE:
                    self.half_curl_reached = True
                self.state, self.lowering_base_elbow = "LOWERING", self.min_elbow
                self.max_lowering_elbow = self.stall_peak_elbow = elbow_angle
                self.max_lowering_wr_y = m["wrist_y"]
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Incomplete curl! Lowering arm early..."
                print(f"[CONCENTRATION CURL FAULT] Early reversal before peak: min_elbow={self.min_elbow:.1f}°", flush=True)

        elif self.state == "TOP" and elbow_angle > LOWERING_START_ELBOW_ANGLE and (elbow_angle - self.min_elbow) >= LOWERING_MIN_RISE_DELTA:
            self.state, self.lowering_base_elbow = "LOWERING", self.min_elbow
            self.max_lowering_elbow = self.stall_peak_elbow = elbow_angle
            self.max_lowering_wr_y = m["wrist_y"]
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower arm all the way down into a full stretch..."

        elif self.state == "LOWERING":
            confirmed_high_elbow = min(elbow_angle, self.prev_elbow) if self.prev_elbow is not None else elbow_angle
            self.max_lowering_elbow = max(self.max_lowering_elbow, confirmed_high_elbow)
            self.max_lowering_wr_y = max(self.max_lowering_wr_y, m["wrist_y"])
            lowered_enough = (self.max_lowering_elbow - self.lowering_base_elbow) >= MIN_DESCENT_FOR_PARTIAL_REP

            if not self.peak_contraction_reached and not lowered_enough and is_peak_contraction:
                self.peak_contraction_reached, self.half_curl_reached, self.state = True, False, "TOP"
                self.stall_frames = self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Great bicep squeeze! Lower slowly with control."
            else:
                clean_turn = self.max_lowering_elbow >= REP_COMPLETE_ELBOW_ANGLE and (self.max_lowering_elbow - elbow_angle) >= TURNAROUND_DROP_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                wr_rise = (self.max_lowering_wr_y - m["wrist_y"]) / torso_h
                rebound_cond = (
                    lowered_enough and PARTIAL_BOTTOM_REBOUND_MIN_ANGLE <= self.max_lowering_elbow < REP_COMPLETE_ELBOW_ANGLE
                    and (self.max_lowering_elbow - elbow_angle) > PARTIAL_BOTTOM_REBOUND_DELTA
                    and (wr_rise >= PARTIAL_BOTTOM_REBOUND_RISE_MIN or (self.max_lowering_elbow - elbow_angle) > PARTIAL_BOTTOM_REBOUND_DELTA + 6.0)
                )
                if self._step_debounce("rebound", rebound_cond, DEBOUNCE_BOTTOM_REBOUND):
                    self.full_extension_bottom = False

                if lowered_enough and not is_arm_extended and not clean_turn:
                    if elbow_angle >= self.stall_peak_elbow + LOWERING_STALL_PROGRESS_DEG:
                        self.stall_peak_elbow, self.stall_frames = elbow_angle, 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= LOWERING_STALL_FRAMES:
                            self.full_extension_bottom = False
                else:
                    self.stall_frames, self.stall_peak_elbow = 0, elbow_angle

        if self.rep_started and not started_this_frame and self.state in ("CURLING", "TOP", "LOWERING"):
            self.active_rep_frames += 1
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("EXTENDED", "CURLING", "TOP", "LOWERING"):
            self.prev_elbow, self.prev_wrist_y = elbow_angle, m["wrist_y"]
        else:
            self.prev_elbow = self.prev_wrist_y = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_ext = self._step_debounce("complete", self.rep_started and not started_this_frame and is_arm_extended, DEBOUNCE_COMPLETE)
        turned_ext = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_extension_bottom) and self.cnt.get("rebound", 0) >= DEBOUNCE_BOTTOM_REBOUND
        stalled = (not self.full_extension_bottom) and self.stall_frames >= LOWERING_STALL_FRAMES

        if self.rep_started and not started_this_frame and self.state in ("LOWERING", "TOP", "CURLING") and (not stood_up) and is_seated_active and (returned_ext or turned_ext or rebounded or stalled):
            if (not self.peak_contraction_reached) and self.active_rep_frames < MIN_ACTIVE_REP_FRAMES:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                self.state = "EXTENDED" if (is_front_active and is_seated_active) else "WAITING"
                if self.state == "WAITING":
                    self.is_ready = False
                    self.ready_frames = 0
                    self._clear_baselines()
                return self._result(self.state, 100 if self.state == "EXTENDED" else 0, self.current_feedback, elbow_angle, cur_side)

            if not self._is_real_attempt() and self.is_front_view and self.full_extension_bottom:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                self.state = "EXTENDED"
                return self._result("EXTENDED", 100, self.current_feedback, elbow_angle, cur_side)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_front_view:
                reason = "Bad rep: Stay facing the camera (front view)! Sit and extend arm to reset."
            elif self.elbow_above_thigh:
                reason = "Bad rep: Keep your elbow braced against the inner side of your thigh, not on top of your leg!"
            elif self.elbow_outside_thigh:
                reason = "Bad rep: Tuck your elbow against the inner side of your thigh, not outside your leg!"
            elif not self.peak_contraction_reached and not self.full_extension_bottom:
                reason = "Bad rep: Half curl and no full stretch! Squeeze higher and extend fully."
            elif not self.peak_contraction_reached:
                reason = (
                    "Bad rep: Half rep! Curl all the way up toward your shoulder for a full squeeze."
                    if (self.min_elbow <= HALF_CURL_THRESHOLD_ANGLE or self.half_curl_reached)
                    else "Bad rep: Curl was too shallow! Lift forearm higher toward your shoulder."
                )
            elif not self.full_extension_bottom:
                reason = "Bad rep: Lower your arm all the way down into a full stretch!"
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI detected elbow unpinning or concentration-curl breakdown.")

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            done_side = self.active_side or cur_side
            lost_setup = not self.is_front_view
            th_str = f"abv_th={self.max_abv_thigh:+.2f}, in_kn={self.min_in_knee:+.2f}"
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[CONCENTRATION CURL REP #{rep_num} ({done_side}) -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_elbow={self.min_elbow:.1f}°, lift={self.max_elbow_lift:.2f}, swing={self.max_uarm_swing:.1f}°, sway={self.max_torso_sway:.2f}, {th_str}",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great Concentration Curl! Strict bicep isolation.")
                print(
                    f"[CONCENTRATION CURL REP #{rep_num} ({done_side}) -> GOOD REP] {ml_str} | min_elbow={self.min_elbow:.1f}°, "
                    f"lift={self.max_elbow_lift:.2f}, swing={self.max_uarm_swing:.1f}°, sway={self.max_torso_sway:.2f}, {th_str}",
                    flush=True,
                )

            # Never lock out continuous curls on form/ROM faults; only lock if front view lost or bent-arm stall
            self.pre_rep_buffer.clear()
            if lost_setup or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = elbow_angle if (stalled and not lost_setup) else None
                self._reset_rep_tracking()
            elif (turned_ext or (reason is not None and rebounded)) and is_front_active and is_seated_active and (not stood_up):
                self._start_new_curl(done_side, elbow_angle, landmarks, seed_pre_rep=False)
                self.prev_elbow, self.prev_wrist_y = elbow_angle, m["wrist_y"]
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "EXTENDED", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "EXTENDED" else int(60 + max(0.0, min(1.0, (REP_COMPLETE_ELBOW_ANGLE - elbow_angle) / 60.0)) * 40)
        if not self.is_front_view: score -= 35
        if self.elbow_above_thigh or self.elbow_outside_thigh: score -= 35
        if not self.full_extension_bottom: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.peak_contraction_reached and self.state == "LOWERING": score -= 30

        return self._result(self.state, max(0, score), self.current_feedback, elbow_angle, self.active_side or cur_side, self.peak_contraction_reached)
