import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Side Profile, Upright Stance, Extended Pronated Arm Hang + Settled)
SETUP_ELBOW_MIN_ANGLE = 138.0
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.44
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.56
SETUP_MAX_TORSO_TILT_DEG = 26.0          # Blocks bent-over rows & floor planks
SETUP_MAX_SETTLE_VELOCITY = 0.055        # Prevents walk-in / dumbbell-pickup triggers
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 4
MIN_VISIBILITY = 0.35
EAR_VISIBILITY = 0.35
LEG_VISIBILITY = 0.45
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 15
PRE_REP_FRAMES = 5
BASELINE_ALPHA = 0.15

# 2. Hard Bad-Rep Cheat & Coaching Reminder Thresholds (Matched to dumbbell_biceps_curls.py, Pronated-Grip Tuned)
MAX_UPPER_ARM_FORWARD_DEG = 24.0         # Forward front-delt elbow swing
MAX_UPPER_ARM_BACKWARD_DEG = 24.0        # Backward elbow drag (rowing cheat)
MIN_VERTICAL_DROP_RATIO = 0.32           # Severe elbow elevation/shelf
MAX_TORSO_LEAN_BACK_DEG = 12.0           # Leaning back to heave weight
MAX_TORSO_LEAN_FORWARD_DEG = 22.0        # Excessive forward hunch
MAX_TORSO_SWING_RANGE_DEG = 12.0         # Dynamic torso rocking/whip
MAX_HIP_THRUST_RATIO = 0.28              # Hip thrust momentum cheat
MAX_BODY_BOB_RATIO = 0.18                # Vertical dip/bounce cheat
KNEE_BOUNCE_MAX_DEFLECTION = 18.0        # Leg-drive knee bounce (ST-GCN masks legs!)
CONCENTRIC_JERK_SPEED_MAX = 48.0         # Ballistic jerk launch speed
CONCENTRIC_WRIST_RISE_MIN = 0.09
ADVISORY_SHRUG_EAR_DROP_RATIO = 0.72     # Scale-invariant trap shrug reminder
ADVISORY_MIN_NECK_ANGLE = 126.0          # Forward head posture reminder
ADVISORY_ECCENTRIC_DROP_SPEED = 42.0     # Fast lowering reminder
ADVISORY_WRIST_DROP_MIN = 0.08

# 3. Reverse Curl ROM, Attempt Gate, Continuous Turnaround, Rebound & Stall Thresholds
FULL_CURL_PEAK_ANGLE = 76.0              # Pronated-grip peak contraction (<= 76°)
HALF_CURL_THRESHOLD_ANGLE = 110.0        # Stopping <= 110° short of 76° -> Half Rep (Bad Rep)
CURL_START_ELBOW_ANGLE = 130.0           # Flexing below 130° initiates CURLING (10° hysteresis)
DEBOUNCE_CURL_START = 2
MIN_ATTEMPT_ELBOW_ANGLE = 116.0
MIN_VALID_REP_ELBOW_GAIN = 20.0
MIN_ACTIVE_REP_FRAMES = 8
MIN_ATTEMPT_FRAMES = 6
LOWERING_START_ELBOW_ANGLE = 84.0
LOWERING_MIN_RISE_DELTA = 8.0
EARLY_REVERSAL_DELTA = 12.0
REP_COMPLETE_ELBOW_ANGLE = 140.0         # Pronated full bottom extension
DEBOUNCE_COMPLETE = 2
TURNAROUND_DROP_DELTA = 8.0
DEBOUNCE_TURNAROUND = 2
MIN_DESCENT_FOR_PARTIAL_REP = 20.0
PARTIAL_BOTTOM_REBOUND_MIN_ANGLE = 92.0
PARTIAL_BOTTOM_REBOUND_DELTA = 14.0
PARTIAL_BOTTOM_REBOUND_RISE_MIN = 0.05
DEBOUNCE_BOTTOM_REBOUND = 3
LOWERING_STALL_FRAMES = 26
LOWERING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_RECURL_DELTA = 14.0
DEBOUNCE_LOCKED_RECURL = 3

# 4. Debounce Limits & Full-Rep Z-Free 2D ST-GCN Settings
DEBOUNCE_PROFILE = 5
DEBOUNCE_ELBOW_ELEVATION = 4
DEBOUNCE_ELBOW_DRAG = 4
DEBOUNCE_TORSO = 4
DEBOUNCE_HIP_THRUST = 5
DEBOUNCE_BODY_BOB = 4
DEBOUNCE_KNEE = 5
DEBOUNCE_JERK = 3
DEBOUNCE_SHRUG = 5
DEBOUNCE_NECK = 5
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 4

ML_FAULT_CONFIDENCE_THRESHOLD = 0.70
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
REVERSE_CURL_MASKED_JOINTS = (3, 7, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 24)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

FAULT_SPECS = (
    ("profile", 35, "Bad rep: Stay in side view! Stand sideways and let arm hang to reset."),
    ("torso", 30, "Bad rep: Body momentum detected! Keep your torso still, do not swing or lean back."),
    ("hip", 25, "Bad rep: Do not thrust your hips forward to heave the weight!"),
    ("knee", 25, "Bad rep: Leg drive detected! Keep your knees still, lift with your forearms."),
    ("bob", 25, "Bad rep: Body bounce detected! Keep your upper body steady without dipping."),
    ("elev", 30, "Bad rep: Keep your elbow pinned at your side! Do not swing arm forward."),
    ("drag", 25, "Bad rep: Do not pull your elbow behind your ribs! Keep upper arm vertical."),
    ("jerk", 20, "Bad rep: Avoid jerking the weight up! Curl smoothly with forearm control."),
)
REMINDER_SPECS = (
    ("drop", 8, "Good rep! Reminder: Lower the weight a little slower for forearm control."),
    ("shrug", 5, "Good rep! Reminder: Keep your shoulders relaxed and down."),
    ("neck", 5, "Good rep! Reminder: Keep your head up and neck neutral."),
)


def _ema(prev, val, alpha=BASELINE_ALPHA):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class ReverseCurlTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.facing_sign = 1.0
        self.extended_frames = self.unlock_frames = 0
        self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.locked_bent_anchor = None
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Stand sideways to camera, let arm hang down (palms facing down)"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_reverse_curl.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[REVERSE CURL ST-GCN] Loaded {model_path} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[REVERSE CURL ERROR] Failed to load {model_path}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[REVERSE CURL ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.base_ear_sh = self.base_knee = self.base_hip_x = self.base_body_y = None
        self.last_extended_elbow = self.prev_setup_wrist = self.prev_setup_sh = self.prev_setup_side = None
        self.pre_torso_buf = []
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.peak_reached = self.half_curl_reached = False
        self.full_extension_bottom = self.ml_ok = True
        self.rep_start_elbow = REP_COMPLETE_ELBOW_ANGLE
        self.min_elbow = self.lowering_base_elbow = 180.0
        self.max_fwd_uarm = self.min_bwd_uarm = self.min_torso = self.max_torso = 0.0
        self.max_hip_shift = self.max_low_elbow = self.max_low_wrist_y = self.stall_peak_elbow = 0.0
        self.min_body_y, self.max_body_y = 1.0, 0.0
        self.stall_frames = self.active_rep_frames = 0
        self.active_side = self.prev_elbow = self.prev_wrist_y = self.prev_torso = self.prev_body_y = None
        self.faults = set()
        self.reminders = set()
        self.cnt = {}
        self.frame_buffer = []

    def _step_debounce(self, key, cond, limit):
        val = (self.cnt.get(key, 0) + 1) if cond else max(0, self.cnt.get(key, 0) - 1)
        self.cnt[key] = val
        return val >= limit

    def _check_fault(self, key, cond, limit, log_msg, fb_msg=None):
        if self._step_debounce(key, cond, limit):
            if key not in self.faults:
                print(f"[REVERSE CURL FAULT] {log_msg}", flush=True)
                self.faults.add(key)
            if fb_msg and self.post_rep_timer == 0:
                self.current_feedback = fb_msg

    def _is_real_attempt(self):
        if self.active_rep_frames < MIN_ACTIVE_REP_FRAMES:
            return False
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

        # Side-view far-arm occlusion lock: mirror camera-facing near arm ONLY when far elbow/wrist is occluded
        near_is_right = (self.active_side == "right") if self.active_side is not None else (
            (landmarks[12].visibility + landmarks[14].visibility + landmarks[16].visibility)
            >= (landmarks[11].visibility + landmarks[13].visibility + landmarks[15].visibility)
        )
        for l_ntu, r_ntu, l_mp, r_mp in ((5, 9, 13, 14), (6, 10, 15, 16)):
            lv, rv = landmarks[l_mp].visibility, landmarks[r_mp].visibility
            if near_is_right and rv >= MIN_VISIBILITY and lv < MIN_VISIBILITY:
                ntu[l_ntu, :2] = ntu[r_ntu, :2]
            elif (not near_is_right) and lv >= MIN_VISIBILITY and rv < MIN_VISIBILITY:
                ntu[r_ntu, :2] = ntu[l_ntu, :2]

        ntu[0] = (ntu[12] + ntu[16]) * 0.5
        ntu[2] = (ntu[4] + ntu[8]) * 0.5
        ntu[1] = (ntu[0] + ntu[2]) * 0.5
        ntu[20] = ntu[2]
        return ntu

    def _prepare_stgcn_sequence(self, rep_frames):
        """Canonical 2D standing sagittal normalization (90th-pct torso scale, Z=0, head+leg-masked, mirror-invariant, clipped ±5.0) matching prepare_raw_video.py."""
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

        torso_lens = np.linalg.norm(seq[:, 0, :2] - seq[:, 2, :2], axis=1)
        scale = max(float(np.percentile(torso_lens, 90)), 0.05)

        seq[:, REVERSE_CURL_MASKED_JOINTS, :] = 0.0
        norm_seq = np.zeros_like(seq, dtype=np.float32)
        for i in range(SEQUENCE_LENGTH):
            frame = seq[i]
            cx, cy = float(frame[2, 0]), float(frame[2, 1])
            for j in range(25):
                if np.any(frame[j] != 0.0):
                    norm_seq[i, j, 0] = np.clip(facing_sign * (frame[j, 0] - cx) / scale, -5.0, 5.0)
                    norm_seq[i, j, 1] = np.clip((frame[j, 1] - cy) / scale, -5.0, 5.0)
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
            n_elx = float(np.max(0.5 * (seq[:, 5, 0] + seq[:, 9, 0])))
            n_elxr = float(np.ptp(0.5 * (seq[:, 5, 0] + seq[:, 9, 0])))
            n_hx = float(np.max(seq[:, 0, 0]))
            print(f"[REVERSE CURL ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f} | in_span={n_span:.2f}, in_elX={n_elx:+.2f}, in_elXr={n_elxr:.2f}, in_hX={n_hx:+.2f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[REVERSE CURL ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_curl(self, signed_torso, body_y, use_right, facing_sign, landmarks, seed_pre_rep=True):
        p_el, p_wr, p_to, p_by = self.prev_elbow, self.prev_wrist_y, self.prev_torso, self.prev_body_y
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_elbow, self.prev_wrist_y, self.prev_torso, self.prev_body_y = p_el, p_wr, p_to, p_by
        self.state, self.rep_started = "CURLING", True
        self.active_side = "right" if use_right else "left"
        self.facing_sign = facing_sign
        anchor = self.last_extended_elbow if self.last_extended_elbow is not None else REP_COMPLETE_ELBOW_ANGLE
        self.rep_start_elbow = max(anchor, p_el if p_el is not None else anchor)
        seed_torso = p_to if p_to is not None else signed_torso
        seed_body = p_by if p_by is not None else (self.base_body_y if self.base_body_y is not None else body_y)
        if len(self.pre_torso_buf) >= 2:
            hi = max(min(self.pre_torso_buf[i], self.pre_torso_buf[i - 1]) for i in range(1, len(self.pre_torso_buf)))
            lo = min(max(self.pre_torso_buf[i], self.pre_torso_buf[i - 1]) for i in range(1, len(self.pre_torso_buf)))
            self.min_torso, self.max_torso = min(lo, hi, seed_torso), max(lo, hi, seed_torso)
        else:
            self.min_torso = self.max_torso = seed_torso
        self.pre_torso_buf = []
        self.min_body_y = self.max_body_y = seed_body
        self.active_rep_frames = 1
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, elbow=0.0, depth=False):
        return {
            "exercise": "Reverse Curl",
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
        l_core = (
            landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.LEFT_ELBOW.value],
            landmarks[PL.LEFT_WRIST.value], landmarks[PL.LEFT_HIP.value],
        )
        r_core = (
            landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_ELBOW.value],
            landmarks[PL.RIGHT_WRIST.value], landmarks[PL.RIGHT_HIP.value],
        )
        l_sh, _, _, _ = l_core
        r_sh, _, _, _ = r_core
        l_kn, r_kn = landmarks[PL.LEFT_KNEE.value], landmarks[PL.RIGHT_KNEE.value]
        l_an, r_an = landmarks[PL.LEFT_ANKLE.value], landmarks[PL.RIGHT_ANKLE.value]

        l_vis_min = min(p.visibility for p in l_core)
        r_vis_min = min(p.visibility for p in r_core)
        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: per-joint min visibility on sh/el/wr/hip
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow = self.prev_wrist_y = self.prev_torso = self.prev_body_y = None
            self.prev_setup_wrist = self.prev_setup_sh = self.prev_setup_side = None
            self.cnt["curl_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and ("profile" not in self.faults or self.peak_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Finish lowering your arm before stepping out of view!"
                    print(f"[REVERSE CURL REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | {ml_str} | min_elbow={self.min_elbow:.1f}°", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.extended_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Show your arm and torso (side view)")

        self.out_of_view_frames = 0

        # Active-side lock
        if self.rep_started and self.active_side is not None:
            if self.active_side == "right" and r_vis_min >= MIN_VISIBILITY:
                use_right = True
            elif self.active_side == "left" and l_vis_min >= MIN_VISIBILITY:
                use_right = False
            else:
                use_right = sum(p.visibility for p in r_core) >= sum(p.visibility for p in l_core)
        else:
            use_right = sum(p.visibility for p in r_core) >= sum(p.visibility for p in l_core)

        ear, (sh, el, wr, hip), kn, an = (r_ear, r_core, r_kn, r_an) if use_right else (l_ear, l_core, l_kn, l_an)

        # Facing direction (+1 right, -1 left), locked during active rep
        ear_vis = ear.visibility >= EAR_VISIBILITY
        if not self.rep_started:
            if nose.visibility >= MIN_VISIBILITY and ear_vis and abs(nose.x - ear.x) > 0.012:
                self.facing_sign = 1.0 if (nose.x - ear.x) >= 0.0 else -1.0
            elif nose.visibility >= MIN_VISIBILITY and abs(nose.x - sh.x) > 0.015:
                self.facing_sign = 1.0 if (nose.x - sh.x) >= 0.0 else -1.0
            elif abs(wr.x - el.x) > 0.02:
                self.facing_sign = 1.0 if (wr.x - el.x) >= 0.0 else -1.0
        facing = self.facing_sign

        # Sagittal joint angles & anatomical scales
        elbow = calculate_angle(sh, el, wr)
        uarm_mag = calculate_angle(hip, sh, el)
        neck_angle = calculate_angle(ear, sh, hip)
        cross_tu = (hip.x - sh.x) * (el.y - sh.y) - (hip.y - sh.y) * (el.x - sh.x)
        signed_uarm = (1.0 if (-facing * cross_tu) >= 0.0 else -1.0) * uarm_mag

        legs_vis = min(kn.visibility, an.visibility) >= LEG_VISIBILITY and 0.0 <= kn.y <= 1.05 and 0.0 <= an.y <= 1.05
        knee_angle = calculate_angle(hip, kn, an) if legs_vis else None
        upper_arm_len = max(math.hypot(sh.x - el.x, sh.y - el.y), 0.10)
        torso_len = max(math.hypot(sh.x - hip.x, sh.y - hip.y), 0.18)
        ear_sh_ratio = abs(sh.y - ear.y) / torso_len
        signed_torso = math.degrees(math.atan2(facing * (sh.x - hip.x), max(hip.y - sh.y, 0.05)))
        body_y = 0.5 * (sh.y + hip.y)

        span_ratio = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = span_ratio < SETUP_MAX_SHOULDER_SPAN_RATIO
        is_side_active = span_ratio < ACTIVE_MAX_SHOULDER_SPAN_RATIO
        is_upright_setup = (hip.y > sh.y) and abs(signed_torso) <= SETUP_MAX_TORSO_TILT_DEG
        is_upright_active = (hip.y > sh.y) and abs(signed_torso) <= (SETUP_MAX_TORSO_TILT_DEG + 12.0)
        confirmed_low_elbow = max(elbow, self.prev_elbow) if (self.rep_started and self.prev_elbow is not None) else elbow

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Side View + Upright Stance + Extended Arm + Settled)
        # ---------------------------------------------------------
        is_arm_extended = elbow >= REP_COMPLETE_ELBOW_ANGLE
        is_setup_ready = is_side_setup and is_upright_setup and (elbow >= SETUP_ELBOW_MIN_ANGLE)

        if self.prev_setup_side != use_right:
            self.prev_setup_wrist = self.prev_setup_sh = None
            self.prev_setup_side = use_right

        if self.prev_setup_wrist is not None and self.prev_setup_sh is not None:
            wr_vel = math.hypot(wr.x - self.prev_setup_wrist[0], wr.y - self.prev_setup_wrist[1]) / torso_len
            sh_vel = math.hypot(sh.x - self.prev_setup_sh[0], sh.y - self.prev_setup_sh[1]) / torso_len
            settled = wr_vel <= SETUP_MAX_SETTLE_VELOCITY and sh_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_wrist, self.prev_setup_sh = (wr.x, wr.y), (sh.x, sh.y)

        if is_arm_extended:
            self.last_extended_elbow = elbow

        if is_setup_ready:
            self.extended_frames = (self.extended_frames + 1) if (self.is_ready or settled) else max(0, self.extended_frames - 1)
            if not self.rep_started:
                if ear_vis and (settled or self.base_ear_sh is None):
                    self.base_ear_sh = _ema(self.base_ear_sh, ear_sh_ratio)
                if legs_vis and knee_angle is not None and (settled or self.base_knee is None):
                    self.base_knee = _ema(self.base_knee, knee_angle)
                if settled or self.base_hip_x is None:
                    self.base_hip_x = _ema(self.base_hip_x, hip.x)
                    self.base_body_y = _ema(self.base_body_y, body_y)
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
            elif elbow < SETUP_ELBOW_MIN_ANGLE:
                fb = "Let your arm hang straight down (palms facing down) to start"
            else:
                fb = "Hold steady at full extension to begin..."
            return self._result("WAITING", 0, fb, elbow)

        # ---------------------------------------------------------
        # 2. KINEMATIC TRIPWIRES (HARD CHEATS + ADVISORY REMINDERS)
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("CURLING", "TOP", "LOWERING"):
            self.min_elbow = min(self.min_elbow, confirmed_low_elbow)
            self.max_fwd_uarm = max(self.max_fwd_uarm, signed_uarm)
            self.min_bwd_uarm = min(self.min_bwd_uarm, signed_uarm)
            if self.prev_torso is not None:
                self.min_torso = min(self.min_torso, max(signed_torso, self.prev_torso))
                self.max_torso = max(self.max_torso, min(signed_torso, self.prev_torso))
            if self.prev_body_y is not None:
                self.min_body_y = min(self.min_body_y, max(body_y, self.prev_body_y))
                self.max_body_y = max(self.max_body_y, min(body_y, self.prev_body_y))

            self._check_fault("profile", not is_side_active, DEBOUNCE_PROFILE,
                              f"Lost side view: shoulder_span_ratio={span_ratio:.2f}", "Stay sideways to the camera!")

            drop_ratio = (el.y - sh.y) / upper_arm_len
            self._check_fault("elev", signed_uarm > MAX_UPPER_ARM_FORWARD_DEG or drop_ratio < MIN_VERTICAL_DROP_RATIO, DEBOUNCE_ELBOW_ELEVATION,
                              f"Obvious forward elbow swing: signed_uarm={signed_uarm:.1f}°, drop_ratio={drop_ratio:.2f}", "Keep your elbow pinned at your side!")

            self._check_fault("drag", signed_uarm < -MAX_UPPER_ARM_BACKWARD_DEG, DEBOUNCE_ELBOW_DRAG,
                              f"Obvious backward elbow drag (rowing cheat): signed_uarm={signed_uarm:.1f}°", "Do not pull your elbow behind your ribs!")

            torso_swing = self.max_torso - self.min_torso
            torso_bad = signed_torso < -MAX_TORSO_LEAN_BACK_DEG or signed_torso > MAX_TORSO_LEAN_FORWARD_DEG or torso_swing > MAX_TORSO_SWING_RANGE_DEG
            self._check_fault("torso", torso_bad, DEBOUNCE_TORSO,
                              f"Obvious torso momentum/whip: tilt={signed_torso:.1f}°, range={torso_swing:.1f}°", "Keep your torso still — stop swinging your body!")

            if self.base_hip_x is not None:
                hip_shift = abs(hip.x - self.base_hip_x) / torso_len
                self.max_hip_shift = max(self.max_hip_shift, hip_shift)
                self._check_fault("hip", hip_shift > MAX_HIP_THRUST_RATIO, DEBOUNCE_HIP_THRUST,
                                  f"Obvious hip thrust: shift={hip_shift:.2f}", "Lock your hips in place — do not thrust forward!")

            bob_range = (self.max_body_y - self.min_body_y) / torso_len
            bob_base = abs(body_y - self.base_body_y) / torso_len if self.base_body_y is not None else 0.0
            self._check_fault("bob", max(bob_range, bob_base) > MAX_BODY_BOB_RATIO, DEBOUNCE_BODY_BOB,
                              f"Obvious vertical body bounce: bob_range={bob_range:.2f}, bob_base={bob_base:.2f}", "Do not dip or bounce your body to lift the weight!")

            knee_def = abs(knee_angle - self.base_knee) if (legs_vis and knee_angle is not None and self.base_knee is not None) else 0.0
            self._check_fault("knee", knee_def > KNEE_BOUNCE_MAX_DEFLECTION, DEBOUNCE_KNEE,
                              f"Obvious knee bounce: deflection={knee_def:.1f}°", "Keep your knees still — do not use leg drive!")

            if self._step_debounce("shrug", ear_vis and self.base_ear_sh is not None and ear_sh_ratio < self.base_ear_sh * ADVISORY_SHRUG_EAR_DROP_RATIO, DEBOUNCE_SHRUG):
                self.reminders.add("shrug")
            if self._step_debounce("neck", ear_vis and neck_angle < ADVISORY_MIN_NECK_ANGLE, DEBOUNCE_NECK):
                self.reminders.add("neck")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (NO PING-PONG + CONTINUOUS TURNAROUNDS)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_setup_ready:
                self.unlock_frames += 1
                self.cnt["recurl"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "EXTENDED", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Curl the weight up with palms down."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and is_side_active and is_upright_active:
                    self.locked_bent_anchor = max(self.locked_bent_anchor, elbow)
                    if self._step_debounce("recurl", (self.locked_bent_anchor - elbow) >= LOCKED_BENT_RECURL_DELTA and elbow < CURL_START_ELBOW_ANGLE, DEBOUNCE_LOCKED_RECURL):
                        self.locked_bent_anchor = None
                        self._start_new_curl(signed_torso, body_y, use_right, facing, landmarks, seed_pre_rep=False)
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, elbow)

        is_peak = confirmed_low_elbow <= FULL_CURL_PEAK_ANGLE

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "EXTENDED", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Curl the weight up with palms facing down!"

        elif self.state == "EXTENDED":
            if not (is_side_active and is_upright_active):
                self.cnt["curl_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.extended_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Stepped away. Stand sideways with arm hanging to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                self.pre_torso_buf.append(signed_torso)
                if len(self.pre_torso_buf) > 6:
                    self.pre_torso_buf.pop(0)
                if self._step_debounce("curl_start", elbow < CURL_START_ELBOW_ANGLE, DEBOUNCE_CURL_START):
                    self._start_new_curl(signed_torso, body_y, use_right, facing, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Curl up toward your chest, keep elbows pinned..."

        elif self.state == "CURLING" and not started_this_frame:
            if is_peak:
                self.peak_reached, self.state, self.cnt["rev"] = True, "TOP", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Good squeeze! Lower the weight with control."
            elif self._step_debounce("rev", (elbow - self.min_elbow) > EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP):
                if self.min_elbow <= HALF_CURL_THRESHOLD_ANGLE:
                    self.half_curl_reached = True
                self.state, self.lowering_base_elbow = "LOWERING", self.min_elbow
                self.max_low_elbow = self.stall_peak_elbow = elbow
                self.max_low_wrist_y = wr.y
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Incomplete curl: Lowering before full squeeze..."
                print(f"[REVERSE CURL FAULT] Early reversal before peak contraction: min_elbow={self.min_elbow:.1f}°", flush=True)

        elif self.state == "TOP" and elbow > LOWERING_START_ELBOW_ANGLE and (elbow - self.min_elbow) >= LOWERING_MIN_RISE_DELTA:
            self.state, self.lowering_base_elbow = "LOWERING", self.min_elbow
            self.max_low_elbow = self.stall_peak_elbow = elbow
            self.max_low_wrist_y = wr.y
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower your arm all the way down with control..."

        elif self.state == "LOWERING":
            confirmed_high = min(elbow, self.prev_elbow) if self.prev_elbow is not None else elbow
            self.max_low_elbow = max(self.max_low_elbow, confirmed_high)
            self.max_low_wrist_y = max(self.max_low_wrist_y, wr.y)
            lowered_enough = (self.max_low_elbow - self.lowering_base_elbow) >= MIN_DESCENT_FOR_PARTIAL_REP

            if not self.peak_reached and not lowered_enough and is_peak:
                self.peak_reached, self.half_curl_reached, self.state = True, False, "TOP"
                self.stall_frames = self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Good squeeze! Lower the weight with control."
            else:
                clean_turn = self.max_low_elbow >= REP_COMPLETE_ELBOW_ANGLE and (self.max_low_elbow - elbow) >= TURNAROUND_DROP_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                wrist_rise = (self.max_low_wrist_y - wr.y) / torso_len
                rebound_cond = (
                    lowered_enough and PARTIAL_BOTTOM_REBOUND_MIN_ANGLE <= self.max_low_elbow < REP_COMPLETE_ELBOW_ANGLE
                    and (self.max_low_elbow - elbow) > PARTIAL_BOTTOM_REBOUND_DELTA
                    and (wrist_rise >= PARTIAL_BOTTOM_REBOUND_RISE_MIN or (self.max_low_elbow - elbow) > PARTIAL_BOTTOM_REBOUND_DELTA + 6.0)
                )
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

        # Record NTU-25 frames & speed checks
        if self.rep_started and not started_this_frame and self.state in ("CURLING", "TOP", "LOWERING"):
            self.active_rep_frames += 1
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.rep_started and self.state in ("CURLING", "TOP", "LOWERING") and self.prev_elbow is not None and self.prev_wrist_y is not None:
            if self.state == "CURLING":
                curl_spd, wr_rise = self.prev_elbow - elbow, (self.prev_wrist_y - wr.y) / torso_len
                self._check_fault("jerk", curl_spd > CONCENTRIC_JERK_SPEED_MAX and wr_rise > CONCENTRIC_WRIST_RISE_MIN, DEBOUNCE_JERK,
                                  f"Extreme ballistic jerk launch: curl_speed={curl_spd:.1f} deg/frame, wrist_rise={wr_rise:.2f}")
            elif self.state == "LOWERING" and not started_this_frame:
                drop_spd, wr_drop = elbow - self.prev_elbow, (wr.y - self.prev_wrist_y) / torso_len
                if self._step_debounce("drop", drop_spd > ADVISORY_ECCENTRIC_DROP_SPEED and wr_drop > ADVISORY_WRIST_DROP_MIN, DEBOUNCE_DROP):
                    self.reminders.add("drop")

        if self.state in ("EXTENDED", "CURLING", "TOP", "LOWERING"):
            self.prev_elbow, self.prev_wrist_y, self.prev_torso, self.prev_body_y = elbow, wr.y, signed_torso, body_y
        else:
            self.prev_elbow = self.prev_wrist_y = self.prev_torso = self.prev_body_y = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_ext = self._step_debounce("complete", self.rep_started and not started_this_frame and is_arm_extended, DEBOUNCE_COMPLETE)
        turned_ext = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_extension_bottom) and self.cnt.get("rebound", 0) >= DEBOUNCE_BOTTOM_REBOUND
        stalled = (not self.full_extension_bottom) and self.stall_frames >= LOWERING_STALL_FRAMES

        if self.rep_started and not started_this_frame and self.state in ("LOWERING", "TOP", "CURLING") and (returned_ext or turned_ext or rebounded or stalled):
            if not self._is_real_attempt():
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                if is_side_active and is_upright_active:
                    self.state = "EXTENDED"
                    return self._result("EXTENDED", 100, self.current_feedback, elbow)
                self.state, self.is_ready, self.extended_frames = "WAITING", False, 0
                self._clear_baselines()
                return self._result("WAITING", 0, "Stepped away. Stand sideways with arm hanging to resume.", elbow)

            if self.min_torso < -MAX_TORSO_LEAN_BACK_DEG or (self.max_torso - self.min_torso) > MAX_TORSO_SWING_RANGE_DEG:
                self.faults.add("torso")
            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = next((msg for k, _, msg in FAULT_SPECS if k in self.faults), None)

            if reason is None:
                if not self.peak_reached and not self.full_extension_bottom:
                    reason = "Bad rep: Half rep and no full stretch! Curl higher and extend fully."
                elif not self.peak_reached:
                    reason = (
                        f"Bad rep: Half rep! Curl higher past {int(FULL_CURL_PEAK_ANGLE)}° for a full forearm squeeze."
                        if (self.min_elbow <= HALF_CURL_THRESHOLD_ANGLE or self.half_curl_reached)
                        else "Bad rep: Movement was too shallow! Curl forearms higher."
                    )
                elif not self.full_extension_bottom:
                    reason = "Bad rep: Extend your arm all the way down into a full stretch!"
                elif not self.ml_ok:
                    reason = "Bad rep: AI detected elbow drift or reverse-curl mechanics breakdown."

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            torso_swing = self.max_torso - self.min_torso
            lost_profile = "profile" in self.faults
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[REVERSE CURL REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | min_elbow={self.min_elbow:.1f}°, "
                    f"max_low_elbow={self.max_low_elbow:.1f}°, uarm=[{self.min_bwd_uarm:.1f}°, {self.max_fwd_uarm:.1f}°], "
                    f"torso_swing={torso_swing:.1f}°, hip_shift={self.max_hip_shift:.2f}",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, _, msg in REMINDER_SPECS if k in self.reminders),
                                             "Great Reverse Curl! Clean isolation and full range.")
                print(
                    f"[REVERSE CURL REP #{rep_num} -> GOOD REP] {ml_str} | min_elbow={self.min_elbow:.1f}°, "
                    f"uarm=[{self.min_bwd_uarm:.1f}°, {self.max_fwd_uarm:.1f}°], torso_swing={torso_swing:.1f}°",
                    flush=True,
                )

            # Never lock out continuous sets on normal form/ROM faults; only lock if side view lost or arm stalled mid-air
            self.pre_rep_buffer.clear()
            if lost_profile or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = elbow if (stalled and not lost_profile) else None
                self._reset_rep_tracking()
            elif (turned_ext or (reason is not None and rebounded)) and is_side_active and is_upright_active:
                self._start_new_curl(signed_torso, body_y, use_right, facing, landmarks, seed_pre_rep=False)
                self.prev_elbow, self.prev_wrist_y = elbow, wr.y
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "EXTENDED", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "EXTENDED" else int(60 + max(0.0, min(1.0, (REP_COMPLETE_ELBOW_ANGLE - elbow) / 65.0)) * 40)
        score -= sum(pen for k, pen, _ in FAULT_SPECS if k in self.faults)
        score -= sum(pen for k, pen, _ in REMINDER_SPECS if k in self.reminders)
        if not self.full_extension_bottom: score -= 25
        if not self.ml_ok: score -= 25
        if not self.peak_reached and self.state == "LOWERING": score -= 20

        return self._result(self.state, max(0, score), self.current_feedback, elbow, self.peak_reached)
