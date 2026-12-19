import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Prone Plank Identity Guard
SETUP_MAX_SIDE_SPAN_RATIO = 0.46
ACTIVE_MAX_SIDE_SPAN_RATIO = 0.58
SETUP_MIN_HORIZONTAL_RATIO = 0.90
SETUP_MIN_WRIST_BELOW_SH = 0.28
SETUP_MAX_WRIST_X_OFFSET = 0.80
SETUP_ELBOW_MIN_ANGLE = 148.0
SETUP_BODY_MIN_ANGLE = 146.0
SETUP_KNEE_MIN_ANGLE = 148.0
SETUP_MAX_SETTLE_VELOCITY = 0.040
SETUP_MIN_READY_FRAMES = 8
UNLOCK_RESET_FRAMES = 4
MIN_VISIBILITY = 0.35
LEG_VISIBILITY = 0.40
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 12
PRE_REP_FRAMES = 5

# 2. Masked-Joint Identity Guard & Form Diagnostics
MIN_KNEE_STRAIGHT_ANGLE = 142.0
KNEE_SAG_MAX_ANGLE = 155.0
KNEE_SAG_FLOOR_RATIO = 0.14
MAX_WRIST_LIFT_DURING_REP = 0.24
ADVISORY_SAG_BODY_ANGLE = 148.0
EXTREME_SAG_BODY_ANGLE = 135.0
ADVISORY_PIKE_BODY_ANGLE = 144.0
EXTREME_PIKE_BODY_ANGLE = 122.0
ADVISORY_NECK_NEUTRAL_ANGLE = 130.0
ADVISORY_WRIST_Y_DIFF_RATIO = 0.22
ADVISORY_WRIST_X_STAGGER_RATIO = 0.34
ADVISORY_DROP_SPEED_MAX = 24.0
ADVISORY_SHOULDER_DROP_SPEED = 0.06

# 3. Push-Up Depth, Attempt Gate, Half-Rep & Turnaround Thresholds
DESCENT_START_ELBOW_ANGLE = 136.0
DESCENT_START_CLEARANCE_DEG = 8.0
DESCENT_START_SHOULDER_DROP = 0.035
DEBOUNCE_DESCENT_START = 3
MIN_ATTEMPT_ELBOW_ANGLE = 130.0
MIN_VALID_REP_ELBOW_DROP = 22.0
MIN_VALID_REP_SHOULDER_DROP = 0.060
MIN_ATTEMPT_FRAMES = 6
FULL_DEPTH_MAX_ELBOW_ANGLE = 95.0
MIN_SHOULDER_DROP_FOR_DEPTH = 0.11
DEEP_DROP_ELBOW_MAX = 106.0
DEEP_DROP_SHOULDER_MIN = 0.32
ASCENDING_START_ELBOW_ANGLE = 104.0
ASCENDING_MIN_RISE_DELTA = 8.0
EARLY_ASCENT_DELTA = 8.0
DEBOUNCE_HALF_REP = 3
REP_COMPLETE_ELBOW_ANGLE = 148.0
TOP_RETURN_MARGIN_DEG = 8.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_DROP_DELTA = 8.0
DEBOUNCE_TURNAROUND = 2
MIN_ASCENT_FOR_PARTIAL_REP = 16.0
PARTIAL_TOP_REBOUND_MIN_ANGLE = 115.0
PARTIAL_TOP_REBOUND_DELTA = 10.0
DEBOUNCE_TOP_REBOUND = 3
ASCENDING_STALL_FRAMES = 26
ASCENDING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_REDROP_DELTA = 14.0
DEBOUNCE_LOCKED_REDROP = 3

# 4. ST-GCN Settings & Feedback Lookup Tables
ML_FAULT_CONFIDENCE_THRESHOLD = 0.65
MIN_STGCN_REP_FRAMES = 4
SEQUENCE_LENGTH = 30
PUSHUP_MASKED_JOINTS = (13, 14, 15, 17, 18, 19)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("sag", "Bad rep: AI flagged core sagging! Squeeze glutes and keep a straight plank."),
    ("pike", "Bad rep: AI flagged hips piking up! Lower your butt in line with your back."),
    ("neck", "Bad rep: AI flagged neck craning! Keep your head neutral."),
    ("hands", "Bad rep: AI flagged uneven hand placement! Align both hands evenly."),
)
GOOD_REMINDERS = (
    ("sag", "Good rep! Reminder: Brace your core tightly to avoid slight hip sag."),
    ("pike", "Good rep! Reminder: Keep your hips slightly lower in line with your torso."),
    ("neck", "Good rep! Reminder: Keep your neck neutral without poking your chin."),
    ("hands", "Good rep! Reminder: Keep both hands aligned evenly under your shoulders."),
    ("fast_drop", "Good rep! Reminder: Control the negative and lower yourself slower."),
)


def _ema(prev, val, alpha=0.10):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class PushupTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = self.locked_bent_anchor = None
        self.post_rep_timer = self.plank_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Get down sideways on the floor into a straight plank, knees off floor"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        resolved = os.path.join("models", "tflite", "st_gcn_pushup.tflite")
        if os.path.exists(resolved):
            try:
                self.interpreter = Interpreter(model_path=resolved)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[PUSH-UP ST-GCN] Loaded {resolved} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[PUSH-UP ERROR] Failed to load {resolved}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[PUSH-UP ST-GCN] Model not found at {resolved}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.base_top_elbow = self.base_wrist_y = self.base_shoulder_y = None
        self.prev_setup_wrist = self.prev_setup_sh_y = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.depth_reached = False
        self.full_lockout_top = self.is_side_view = self.hands_planted = self.knees_off_floor = self.ml_ok = True
        self.rep_start_elbow = self.base_top_elbow if self.base_top_elbow is not None else 168.0
        self.min_elbow = self.min_body_angle = self.min_knee_angle = self.ascent_base_elbow = 180.0
        self.max_sh_drop = self.max_asc_elbow = self.stall_peak_elbow = 0.0
        self.stall_frames = 0
        self.prev_elbow = self.prev_sh_y = None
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
            self.min_elbow <= MIN_ATTEMPT_ELBOW_ANGLE
            and (self.rep_start_elbow - self.min_elbow) >= MIN_VALID_REP_ELBOW_DROP
            and self.max_sh_drop >= MIN_VALID_REP_SHOULDER_DROP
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
        """Canonical 2D sagittal torso normalization (Z-free & 100% mirror-invariant) matching prepare_fit3d_data.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)
        seq[:, PUSHUP_MASKED_JOINTS, :] = 0.0

        diff_sh = float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
        facing_sign = 1.0 if diff_sh >= 0.0 else -1.0
        if facing_sign < 0.0:
            for l_idx, r_idx in LR_SWAP_PAIRS:
                tmp = seq[:, l_idx, :].copy()
                seq[:, l_idx, :] = seq[:, r_idx, :]
                seq[:, r_idx, :] = tmp

        norm_seq = np.zeros_like(seq, dtype=np.float32)
        for i in range(SEQUENCE_LENGTH):
            frame = seq[i]
            center_xy = frame[2, :2].copy()
            torso_len = float(np.linalg.norm(frame[0, :2] - frame[2, :2]))
            if torso_len < 1e-5:
                torso_len = 1.0
            for j in range(25):
                if np.any(frame[j] != 0.0):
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
            print(f"[PUSH-UP ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[PUSH-UP ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_pushup(self, elbow, sh_drop, body_angle, landmarks, seed_pre_rep=True):
        prior_elbow, prior_sh_y = self.prev_elbow, self.prev_sh_y
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_elbow, self.prev_sh_y = prior_elbow, prior_sh_y
        self.state, self.rep_started = "DESCENDING", True
        self.rep_start_elbow = max(
            self.base_top_elbow if self.base_top_elbow is not None else elbow,
            prior_elbow if prior_elbow is not None else elbow,
        )
        self.min_elbow, self.min_body_angle, self.max_sh_drop = elbow, body_angle, max(0.0, sh_drop)
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, elbow=0.0, body=0.0, depth=False):
        return {
            "exercise": "Push-Up",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "elbow_angle": round(elbow, 1),
            "body_angle": round(body, 1),
            "depth_reached": depth,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        PL = self.mp_pose.PoseLandmark
        l_ear, r_ear = landmarks[PL.LEFT_EAR.value], landmarks[PL.RIGHT_EAR.value]
        l_core = (landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.LEFT_ELBOW.value], landmarks[PL.LEFT_WRIST.value], landmarks[PL.LEFT_HIP.value])
        r_core = (landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_ELBOW.value], landmarks[PL.RIGHT_WRIST.value], landmarks[PL.RIGHT_HIP.value])
        l_sh, r_sh, l_wr, r_wr = l_core[0], r_core[0], l_core[2], r_core[2]
        l_kn, r_kn = landmarks[PL.LEFT_KNEE.value], landmarks[PL.RIGHT_KNEE.value]
        l_an, r_an = landmarks[PL.LEFT_ANKLE.value], landmarks[PL.RIGHT_ANKLE.value]
        l_vis_min, r_vis_min = min(p.visibility for p in l_core), min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping frame_buffer
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow = self.prev_sh_y = self.prev_setup_wrist = self.prev_setup_sh_y = None
            self.cnt["desc_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.depth_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    self.current_feedback = "Bad rep: Finish locking out in plank before stepping out of view!"
                    print(f"[PUSH-UP REP #{self.good_reps + self.bad_reps} -> BAD REP] Reason: {self.current_feedback} | {ml_str}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.plank_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = self.active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Show full side profile on floor")

        self.out_of_view_frames = 0

        # Active-side lock
        if not self.rep_started or self.active_side is None:
            l_sum = sum(p.visibility for p in (*l_core, l_kn, l_an))
            r_sum = sum(p.visibility for p in (*r_core, r_kn, r_an))
            self.active_side = "RIGHT" if r_sum > l_sum else "LEFT"
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_elbow, self.prev_sh_y = "LEFT", None, None
            self.prev_setup_wrist = self.prev_setup_sh_y = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_elbow, self.prev_sh_y = "RIGHT", None, None
            self.prev_setup_wrist = self.prev_setup_sh_y = None

        ear, (sh, el, wr, hip), kn, an = (r_ear, r_core, r_kn, r_an) if self.active_side == "RIGHT" else (l_ear, l_core, l_kn, l_an)

        # Core sagittal plank kinematics
        elbow = calculate_angle(sh, el, wr)
        torso_len = max(math.hypot(sh.x - hip.x, sh.y - hip.y), 0.20)
        span_ratio = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = span_ratio <= SETUP_MAX_SIDE_SPAN_RATIO
        is_side_active = span_ratio <= ACTIVE_MAX_SIDE_SPAN_RATIO
        confirmed_low_elbow = max(elbow, self.prev_elbow) if (self.rep_started and self.prev_elbow is not None) else elbow

        kn_vis = kn.visibility >= LEG_VISIBILITY and 0.0 <= kn.y <= 1.05
        an_vis = an.visibility >= LEG_VISIBILITY and 0.0 <= an.y <= 1.05
        lower_ref = an if an_vis else (kn if kn_vis else None)
        body_angle = calculate_angle(sh, hip, lower_ref) if lower_ref is not None else 175.0
        knee_angle = calculate_angle(hip, kn, an) if (kn_vis and an_vis) else None
        neck_angle = calculate_angle(ear, sh, hip) if ear.visibility >= MIN_VISIBILITY else None

        dx_body = abs((lower_ref.x if lower_ref is not None else hip.x) - sh.x)
        dy_body = abs((lower_ref.y if lower_ref is not None else hip.y) - sh.y)
        is_horizontal = dx_body > dy_body * SETUP_MIN_HORIZONTAL_RATIO
        hands_under_sh = (wr.y - sh.y) / torso_len >= SETUP_MIN_WRIST_BELOW_SH and abs(wr.x - sh.x) / torso_len <= SETUP_MAX_WRIST_X_OFFSET

        is_knee_on_floor = False
        if knee_angle is not None:
            knee_sag_below_line = knee_angle < KNEE_SAG_MAX_ANGLE and kn.y > max(hip.y, an.y) + KNEE_SAG_FLOOR_RATIO * torso_len
            is_knee_on_floor = knee_angle < MIN_KNEE_STRAIGHT_ANGLE or knee_sag_below_line

        is_sagging_dir = is_piking_dir = False
        if lower_ref is not None and abs(lower_ref.x - sh.x) > 0.05:
            line_y = sh.y + ((hip.x - sh.x) / (lower_ref.x - sh.x)) * (lower_ref.y - sh.y)
            is_sagging_dir = hip.y > line_y + 0.015 * torso_len
            is_piking_dir = hip.y < line_y - 0.015 * torso_len

        wrist_lift = (self.base_wrist_y - wr.y) / torso_len if self.base_wrist_y is not None else 0.0
        sh_drop = (sh.y - self.base_shoulder_y) / torso_len if self.base_shoulder_y is not None else 0.0

        if self.prev_setup_wrist is not None and self.prev_setup_sh_y is not None:
            wr_vel = math.hypot(wr.x - self.prev_setup_wrist[0], wr.y - self.prev_setup_wrist[1]) / torso_len
            sh_vel = abs(sh.y - self.prev_setup_sh_y) / torso_len
            settled = wr_vel <= SETUP_MAX_SETTLE_VELOCITY and sh_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_wrist, self.prev_setup_sh_y = (wr.x, wr.y), sh.y

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Side View + Horizontal Prone Plank + Knees Off Floor + Settled)
        # ---------------------------------------------------------
        top_return_thresh = max(REP_COMPLETE_ELBOW_ANGLE, min(162.0, self.base_top_elbow - TOP_RETURN_MARGIN_DEG)) if self.base_top_elbow is not None else REP_COMPLETE_ELBOW_ANGLE
        is_arm_lockout = elbow >= top_return_thresh
        legs_straight_setup = (knee_angle is None or knee_angle >= SETUP_KNEE_MIN_ANGLE) and not is_knee_on_floor
        is_plank = (
            is_side_setup and is_horizontal and hands_under_sh and legs_straight_setup
            and elbow >= SETUP_ELBOW_MIN_ANGLE and body_angle >= SETUP_BODY_MIN_ANGLE
        )

        if is_plank:
            self.plank_frames = (self.plank_frames + 1) if (self.is_ready or settled) else max(0, self.plank_frames - 1)
            at_top = self.state in ("WAITING", "PLANK") and elbow >= top_return_thresh
            if not self.rep_started and (not self.is_ready or (at_top and settled)):
                self.base_top_elbow = _ema(self.base_top_elbow, elbow, 0.12)
                self.base_wrist_y = _ema(self.base_wrist_y, wr.y, 0.12)
                self.base_shoulder_y = _ema(self.base_shoulder_y, sh.y, 0.12)
            if self.plank_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.plank_frames = max(0, self.plank_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_horizontal:
                fb = "Get horizontal on floor in a straight plank"
            elif not is_side_setup:
                fb = "Turn sideways to the camera (side view required)"
            elif not hands_under_sh:
                fb = "Plant hands flat on the floor beneath your shoulders"
            elif not legs_straight_setup:
                fb = "Lift knees off the floor! Hold full toe plank"
            elif body_angle < SETUP_BODY_MIN_ANGLE:
                fb = "Straighten your hips into a flat plank line"
            elif elbow < SETUP_ELBOW_MIN_ANGLE:
                fb = "Press arms straight at the top of your plank"
            else:
                fb = "Hold steady in straight plank to begin..."
            return self._result("WAITING", 0, fb, elbow, body_angle)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("DESCENDING", "BOTTOM", "ASCENDING"):
            self.min_elbow = min(self.min_elbow, elbow)
            self.min_body_angle = min(self.min_body_angle, body_angle)
            self.max_sh_drop = max(self.max_sh_drop, sh_drop)
            if knee_angle is not None:
                self.min_knee_angle = min(self.min_knee_angle, knee_angle)

            if self._step_debounce("side", not is_side_active, 4):
                if self.is_side_view:
                    print(f"[PUSH-UP FAULT] Lost side view: ratio={span_ratio:.2f}", flush=True)
                self.is_side_view = False

            if self._step_debounce("hand_lift", wrist_lift > MAX_WRIST_LIFT_DURING_REP or wr.y < sh.y, 4):
                if self.hands_planted:
                    print(f"[PUSH-UP FAULT] Hands lifted off floor: lift={wrist_lift:.2f}", flush=True)
                self.hands_planted = False

            if self._step_debounce("knee_floor", is_knee_on_floor, 3):
                if self.knees_off_floor:
                    print(f"[PUSH-UP FAULT] Knees on floor / bent: knee_angle={knee_angle or 0.0:.1f}° (min={MIN_KNEE_STRAIGHT_ANGLE}°)", flush=True)
                self.knees_off_floor = False

            if self._step_debounce("m_sag", is_sagging_dir and body_angle < ADVISORY_SAG_BODY_ANGLE, 4): self.mild_flags.add("sag")
            if self._step_debounce("x_sag", is_sagging_dir and body_angle < EXTREME_SAG_BODY_ANGLE, 5): self.extreme_flags.add("sag")
            if self._step_debounce("m_pike", is_piking_dir and body_angle < ADVISORY_PIKE_BODY_ANGLE, 4): self.mild_flags.add("pike")
            if self._step_debounce("x_pike", is_piking_dir and body_angle < EXTREME_PIKE_BODY_ANGLE, 5): self.extreme_flags.add("pike")
            if self._step_debounce("m_neck", neck_angle is not None and neck_angle < ADVISORY_NECK_NEUTRAL_ANGLE, 4): self.mild_flags.add("neck")

            if l_wr.visibility > 0.45 and r_wr.visibility > 0.45:
                wr_asym = abs(l_wr.y - r_wr.y) / torso_len > ADVISORY_WRIST_Y_DIFF_RATIO or abs(l_wr.x - r_wr.x) / torso_len > ADVISORY_WRIST_X_STAGGER_RATIO
                if self._step_debounce("m_hands", wr_asym, 4):
                    self.mild_flags.add("hands")

            if self.state == "DESCENDING" and self.prev_elbow is not None and self.prev_sh_y is not None:
                if self._step_debounce("m_drop", (self.prev_elbow - elbow) > ADVISORY_DROP_SPEED_MAX and ((sh.y - self.prev_sh_y) / torso_len) > ADVISORY_SHOULDER_DROP_SPEED, 3):
                    self.mild_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (NO PING-PONG + CONTINUOUS TURNAROUND)
        # ---------------------------------------------------------
        started_this_frame = False
        descent_start_thresh = min(DESCENT_START_ELBOW_ANGLE, top_return_thresh - DESCENT_START_CLEARANCE_DEG)
        corroborated_descent = (
            is_side_active and is_horizontal and wr.y > sh.y
            and wrist_lift <= MAX_WRIST_LIFT_DURING_REP
            and elbow <= descent_start_thresh and sh_drop >= DESCENT_START_SHOULDER_DROP
        )

        if self.state == "LOCKED_FAULT":
            if is_plank:
                self.unlock_frames += 1
                self.cnt["redrop"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "PLANK", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Keep knees locked and lower chest."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and is_side_active and is_horizontal and wr.y > sh.y:
                    self.locked_bent_anchor = max(self.locked_bent_anchor, elbow)
                    if self._step_debounce("redrop", (self.locked_bent_anchor - elbow) >= LOCKED_BENT_REDROP_DELTA, DEBOUNCE_LOCKED_REDROP):
                        self.locked_bent_anchor = None
                        self._start_new_pushup(elbow, sh_drop, body_angle, landmarks, seed_pre_rep=False)
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, elbow, body_angle)

        is_full_depth = (
            (confirmed_low_elbow <= FULL_DEPTH_MAX_ELBOW_ANGLE and sh_drop >= MIN_SHOULDER_DROP_FOR_DEPTH)
            or (confirmed_low_elbow <= DEEP_DROP_ELBOW_MAX and sh_drop >= DEEP_DROP_SHOULDER_MIN)
        )

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "PLANK", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower chest toward the floor!"

        elif self.state == "PLANK":
            left_plank = not is_horizontal or not is_side_active or abs(wrist_lift) > 0.25 or (not legs_straight_setup and not corroborated_descent)
            if left_plank:
                self.cnt["desc_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.plank_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Resting. Hold straight toe plank sideways to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                if self._step_debounce("desc_start", corroborated_descent, DEBOUNCE_DESCENT_START):
                    self._start_new_pushup(elbow, sh_drop, body_angle, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Lower chest to 90 degrees..."

        elif self.state == "DESCENDING" and not started_this_frame:
            if is_full_depth:
                self.depth_reached, self.state, self.cnt["rev"] = True, "BOTTOM", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Depth hit! Drive floor away."
            elif self._step_debounce("rev", (elbow - self.min_elbow) >= EARLY_ASCENT_DELTA, DEBOUNCE_HALF_REP):
                self.state, self.ascent_base_elbow = "ASCENDING", self.min_elbow
                self.max_asc_elbow = self.stall_peak_elbow = elbow
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                self.current_feedback = "Incomplete depth! Pushing up early..."
                print(f"[PUSH-UP FAULT] Early reversal before depth: min_elbow={self.min_elbow:.1f}°, sh_drop={self.max_sh_drop:.2f}", flush=True)

        elif self.state == "BOTTOM" and elbow > ASCENDING_START_ELBOW_ANGLE and (elbow - self.min_elbow) >= ASCENDING_MIN_RISE_DELTA:
            self.state, self.ascent_base_elbow = "ASCENDING", self.min_elbow
            self.max_asc_elbow = self.stall_peak_elbow = elbow
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Push back to full lockout!"

        elif self.state == "ASCENDING":
            self.max_asc_elbow = max(self.max_asc_elbow, elbow)
            ascended_enough = (self.max_asc_elbow - self.ascent_base_elbow) >= MIN_ASCENT_FOR_PARTIAL_REP
            if not self.depth_reached and not ascended_enough and is_full_depth:
                self.depth_reached, self.state, self.stall_frames = True, "BOTTOM", 0
                self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Depth hit! Drive floor away."
            else:
                clean_turn = self.max_asc_elbow >= top_return_thresh and (self.max_asc_elbow - elbow) >= TURNAROUND_DROP_DELTA and sh_drop >= DESCENT_START_SHOULDER_DROP
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                rebound_cond = ascended_enough and PARTIAL_TOP_REBOUND_MIN_ANGLE <= self.max_asc_elbow < top_return_thresh and (self.max_asc_elbow - elbow) >= PARTIAL_TOP_REBOUND_DELTA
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

        if self.state in ("PLANK", "DESCENDING", "BOTTOM", "ASCENDING"):
            self.prev_elbow, self.prev_sh_y = elbow, sh.y
        else:
            self.prev_elbow = self.prev_sh_y = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_top = self._step_debounce("complete", self.rep_started and not started_this_frame and is_arm_lockout, DEBOUNCE_COMPLETE)
        turned_top = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_lockout_top) and self.cnt.get("rebound", 0) >= DEBOUNCE_TOP_REBOUND
        stalled = (not self.full_lockout_top) and self.stall_frames >= ASCENDING_STALL_FRAMES
        aborted_stand = (not self.hands_planted) and self.cnt.get("hand_lift", 0) >= 4

        if self.rep_started and not started_this_frame and self.state in ("ASCENDING", "BOTTOM", "DESCENDING") and (returned_top or turned_top or rebounded or stalled or aborted_stand):
            elbow_drop_total = self.rep_start_elbow - self.min_elbow
            if not self._is_real_attempt():
                self._reset_rep_tracking()
                if aborted_stand or not (is_side_active and is_horizontal):
                    self.state, self.is_ready, self.plank_frames = "WAITING", False, 0
                    self._clear_baselines()
                else:
                    self.state = "PLANK"
                return self._result(self.state, 100 if self.state == "PLANK" else 0, self.current_feedback, elbow, body_angle)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Stay sideways to the camera! Hold plank to reset."
            elif not self.hands_planted:
                reason = "Bad rep: Keep hands planted on the floor and complete the push-up!"
            elif not self.knees_off_floor:
                reason = "Bad rep: Knees touched floor or bent! Push-ups must be on toes."
            elif not self.depth_reached and not self.full_lockout_top:
                reason = "Bad rep: Half push-up and no full lockout! Lower to 90° and lock out at the top."
            elif not self.depth_reached:
                reason = "Bad rep: Half rep! Lower chest deeper until elbows reach ~90°."
            elif not self.full_lockout_top:
                reason = "Bad rep: Press all the way up to straight-arm plank lockout!"
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI detected broken plank or push-up posture breakdown.")
            elif "sag" in self.extreme_flags:
                reason = "Bad rep: Severe core collapse! Do not sag hips toward the floor."
            elif "pike" in self.extreme_flags:
                reason = "Bad rep: Severe hip pike! Keep shoulders, hips, and ankles in one straight line."

            rep_num = self.good_reps + self.bad_reps + 1
            lost_setup = (not self.is_side_view) or (not self.hands_planted)
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[PUSH-UP REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_elbow={self.min_elbow:.1f}° (drop={elbow_drop_total:.1f}°), "
                    f"sh_drop={self.max_sh_drop:.2f}, min_body={self.min_body_angle:.1f}°, min_knee={self.min_knee_angle:.1f}°",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great Push-Up! Clean depth and solid straight plank.")
                print(
                    f"[PUSH-UP REP #{rep_num} -> GOOD REP] {ml_str} | min_elbow={self.min_elbow:.1f}°, "
                    f"sh_drop={self.max_sh_drop:.2f}, min_body={self.min_body_angle:.1f}°, min_knee={self.min_knee_angle:.1f}°",
                    flush=True,
                )

            # Never lock out continuous sets on form/ROM faults; only lock if side view/hands were lost or mid-air stall
            if lost_setup or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = elbow if (stalled and not lost_setup) else None
                self._reset_rep_tracking()
            elif (turned_top or (reason is not None and rebounded)) and is_side_active and is_horizontal and wr.y > sh.y:
                self._start_new_pushup(elbow, sh_drop, body_angle, landmarks, seed_pre_rep=False)
                self.prev_elbow, self.prev_sh_y = elbow, sh.y
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "PLANK", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "PLANK" else int(60 + max(0.0, min(1.0, (REP_COMPLETE_ELBOW_ANGLE - elbow) / 60.0)) * 40)
        if not self.is_side_view: score -= 35
        if not self.hands_planted: score -= 35
        if not self.knees_off_floor: score -= 40
        if not self.full_lockout_top: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.depth_reached and self.state == "ASCENDING": score -= 30

        return self._result(self.state, max(0, score), self.current_feedback, elbow, body_angle, self.depth_reached)
