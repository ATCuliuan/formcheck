import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Standing Identity Guard (Side View, Standing Tall + Settled)
SETUP_KNEE_MIN_ANGLE = 152.0
SETUP_HIP_MIN_ANGLE = 148.0
SETUP_MAX_SIDE_SPAN_RATIO = 0.45
ACTIVE_MAX_SIDE_SPAN_RATIO = 0.58
SETUP_MAX_SETTLE_VELOCITY = 0.045
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 6
LANDING_COOLDOWN_FRAMES = 5
MIN_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 14

# 2. Scale-Invariant Burpee & Push-Up Phase Thresholds (Normalized to Standing Height)
DROP_KNEE_MAX_ANGLE = 122.0
DROP_HIP_MAX_ANGLE = 108.0
DEBOUNCE_DROP_START = 2
PLANK_HORIZONTAL_RATIO = 0.85
PLANK_MIN_SPAN_TO_HEIGHT = 0.48
PLANK_BODY_MIN_ANGLE = 135.0
HALF_PLANK_BODY_MIN_ANGLE = 115.0
PUSHUP_FULL_DEPTH_ELBOW = 104.0
PUSHUP_HALF_DEPTH_ELBOW = 126.0
ASCENT_VERTICAL_RATIO = 0.52
REP_COMPLETE_KNEE_ANGLE = 150.0
REP_COMPLETE_HIP_ANGLE = 145.0
MIN_JUMP_HEIGHT_RATIO = 0.020
DEBOUNCE_JUMP = 1
JUMP_GRACE_FRAMES = 16
MIN_ATTEMPT_FRAMES = 6
PRE_REP_FRAMES = 4

# 3. Form Diagnostics & Extreme Safety Nets
ADVISORY_HIP_SAG_ANGLE = 144.0
EXTREME_HIP_SAG_ANGLE = 126.0
ADVISORY_ELBOW_FLARE_TILT = 35.0
VERTICAL_CHECK_ELBOW_ANGLE = 120.0
DEBOUNCE_PROFILE = 4
DEBOUNCE_DIAG = 3
DEBOUNCE_EXTREME = 3

# 4. ST-GCN Settings & Feedback Lookup Tables
ML_FAULT_CONFIDENCE_THRESHOLD = 0.72
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
BURPEES_MASKED_JOINTS = (15, 19)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("sag", "Bad rep: AI flagged hips sagging in plank! Brace your core tight."),
    ("flare", "Bad rep: AI flagged push-up elbows flaring out! Tuck elbows back."),
)
EXTREME_SAFETY = (
    ("sag", "Bad rep: Severe hip sag in plank! Squeeze glutes and keep a straight line."),
)
GOOD_REMINDERS = (
    ("sag", "Good rep! Reminder: Brace your core tightly in the plank."),
    ("flare", "Good rep! Reminder: Keep elbows tucked slightly back on the push-up."),
)


def _ema(prev, val, alpha=0.10):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class BurpeesTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = None
        self.post_rep_timer = self.cooldown_timer = self.standing_frames = self.unlock_frames = 0
        self.out_of_view_frames = self.rest_exit_frames = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Stand tall sideways to the camera to begin"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        resolved = os.path.join("models", "tflite", "st_gcn_burpees.tflite")
        if os.path.exists(resolved):
            try:
                self.interpreter = Interpreter(model_path=resolved)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[BURPEES ST-GCN] Loaded {resolved} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[BURPEES ERROR] Failed to load {resolved}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[BURPEES ST-GCN] Model not found at {resolved}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.base_ankle_y = self.base_standing_height = None
        self.prev_setup_sh = self.prev_setup_hip = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.floor_reached = self.plank_reached = self.half_plank_reached = False
        self.pushup_depth_reached = self.half_pushup_reached = self.jump_finished = False
        self.is_side_view = self.ml_ok = True
        self.min_elbow = self.min_plank_body = 180.0
        self.max_plank_body = self.peak_jump_lift = 0.0
        self.rep_floor_ankle_y = None
        self.finish_wait_frames = 0
        self.prev_elbow = self.prev_body = None
        self.mild_flags = set()
        self.extreme_flags = set()
        self.cnt = {}
        self.frame_buffer = []

    def _start_new_rep(self, landmarks):
        seed_frames = list(self.pre_rep_buffer)
        self._reset_rep_tracking()
        self.state, self.rep_started = "DROPPING", True
        self.rep_floor_ankle_y = self.base_ankle_y
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _step_debounce(self, key, cond, limit):
        val = (self.cnt.get(key, 0) + 1) if cond else max(0, self.cnt.get(key, 0) - 1)
        self.cnt[key] = val
        return val >= limit

    def _is_real_attempt(self):
        if self.plank_reached or self.half_plank_reached:
            return True
        return self.floor_reached and len(self.frame_buffer) >= MIN_ATTEMPT_FRAMES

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
        seq[:, BURPEES_MASKED_JOINTS, :] = 0.0

        sh = seq[:, 2, :2]
        an = 0.5 * (seq[:, 14, :2] + seq[:, 18, :2])
        vd = np.abs(an[:, 1] - sh[:, 1])
        hs = np.abs(an[:, 0] - sh[:, 0])
        horiz = hs > (vd * 0.75)
        plank_dx = float(np.mean(seq[horiz, 2, 0] - seq[horiz, 0, 0])) if np.any(horiz) else float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
        head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
        cue = plank_dx if abs(plank_dx) >= 0.02 else head_dx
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
            print(f"[BURPEES ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[BURPEES ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _result(self, state, form_score, feedback, elbow=0.0, knee=0.0, hip=0.0, depth=False):
        return {
            "exercise": "Burpees",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "elbow_angle": round(elbow, 1),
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
        l_vis_min = min(p.visibility for p in (l_sh, l_el, l_hip, l_kn, l_an))
        r_vis_min = min(p.visibility for p in (r_sh, r_el, r_hip, r_kn, r_an))

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1
        if self.cooldown_timer > 0:
            self.cooldown_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping frame_buffer
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow = self.prev_body = None
            self.prev_setup_sh = self.prev_setup_hip = None
            self.cnt["drop_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.state in ("PLANK", "ASCENDING", "FINISHING")):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    self.current_feedback = "Bad rep: Finish standing and jumping inside the frame!"
                    print(f"[BURPEES REP #{self.good_reps + self.bad_reps} -> BAD REP] Reason: {self.current_feedback} | {ml_str}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.standing_frames = self.unlock_frames = self.cooldown_timer = self.rest_exit_frames = 0
                self.active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Step back: Full side profile must be visible")

        self.out_of_view_frames = 0

        # Active-side lock
        if not self.rep_started or self.active_side is None:
            self.active_side = "RIGHT" if sum(p.visibility for p in r_core) > sum(p.visibility for p in l_core) else "LEFT"
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_elbow, self.prev_body = "LEFT", None, None
            self.prev_setup_sh = self.prev_setup_hip = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_elbow, self.prev_body = "RIGHT", None, None
            self.prev_setup_sh = self.prev_setup_hip = None

        sh, el, wr, hip, kn, an = r_core if self.active_side == "RIGHT" else l_core

        # Core side-view angles
        elbow = calculate_angle(sh, el, wr)
        knee = calculate_angle(hip, kn, an)
        hip_ang = calculate_angle(sh, hip, kn)
        body_ang = calculate_angle(sh, hip, an)
        confirmed_low_elbow = max(elbow, self.prev_elbow) if (self.rep_started and self.prev_elbow is not None) else elbow
        confirmed_high_body = min(body_ang, self.prev_body) if (self.rep_started and self.prev_body is not None) else body_ang

        torso_len = max(math.hypot(sh.x - hip.x, sh.y - hip.y), 0.15)
        span_ratio = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = span_ratio <= SETUP_MAX_SIDE_SPAN_RATIO
        is_side_active = span_ratio <= ACTIVE_MAX_SIDE_SPAN_RATIO

        # Scale-invariant standing height & plank geometry
        vertical_drop = abs(an.y - sh.y)
        horizontal_span = abs(an.x - sh.x)
        stand_h = max(self.base_standing_height if self.base_standing_height is not None else vertical_drop, 0.30)
        is_horizontal = (
            horizontal_span > (vertical_drop * PLANK_HORIZONTAL_RATIO)
            and horizontal_span >= (stand_h * PLANK_MIN_SPAN_TO_HEIGHT)
            and wr.y > sh.y
        )
        hands_reaching_down = wr.y > (hip.y - 0.10 * stand_h)
        hands_at_floor_zone = wr.y >= (an.y - 0.32 * stand_h)

        # Signed sag direction in plank (hips dropping below shoulder-ankle line; never flags pike on kick-in/out)
        is_sagging_dir = False
        if is_horizontal and abs(an.x - sh.x) > 0.05:
            t = (hip.x - sh.x) / (an.x - sh.x)
            is_sagging_dir = hip.y > (sh.y + t * (an.y - sh.y) + 0.025 * torso_len)

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Standing Tall Sideways + 2D Settled)
        # ---------------------------------------------------------
        if self.prev_setup_side != self.active_side:
            self.prev_setup_sh = self.prev_setup_hip = None
            self.prev_setup_side = self.active_side

        if self.prev_setup_sh is not None and self.prev_setup_hip is not None:
            sh_vel = math.hypot(sh.x - self.prev_setup_sh[0], sh.y - self.prev_setup_sh[1]) / stand_h
            hip_vel = math.hypot(hip.x - self.prev_setup_hip[0], hip.y - self.prev_setup_hip[1]) / stand_h
            settled = sh_vel <= SETUP_MAX_SETTLE_VELOCITY and hip_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_sh, self.prev_setup_hip = (sh.x, sh.y), (hip.x, hip.y)

        is_standing_upright = knee >= SETUP_KNEE_MIN_ANGLE and hip_ang >= SETUP_HIP_MIN_ANGLE and vertical_drop > horizontal_span and is_side_setup

        if is_standing_upright:
            self.standing_frames = (self.standing_frames + 1) if (self.is_ready or settled) else max(0, self.standing_frames - 1)
            # Update ground ankle baseline ONLY when settled on the floor (never overwrite with mid-air jump height!)
            if not self.rep_started and self.cooldown_timer == 0 and settled:
                self.base_ankle_y = _ema(self.base_ankle_y, an.y, 0.12)
                self.base_standing_height = _ema(self.base_standing_height, vertical_drop, 0.12)
            elif not self.rep_started and self.base_ankle_y is None:
                self.base_ankle_y = an.y
                self.base_standing_height = vertical_drop
            if self.standing_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.standing_frames = max(0, self.standing_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            fb = "Turn sideways to camera (side profile)" if not is_side_setup else "Stand tall sideways to start"
            return self._result("WAITING", 0, fb, elbow, knee, hip_ang)

        # ---------------------------------------------------------
        # 2. STATE MACHINE (STANDING -> DROPPING -> PLANK -> ASCENDING -> FINISHING)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_standing_upright:
                self.unlock_frames += 1
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames = "STANDING", 0
                    self.cooldown_timer = LANDING_COOLDOWN_FRAMES
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Drop down into a burpee."
            else:
                self.unlock_frames = 0
            return self._result(self.state, 0, self.current_feedback, elbow, knee, hip_ang)

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "STANDING", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Drop down into a plank, push-up, and jump!"

        elif self.state == "STANDING":
            if not is_side_active:
                self.cnt["drop_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.standing_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Turn sideways to camera to resume burpees."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                # Deep crouch/floor reach overrides landing cooldown so rapid continuous burpees are never missed
                deep_drop_override = hands_at_floor_zone and (knee < 105.0 or hip_ang < 95.0)
                drop_cond = (self.cooldown_timer == 0 or deep_drop_override) and hands_reaching_down and (knee < DROP_KNEE_MAX_ANGLE or hip_ang < DROP_HIP_MAX_ANGLE)
                if self._step_debounce("drop_start", drop_cond, DEBOUNCE_DROP_START):
                    self._start_new_rep(landmarks)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Kick legs back into a full plank and push-up!"

        elif self.state == "DROPPING":
            # Track lowest (floor-contact) ankle_y during crouch before kickback for reliable jump detection
            if not is_horizontal:
                self.rep_floor_ankle_y = an.y if self.rep_floor_ankle_y is None else max(self.rep_floor_ankle_y, an.y)
            if hands_at_floor_zone:
                self.floor_reached = True
            if is_horizontal:
                self.state = "PLANK"
                if self.post_rep_timer == 0:
                    self.current_feedback = "Lower chest to 90°, then jump feet in!"
            elif knee >= REP_COMPLETE_KNEE_ANGLE and hip_ang >= REP_COMPLETE_HIP_ANGLE and vertical_drop > horizontal_span:
                if self.floor_reached:
                    self.state, self.finish_wait_frames = "FINISHING", JUMP_GRACE_FRAMES
                else:
                    self.state = "STANDING"
                    self._reset_rep_tracking()

        if self.rep_started and self.state in ("DROPPING", "PLANK", "ASCENDING", "FINISHING"):
            if self._step_debounce("side", not is_side_active, DEBOUNCE_PROFILE):
                if self.is_side_view:
                    print(f"[BURPEES FAULT] Lost side view: ratio={span_ratio:.2f}", flush=True)
                self.is_side_view = False

        if self.state == "PLANK":
            if is_horizontal:
                self.max_plank_body = max(self.max_plank_body, confirmed_high_body)
                if is_sagging_dir:
                    self.min_plank_body = min(self.min_plank_body, body_ang)
                self.min_elbow = min(self.min_elbow, confirmed_low_elbow)

                if self.max_plank_body >= PLANK_BODY_MIN_ANGLE:
                    self.plank_reached = True
                elif self.max_plank_body >= HALF_PLANK_BODY_MIN_ANGLE:
                    self.half_plank_reached = True

                if self.min_elbow <= PUSHUP_FULL_DEPTH_ELBOW:
                    self.pushup_depth_reached = True
                elif self.min_elbow <= PUSHUP_HALF_DEPTH_ELBOW:
                    self.half_pushup_reached = True

                if self._step_debounce("m_sag", is_sagging_dir and body_ang < ADVISORY_HIP_SAG_ANGLE, DEBOUNCE_DIAG):
                    self.mild_flags.add("sag")
                if self._step_debounce("x_sag", is_sagging_dir and body_ang < EXTREME_HIP_SAG_ANGLE, DEBOUNCE_EXTREME):
                    self.extreme_flags.add("sag")

                if confirmed_low_elbow <= VERTICAL_CHECK_ELBOW_ANGLE:
                    el_tilt = math.degrees(math.atan2(abs(sh.x - el.x), max(abs(el.y - sh.y), 0.02)))
                    if self._step_debounce("m_flare", el_tilt <= ADVISORY_ELBOW_FLARE_TILT, DEBOUNCE_DIAG):
                        self.mild_flags.add("flare")
                else:
                    self._step_debounce("m_flare", False, DEBOUNCE_DIAG)

            if vertical_drop >= (stand_h * ASCENT_VERTICAL_RATIO) and not is_horizontal:
                self.state = "ASCENDING"
                if self.post_rep_timer == 0:
                    self.current_feedback = "Jump up and reach overhead!"

        if self.state in ("ASCENDING", "FINISHING") and self.rep_started:
            # Ground floor reference = max(settled standing floor, crouch floor before kickback) -> immune to mid-air jumps!
            floor_y = self.base_ankle_y
            if self.rep_floor_ankle_y is not None:
                floor_y = self.rep_floor_ankle_y if floor_y is None else max(floor_y, self.rep_floor_ankle_y)
            lift = (floor_y - an.y) / stand_h if floor_y is not None else 0.0
            self.peak_jump_lift = max(self.peak_jump_lift, lift)
            jumped = lift >= MIN_JUMP_HEIGHT_RATIO
            arms_up = wr.y < (sh.y + 0.06 * stand_h)
            if self._step_debounce("jump", jumped or arms_up, DEBOUNCE_JUMP):
                self.jump_finished = True

        upright_finish = vertical_drop > horizontal_span and (
            (knee >= REP_COMPLETE_KNEE_ANGLE and hip_ang >= REP_COMPLETE_HIP_ANGLE)
            or (self.jump_finished and knee >= 132.0 and hip_ang >= 130.0)
        )
        if self.state == "ASCENDING" and upright_finish:
            self.state, self.finish_wait_frames = "FINISHING", 0

        if self.rep_started and not started_this_frame and self.state in ("DROPPING", "PLANK", "ASCENDING", "FINISHING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        self.prev_elbow = elbow if self.rep_started else None
        self.prev_body = body_ang if self.rep_started else None

        # ---------------------------------------------------------
        # 3. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        ready_to_evaluate = re_dropping_early = False
        if self.state == "FINISHING" and self.rep_started:
            self.finish_wait_frames += 1
            re_dropping_early = hands_reaching_down and (knee < DROP_KNEE_MAX_ANGLE or hip_ang < DROP_HIP_MAX_ANGLE)
            if self.jump_finished or self.finish_wait_frames >= JUMP_GRACE_FRAMES or re_dropping_early:
                ready_to_evaluate = True

        if ready_to_evaluate:
            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Stay sideways to the camera! Stand tall to reset."
            elif not self.plank_reached:
                reason = (
                    "Bad rep: Half rep! Incomplete kickback—kick legs all the way into a plank."
                    if self.half_plank_reached
                    else "Bad rep: Plank skipped! Kick your legs back into a full plank."
                )
            elif not self.pushup_depth_reached:
                reason = (
                    "Bad rep: Half rep! Shallow push-up—lower chest to ~90° at the bottom."
                    if self.half_pushup_reached
                    else "Bad rep: Push-up skipped! Lower chest at the bottom of the plank."
                )
            elif not self.jump_finished:
                reason = "Bad rep: Finish with an explosive jump or overhead reach!"
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI detected burpee posture or plank breakdown.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + 1
            lost_profile = not self.is_side_view
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[BURPEES REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_elbow={self.min_elbow:.1f}°, max_plank={self.max_plank_body:.1f}°, "
                    f"min_sag={self.min_plank_body:.1f}°, jump={self.jump_finished} (lift={self.peak_jump_lift:.3f})",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great explosive burpee! Clean plank, push-up, and jump.")
                print(
                    f"[BURPEES REP #{rep_num} -> GOOD REP] {ml_str} | "
                    f"min_elbow={self.min_elbow:.1f}°, max_plank={self.max_plank_body:.1f}°, "
                    f"min_sag={self.min_plank_body:.1f}°, jump={self.jump_finished} (lift={self.peak_jump_lift:.3f})",
                    flush=True,
                )

            # Only lock on lost side-view; never drop continuous cardio reps into LOCKED_FAULT!
            self.pre_rep_buffer.clear()
            if lost_profile:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self._reset_rep_tracking()
            elif re_dropping_early and is_side_active:
                self._start_new_rep(landmarks)
            else:
                self.state = "STANDING"
                self.cooldown_timer = LANDING_COOLDOWN_FRAMES
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100
        if not self.is_side_view: score -= 35
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.plank_reached and self.state in ("ASCENDING", "FINISHING"): score -= 25
        if not self.pushup_depth_reached and self.state in ("ASCENDING", "FINISHING"): score -= 25
        if not self.jump_finished and self.state == "FINISHING": score -= 20

        return self._result(self.state, max(0, score), self.current_feedback, elbow, knee, hip_ang, self.pushup_depth_reached)
