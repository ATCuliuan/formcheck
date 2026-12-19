import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Side View, Standing Tall, Feet Together, Dumbbells at Sides + Settled)
SETUP_KNEE_MIN_ANGLE = 160.0
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.45
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.56
SETUP_MAX_ANKLE_SPREAD_RATIO = 0.35
MIN_LUNGE_STRIDE_RATIO = 0.45
MIN_ARM_HANG_ELBOW_ANGLE = 125.0
SETUP_MAX_SETTLE_VELOCITY = 0.045
SETUP_MIN_READY_FRAMES = 8
UNLOCK_RESET_FRAMES = 6
MIN_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 14
PRE_REP_FRAMES = 5

# 2. Form Diagnostics & Extreme Safety Nets
ADVISORY_TORSO_FORWARD_LEAN_DEG = 24.0
EXTREME_TORSO_FORWARD_LEAN_DEG = 36.0
ADVISORY_FRONT_SHIN_DRIFT = 0.30
EXTREME_FRONT_SHIN_DRIFT = 0.48
EXTREME_ARM_CURL_ELBOW_ANGLE = 95.0
ADVISORY_DROP_SPEED_MAX = 25.0

# 3. Lunge Depth, Attempt Gate, Half-Rep & Turnaround Thresholds
FULL_LUNGE_BACK_KNEE_ANGLE = 105.0
FULL_LUNGE_FRONT_KNEE_ANGLE = 110.0
HALF_LUNGE_BACK_KNEE_ANGLE = 130.0
DESCENT_START_KNEE_ANGLE = 145.0
DEBOUNCE_DESCENT_START = 3
MIN_VALID_REP_KNEE_ANGLE = 136.0
MIN_ATTEMPT_FRAMES = 6
ASCENT_START_KNEE_ANGLE = 112.0
ASCENT_MIN_RISE_DELTA = 8.0
EARLY_REVERSAL_DELTA = 14.0
REP_COMPLETE_KNEE_ANGLE = 156.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_DROP_DELTA = 10.0
DEBOUNCE_TURNAROUND = 2

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 4
DEBOUNCE_DIAG = 4
DEBOUNCE_EXTREME = 3
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 4

ML_FAULT_CONFIDENCE_THRESHOLD = 0.65
MIN_STGCN_REP_FRAMES = 4
SEQUENCE_LENGTH = 30
LUNGE_MASKED_JOINTS = (15, 19)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("torso_lean", "Bad rep: AI flagged torso leaning forward! Keep your chest upright."),
    ("shin_drift", "Bad rep: AI flagged front knee drifting past ankle! Keep front shin vertical."),
    ("arms", "Bad rep: AI flagged dumbbells swinging/curling! Keep arms hanging at your sides."),
)
EXTREME_SAFETY = (
    ("torso_lean", "Bad rep: Severe torso lean forward! Keep chest proud and upright."),
    ("shin_drift", "Bad rep: Front knee shot way past toes! Keep front shin vertical."),
    ("arms", "Bad rep: Dumbbells curled up! Let arms hang straight down at your sides."),
)
GOOD_REMINDERS = (
    ("torso_lean", "Good rep! Reminder: Keep your chest proud and torso upright."),
    ("shin_drift", "Good rep! Reminder: Keep your front shin vertical over your ankle."),
    ("arms", "Good rep! Reminder: Keep dumbbells hanging straight at your sides."),
    ("fast_drop", "Good rep! Reminder: Lower your back knee slower with control."),
)


class DumbbellReverseLungeTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = None
        self.post_rep_timer = self.standing_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Stand sideways to camera with feet together and dumbbells at sides"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_setup_history()
        self._reset_rep_tracking()

        self.interpreter = None
        resolved = os.path.join("models", "tflite", "st_gcn_dumbbell_reverse_lunge.tflite")
        if os.path.exists(resolved):
            try:
                self.interpreter = Interpreter(model_path=resolved)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[REVERSE LUNGE ST-GCN] Loaded {resolved} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[REVERSE LUNGE ERROR] Failed to load {resolved}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[REVERSE LUNGE ST-GCN] Model not found at {resolved}; running kinematics only.", flush=True)

    def _clear_setup_history(self):
        self.prev_setup_hip = self.prev_setup_sh = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.depth_reached = self.half_depth_reached = self.stride_achieved = False
        self.is_side_view = self.ml_ok = True
        self.min_back_knee = self.min_front_knee = 180.0
        self.max_return_knee = self.max_torso_lean = self.max_shin_drift = self.max_stride = 0.0
        self.prev_back_knee = self.prev_front_knee = self.prev_torso_lean = self.prev_shin_drift = None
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
            (self.stride_achieved or self.min_back_knee <= MIN_VALID_REP_KNEE_ANGLE)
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
        """Canonical 2D sagittal torso normalization (90th-pct upright torso scale, Z=0, clipped ±5.0) matching prepare_fit3d_data.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)
        seq[:, LUNGE_MASKED_JOINTS, :] = 0.0

        kn_an_dx = float(np.mean(0.5 * (seq[:, 13, 0] + seq[:, 17, 0]) - 0.5 * (seq[:, 14, 0] + seq[:, 18, 0])))
        head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
        cue = kn_an_dx + head_dx
        facing_sign = (1.0 if cue >= 0.0 else -1.0) if abs(cue) >= 0.01 else (1.0 if head_dx >= 0.0 else -1.0)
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
            print(f"[REVERSE LUNGE ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[REVERSE LUNGE ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_lunge(self, back_knee, front_knee, has_stride, stride_ratio, landmarks, seed_pre_rep=True):
        p_b, p_f, p_l, p_s = self.prev_back_knee, self.prev_front_knee, self.prev_torso_lean, self.prev_shin_drift
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_back_knee, self.prev_front_knee, self.prev_torso_lean, self.prev_shin_drift = p_b, p_f, p_l, p_s
        self.state, self.rep_started = "DESCENDING", True
        self.stride_achieved = has_stride
        self.max_stride = stride_ratio
        self.min_back_knee = back_knee
        self.min_front_knee = front_knee
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, front_knee=0.0, back_knee=0.0, depth=False):
        return {
            "exercise": "Dumbbell Reverse Lunge",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "front_knee": round(front_knee, 1),
            "back_knee": round(back_knee, 1),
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

        l_core, r_core = (l_sh, l_hip, l_kn, l_an), (r_sh, r_hip, r_kn, r_an)
        l_vis_min, r_vis_min = min(p.visibility for p in l_core), min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping frame_buffer or pre_rep_buffer
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_back_knee = self.prev_front_knee = self.prev_torso_lean = self.prev_shin_drift = None
            self.prev_setup_sh = self.prev_setup_hip = None
            self.cnt["desc_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.depth_reached or self.state == "ASCENDING"):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    self.current_feedback = "Bad rep: Finish stepping back to standing inside the frame!"
                    print(f"[REVERSE LUNGE REP #{self.good_reps + self.bad_reps} -> BAD REP] Reason: {self.current_feedback} | {ml_str}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.standing_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.active_side = None
                self._clear_setup_history()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Step back: Full lower body not visible")

        self.out_of_view_frames = 0

        # Active upper-body side lock
        if not self.rep_started or self.active_side is None:
            self.active_side = "RIGHT" if sum(p.visibility for p in r_core) > sum(p.visibility for p in l_core) else "LEFT"
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side = "LEFT"
            self.prev_setup_sh = self.prev_setup_hip = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side = "RIGHT"
            self.prev_setup_sh = self.prev_setup_hip = None

        sh, el, wr, hip = (r_sh, r_el, r_wr, r_hip) if self.active_side == "RIGHT" else (l_sh, l_el, l_wr, l_hip)

        # Side profile, stride & arm-hang geometry
        torso_len = max(math.hypot(sh.x - hip.x, sh.y - hip.y), 0.20)
        span_ratio = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = span_ratio < SETUP_MAX_SHOULDER_SPAN_RATIO
        is_side_active = span_ratio < ACTIVE_MAX_SHOULDER_SPAN_RATIO

        ankle_spread_ratio = abs(l_an.x - r_an.x) / torso_len
        feet_together = ankle_spread_ratio <= SETUP_MAX_ANKLE_SPREAD_RATIO
        has_lunge_stride = ankle_spread_ratio >= MIN_LUNGE_STRIDE_RATIO

        active_elbow = calculate_angle(sh, el, wr)
        is_arm_hanging = active_elbow >= MIN_ARM_HANG_ELBOW_ANGLE or wr.y >= hip.y - 0.12 * torso_len

        torso_lean_deg = math.degrees(math.atan2(abs(sh.x - hip.x), max(abs(hip.y - sh.y), 1e-6)))
        is_torso_tall = torso_lean_deg <= ADVISORY_TORSO_FORWARD_LEAN_DEG

        # Bilateral knee angles (dynamic lower-knee = back leg -> immune to side-view MediaPipe L/R leg swaps)
        l_knee_ang = calculate_angle(l_hip, l_kn, l_an)
        r_knee_ang = calculate_angle(r_hip, r_kn, r_an)
        use_left_as_back = (l_kn.y > r_kn.y) if abs(l_kn.y - r_kn.y) >= 0.02 * torso_len else (l_knee_ang <= r_knee_ang)
        back_knee, front_knee = (l_knee_ang, r_knee_ang) if use_left_as_back else (r_knee_ang, l_knee_ang)

        confirmed_back_knee = max(back_knee, self.prev_back_knee) if (self.rep_started and self.prev_back_knee is not None) else back_knee
        confirmed_front_knee = max(front_knee, self.prev_front_knee) if (self.rep_started and self.prev_front_knee is not None) else front_knee

        # Front shin is always the more vertical shin once in stride (immune to L/R swaps & step-back glitches)
        l_shin_len = max(math.hypot(l_kn.x - l_an.x, l_kn.y - l_an.y), 0.15)
        r_shin_len = max(math.hypot(r_kn.x - r_an.x, r_kn.y - r_an.y), 0.15)
        in_lunge_shin_zone = has_lunge_stride and min(l_knee_ang, r_knee_ang) <= 130.0
        front_shin_drift = min(abs(l_kn.x - l_an.x) / l_shin_len, abs(r_kn.x - r_an.x) / r_shin_len) if in_lunge_shin_zone else 0.0

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Side View + Standing Tall + Feet Together + Settled)
        # ---------------------------------------------------------
        is_standing = front_knee > SETUP_KNEE_MIN_ANGLE and back_knee > SETUP_KNEE_MIN_ANGLE and feet_together and is_torso_tall and is_arm_hanging and is_side_setup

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
            if self.standing_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.standing_frames = max(0, self.standing_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Turn sideways to camera"
            elif not feet_together:
                fb = "Stand tall with feet hip-width apart (aligned side-by-side)"
            elif not is_arm_hanging:
                fb = "Hold dumbbells down at your sides"
            else:
                fb = "Stand tall with chest up to begin reverse lunge"
            return self._result("WAITING", 0, fb, front_knee, back_knee)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("DESCENDING", "BOTTOM", "ASCENDING"):
            if has_lunge_stride:
                self.stride_achieved = True
            self.max_stride = max(self.max_stride, ankle_spread_ratio)
            self.min_back_knee = min(self.min_back_knee, confirmed_back_knee)
            self.min_front_knee = min(self.min_front_knee, confirmed_front_knee)
            confirmed_lean = min(torso_lean_deg, self.prev_torso_lean) if self.prev_torso_lean is not None else torso_lean_deg
            confirmed_shin = min(front_shin_drift, self.prev_shin_drift) if self.prev_shin_drift is not None else front_shin_drift
            self.max_torso_lean = max(self.max_torso_lean, confirmed_lean)
            self.max_shin_drift = max(self.max_shin_drift, confirmed_shin)

            if self._step_debounce("side", not is_side_active, DEBOUNCE_PROFILE):
                if self.is_side_view:
                    print(f"[REVERSE LUNGE FAULT] Lost side view: ratio={span_ratio:.2f}", flush=True)
                self.is_side_view = False

            if self._step_debounce("m_torso", torso_lean_deg > ADVISORY_TORSO_FORWARD_LEAN_DEG, DEBOUNCE_DIAG): self.mild_flags.add("torso_lean")
            if self._step_debounce("x_torso", torso_lean_deg > EXTREME_TORSO_FORWARD_LEAN_DEG, DEBOUNCE_EXTREME): self.extreme_flags.add("torso_lean")

            if self._step_debounce("m_shin", front_shin_drift > ADVISORY_FRONT_SHIN_DRIFT, DEBOUNCE_DIAG): self.mild_flags.add("shin_drift")
            if self._step_debounce("x_shin", front_shin_drift > EXTREME_FRONT_SHIN_DRIFT, DEBOUNCE_EXTREME): self.extreme_flags.add("shin_drift")

            if self._step_debounce("m_arm", not is_arm_hanging, DEBOUNCE_DIAG): self.mild_flags.add("arms")
            if self._step_debounce("x_arm", active_elbow < EXTREME_ARM_CURL_ELBOW_ANGLE and wr.y < hip.y - 0.16 * torso_len, DEBOUNCE_EXTREME): self.extreme_flags.add("arms")

            if self.state == "DESCENDING" and self.prev_back_knee is not None:
                if self._step_debounce("m_drop", (self.prev_back_knee - back_knee) > ADVISORY_DROP_SPEED_MAX, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (STANDING -> DESCENDING -> BOTTOM -> ASCENDING)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_standing:
                self.unlock_frames += 1
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames = "STANDING", 0
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Step backward into a lunge."
            else:
                self.unlock_frames = 0
            return self._result(self.state, 0, self.current_feedback, front_knee, back_knee)

        is_full_depth = confirmed_back_knee <= FULL_LUNGE_BACK_KNEE_ANGLE and confirmed_front_knee <= FULL_LUNGE_FRONT_KNEE_ANGLE

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "STANDING", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Step backward and lower both knees to ~90°"

        elif self.state == "STANDING":
            if not is_side_active:
                self.cnt["desc_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.standing_frames = self.rest_exit_frames = 0
                    self._clear_setup_history()
                    self._reset_rep_tracking()
                    self.current_feedback = "Turn sideways to camera with feet together to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                if self._step_debounce("desc_start", min(l_knee_ang, r_knee_ang) < DESCENT_START_KNEE_ANGLE, DEBOUNCE_DESCENT_START):
                    self._start_new_lunge(back_knee, front_knee, has_lunge_stride, ankle_spread_ratio, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Lower straight down, keep torso upright..."

        elif self.state == "DESCENDING" and not started_this_frame:
            if is_full_depth:
                self.depth_reached, self.state, self.cnt["rev"] = True, "BOTTOM", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Good 90° depth! Drive through front heel and step forward."
            elif self._step_debounce("rev", (back_knee - self.min_back_knee) > EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP):
                if self.min_back_knee <= HALF_LUNGE_BACK_KNEE_ANGLE:
                    self.half_depth_reached = True
                self.state, self.max_return_knee, self.cnt["turn"] = "ASCENDING", min(front_knee, back_knee), 0
                self.current_feedback = "Incomplete depth! Rising early..."
                print(f"[REVERSE LUNGE FAULT] Early reversal before 90° depth: min_back={self.min_back_knee:.1f}°, min_front={self.min_front_knee:.1f}°", flush=True)

        elif self.state == "BOTTOM" and back_knee > ASCENT_START_KNEE_ANGLE and (back_knee - self.min_back_knee) >= ASCENT_MIN_RISE_DELTA:
            self.state, self.max_return_knee, self.cnt["turn"] = "ASCENDING", min(front_knee, back_knee), 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Push through front heel, step back foot forward to start"

        elif self.state == "ASCENDING":
            cur_min_kn = min(front_knee, back_knee)
            self.max_return_knee = max(self.max_return_knee, cur_min_kn)
            if not self.depth_reached and is_full_depth:
                self.depth_reached, self.half_depth_reached, self.state = True, False, "BOTTOM"
                self.cnt["rev"] = self.cnt["turn"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Good 90° depth! Drive through front heel and step forward."
            else:
                clean_turn = self.max_return_knee >= REP_COMPLETE_KNEE_ANGLE and (self.max_return_knee - cur_min_kn) >= TURNAROUND_DROP_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

        if self.rep_started and not started_this_frame and self.state in ("DESCENDING", "BOTTOM", "ASCENDING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("STANDING", "DESCENDING", "BOTTOM", "ASCENDING"):
            self.prev_back_knee, self.prev_front_knee, self.prev_torso_lean, self.prev_shin_drift = back_knee, front_knee, torso_lean_deg, front_shin_drift
        else:
            self.prev_back_knee = self.prev_front_knee = self.prev_torso_lean = self.prev_shin_drift = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_standing = self._step_debounce(
            "complete",
            self.rep_started and not started_this_frame and front_knee >= REP_COMPLETE_KNEE_ANGLE and back_knee >= REP_COMPLETE_KNEE_ANGLE and (feet_together or not self.is_side_view),
            DEBOUNCE_COMPLETE,
        )
        turned_standing = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND

        if self.rep_started and not started_this_frame and self.state in ("ASCENDING", "BOTTOM", "DESCENDING") and (returned_standing or turned_standing):
            if not self._is_real_attempt():
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                if is_side_active:
                    self.state = "STANDING"
                    return self._result("STANDING", 100, self.current_feedback, front_knee, back_knee)
                self.state, self.is_ready, self.standing_frames = "WAITING", False, 0
                self._clear_setup_history()
                return self._result("WAITING", 0, "Turn sideways to camera with feet together to resume.", front_knee, back_knee)

            if self.max_torso_lean > EXTREME_TORSO_FORWARD_LEAN_DEG:
                self.extreme_flags.add("torso_lean")

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Stand sideways to camera! Stand tall to reset."
            elif not self.stride_achieved:
                reason = "Bad rep: Take a full step backward into a lunge!"
            elif not self.depth_reached:
                reason = (
                    "Bad rep: Half rep! Bend both knees to ~90°."
                    if (self.min_back_knee <= HALF_LUNGE_BACK_KNEE_ANGLE or self.half_depth_reached)
                    else "Bad rep: Lunge was too shallow! Lower both knees to ~90°."
                )
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged poor reverse lunge posture.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + 1
            lost_profile = not self.is_side_view
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[REVERSE LUNGE REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_back={self.min_back_knee:.1f}°, min_front={self.min_front_knee:.1f}°, "
                    f"lean={self.max_torso_lean:.1f}°, shin={self.max_shin_drift:.2f}, stride={self.max_stride:.2f}",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Clean reverse lunge! Great 90° depth and drive.")
                print(
                    f"[REVERSE LUNGE REP #{rep_num} -> GOOD REP] {ml_str} | "
                    f"min_back={self.min_back_knee:.1f}°, min_front={self.min_front_knee:.1f}°, "
                    f"lean={self.max_torso_lean:.1f}°, shin={self.max_shin_drift:.2f}, stride={self.max_stride:.2f}",
                    flush=True,
                )

            # Never lock out continuous sets on form/ROM faults (fixes 156° vs 160° gap bug); only lock if side view was lost
            if lost_profile:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
            elif turned_standing and is_side_active:
                self._start_new_lunge(back_knee, front_knee, has_lunge_stride, ankle_spread_ratio, landmarks, seed_pre_rep=False)
                self.prev_back_knee, self.prev_front_knee, self.prev_torso_lean, self.prev_shin_drift = back_knee, front_knee, torso_lean_deg, front_shin_drift
            else:
                self.state = "STANDING"
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "STANDING" else int(max(0.0, min(1.0, (160.0 - back_knee) / 60.0)) * 100)
        if not self.is_side_view: score -= 35
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.depth_reached and self.state == "ASCENDING": score -= 25

        return self._result(self.state, max(0, score), self.current_feedback, front_knee, back_knee, self.depth_reached)
