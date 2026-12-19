import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Side View, Decline Plank with Feet Elevated Above Shoulders + Settled)
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.45
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.56
SETUP_ELBOW_MIN_ANGLE = 148.0
SETUP_BODY_MIN_ANGLE = 148.0
SETUP_MIN_FEET_ELEV_RATIO = 0.28
ACTIVE_MIN_FEET_ELEV_RATIO = 0.14
SETUP_MAX_SETTLE_VELOCITY = 0.055
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 4
MIN_VISIBILITY = 0.35
EAR_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 16
PRE_REP_FRAMES = 5

# 2. Scale-Invariant Form Diagnostics & Extreme Safety Nets (True Shoulder-to-Ankle Line Sag vs. Pike!)
ADVISORY_SAG_BODY_ANGLE = 154.0
EXTREME_SAG_BODY_ANGLE = 144.0
ADVISORY_PIKE_BODY_ANGLE = 148.0
EXTREME_PIKE_BODY_ANGLE = 136.0
HIP_LINE_DEV_MARGIN = 0.04
ADVISORY_NECK_MIN_ANGLE = 132.0
EXTREME_NECK_MIN_ANGLE = 112.0
ADVISORY_WRIST_Y_DIFF_RATIO = 0.25
ADVISORY_WRIST_X_STAGGER_RATIO = 0.40
VERTICAL_CHECK_ELBOW_ANGLE = 118.0
ADVISORY_ELBOW_FLARE_DEG = 32.0
EXTREME_ELBOW_FLARE_DEG = 20.0
ADVISORY_DROP_SPEED_MAX = 24.0
EXTREME_DROP_SPEED_MAX = 36.0
ADVISORY_SH_DROP_MIN = 0.05

# 3. Depth, Descent, Continuous Turnaround & Lockout Thresholds
DESCENT_START_ELBOW_ANGLE = 138.0
DEBOUNCE_DESCENT_START = 2
MIN_VALID_REP_ELBOW_ANGLE = 128.0
MIN_ATTEMPT_FRAMES = 6
FULL_DEPTH_ELBOW_ANGLE = 90.0
ASCENT_START_ELBOW_ANGLE = 102.0
ASCENT_MIN_RISE_DELTA = 8.0
EARLY_ASCENT_DELTA = 10.0
REP_COMPLETE_ELBOW_ANGLE = 148.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_DROP_DELTA = 10.0
DEBOUNCE_TURNAROUND = 2
MIN_ASCENT_FOR_PARTIAL_REP = 20.0
PARTIAL_TOP_REBOUND_MIN_ANGLE = 112.0
PARTIAL_TOP_REBOUND_DELTA = 12.0
PARTIAL_TOP_REBOUND_DROP_MIN = 0.05
DEBOUNCE_TOP_REBOUND = 3
ASCENDING_STALL_FRAMES = 26
ASCENDING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_REPUSH_DELTA = 14.0
DEBOUNCE_LOCKED_REPUSH = 3

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 4
DEBOUNCE_FLAT = 4
DEBOUNCE_DIAG = 4
DEBOUNCE_EXTREME = 4
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 5

ML_FAULT_CONFIDENCE_THRESHOLD = 0.70
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
DECLINE_PUSHUP_MASKED_JOINTS = (3, 7, 11, 15, 19, 21, 22, 23, 24)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("sag", "Bad rep: AI flagged core sagging! Brace your abs and keep hips in line."),
    ("pike", "Bad rep: AI flagged hips piking too high! Maintain a straight plank line."),
    ("flare", "Bad rep: AI flagged elbows flaring out! Tuck elbows ~45° back toward ribs."),
    ("neck", "Bad rep: AI flagged head dropping! Keep your neck neutral in line with spine."),
)
EXTREME_SAFETY = (
    ("sag", "Bad rep: Core collapsed (banana back)! Brace your abs and lift hips in line."),
    ("pike", "Bad rep: Butt piked way too high! Keep a straight decline plank line."),
    ("flare", "Bad rep: Elbows flared straight out! Tuck elbows back toward your ribs."),
    ("neck", "Bad rep: Head dropped toward the floor! Keep your neck neutral."),
    ("fast_drop", "Bad rep: Dropped too fast toward the floor! Control the lowering phase."),
)
GOOD_REMINDERS = (
    ("sag", "Good rep! Reminder: Squeeze your glutes and core to prevent slight hip sag."),
    ("pike", "Good rep! Reminder: Keep your hips slightly lower in line with your shoulders."),
    ("flare", "Good rep! Reminder: Tuck your elbows slightly closer to your torso."),
    ("neck", "Good rep! Reminder: Keep your neck neutral without dropping your head."),
    ("hands", "Good rep! Reminder: Keep both hands aligned evenly on the floor."),
    ("fast_drop", "Good rep! Reminder: Lower your chest slightly slower with control."),
)


class DeclinePushupTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = self.locked_bent_anchor = None
        self.plank_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Elevate feet on bench/box sideways to camera and hold decline plank"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_decline_pushup.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[DECLINE PUSHUP ST-GCN] Loaded {model_path} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[DECLINE PUSHUP ERROR] Failed to load {model_path}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[DECLINE PUSHUP ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.prev_setup_sh = self.prev_setup_hip = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.depth_reached = False
        self.full_lockout_top = self.is_side_view = self.is_decline_elevation = self.ml_ok = True
        self.min_elbow = self.min_body = self.min_neck = 180.0
        self.max_asc_elbow = self.stall_peak_elbow = 0.0
        self.min_asc_sh_y = 1.0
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
        return self.min_elbow <= MIN_VALID_REP_ELBOW_ANGLE and len(self.frame_buffer) >= MIN_ATTEMPT_FRAMES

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

        # Strict side-view occlusion lock: mirror camera-facing near arm & leg (el, wr, hip, kn, an) onto the
        # occluded far side so MediaPipe's overlapping far-leg/far-arm waggling NEVER poisons ST-GCN!
        # (Matches the collapsed side-view span=0.03 training distribution 1:1 while keeping raw landmarks untouched for kinematics.)
        near_is_right = (self.active_side == "RIGHT") if self.active_side is not None else (
            (landmarks[12].visibility + landmarks[14].visibility + landmarks[24].visibility)
            >= (landmarks[11].visibility + landmarks[13].visibility + landmarks[23].visibility)
        )
        for l_ntu, r_ntu, l_mp, r_mp in ((5, 9, 13, 14), (6, 10, 15, 16), (12, 16, 23, 24), (13, 17, 25, 26), (14, 18, 27, 28)):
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
        """Canonical 2D sagittal torso normalization (90th-pct torso scale, Z=0, mirror-invariant, clipped ±5.0) matching prepare_raw_video.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)

        sh_dx = float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
        head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
        facing_sign = (1.0 if sh_dx >= 0.0 else -1.0) if abs(sh_dx) >= 0.015 else (1.0 if head_dx >= 0.0 else -1.0)

        if facing_sign < 0.0:
            for l_i, r_i in LR_SWAP_PAIRS:
                tmp = seq[:, l_i, :].copy()
                seq[:, l_i, :] = seq[:, r_i, :]
                seq[:, r_i, :] = tmp

        torso_lens = np.linalg.norm(seq[:, 0, :2] - seq[:, 2, :2], axis=1)
        scale = max(float(np.percentile(torso_lens, 90)), 0.05)

        seq[:, DECLINE_PUSHUP_MASKED_JOINTS, :] = 0.0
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
            print(f"[DECLINE PUSHUP ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[DECLINE PUSHUP ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_pushup(self, elbow_angle, body_angle, landmarks, seed_pre_rep=True):
        p_el, p_sy = self.prev_elbow, self.prev_sh_y
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_elbow, self.prev_sh_y = p_el, p_sy
        self.state, self.rep_started = "DESCENDING", True
        self.min_elbow = max(elbow_angle, p_el) if p_el is not None else elbow_angle
        self.min_body = body_angle
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, elbow=0.0, body=0.0, depth=False):
        return {
            "exercise": "Decline Pushup",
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
        l_core = (
            landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.LEFT_ELBOW.value],
            landmarks[PL.LEFT_WRIST.value], landmarks[PL.LEFT_HIP.value], landmarks[PL.LEFT_ANKLE.value],
        )
        r_core = (
            landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_ELBOW.value],
            landmarks[PL.RIGHT_WRIST.value], landmarks[PL.RIGHT_HIP.value], landmarks[PL.RIGHT_ANKLE.value],
        )
        l_sh, r_sh, l_wr, r_wr = l_core[0], r_core[0], l_core[2], r_core[2]
        l_vis_min, r_vis_min = min(p.visibility for p in l_core), min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: per-joint min visibility on sh/el/wr/hip/an
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow = self.prev_sh_y = self.prev_setup_sh = self.prev_setup_hip = None
            self.cnt["desc_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.depth_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Finish locking out before stepping out of view!"
                    print(f"[DECLINE PUSHUP REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | {ml_str} | min_elbow={self.min_elbow:.1f}°, min_body={self.min_body:.1f}°", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.plank_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = self.active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Step back: Show full decline side profile")

        self.out_of_view_frames = 0

        # Active-side lock with full continuity resets on side switch
        if not self.rep_started or self.active_side is None:
            new_side = "RIGHT" if sum(p.visibility for p in r_core) > sum(p.visibility for p in l_core) else "LEFT"
            if self.active_side is not None and new_side != self.active_side:
                self.prev_elbow = self.prev_sh_y = self.prev_setup_sh = self.prev_setup_hip = None
            self.active_side = new_side
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side = "LEFT"
            self.prev_elbow = self.prev_sh_y = self.prev_setup_sh = self.prev_setup_hip = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side = "RIGHT"
            self.prev_elbow = self.prev_sh_y = self.prev_setup_sh = self.prev_setup_hip = None

        ear, (sh, el, wr, hip, an) = (r_ear, r_core) if self.active_side == "RIGHT" else (l_ear, l_core)

        # Core sagittal decline push-up kinematics
        elbow_angle = calculate_angle(sh, el, wr)
        body_angle = calculate_angle(sh, hip, an)
        neck_angle = calculate_angle(ear, sh, hip)
        ear_vis = ear.visibility >= EAR_VISIBILITY

        dx_torso, dy_torso = abs(sh.x - hip.x), abs(sh.y - hip.y)
        torso_len = max(math.hypot(dx_torso, dy_torso), 0.18)
        sh_span_ratio = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = sh_span_ratio < SETUP_MAX_SHOULDER_SPAN_RATIO
        is_side_active = sh_span_ratio < ACTIVE_MAX_SHOULDER_SPAN_RATIO

        # Scale-invariant bench elevation: measures ankle height above floor/wrist plane (invariant to elbow bend!)
        elev_ratio = (wr.y - an.y) / torso_len
        is_feet_elevated = elev_ratio >= SETUP_MIN_FEET_ELEV_RATIO
        stood_up = (dy_torso > dx_torso * 1.15) and ((an.y - hip.y) / torso_len > 0.35)

        # True shoulder-to-ankle line deviation for sag vs. pike (works at ANY bench height!)
        dx_sa = an.x - sh.x
        t_sa = max(0.0, min(1.0, (hip.x - sh.x) / dx_sa)) if abs(dx_sa) > 1e-4 else 0.5
        line_y = sh.y + t_sa * (an.y - sh.y)
        hip_dev = (hip.y - line_y) / torso_len  # >0 = downward SAG, <0 = upward PIKE

        confirmed_low_elbow = max(elbow_angle, self.prev_elbow) if (self.rep_started and self.prev_elbow is not None) else elbow_angle

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Side View + Decline Elevation + Locked Plank + Settled)
        # ---------------------------------------------------------
        is_arm_lockout = elbow_angle >= REP_COMPLETE_ELBOW_ANGLE
        is_plank = is_side_setup and (elbow_angle >= SETUP_ELBOW_MIN_ANGLE) and (body_angle >= SETUP_BODY_MIN_ANGLE) and is_feet_elevated and (not stood_up)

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

        if is_plank:
            self.plank_frames = (self.plank_frames + 1) if (self.is_ready or settled) else max(0, self.plank_frames - 1)
            if self.plank_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.plank_frames = max(0, self.plank_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Turn sideways to camera (side view required)"
            elif not is_feet_elevated:
                fb = "Elevate feet higher on box/bench above floor level"
            elif body_angle < SETUP_BODY_MIN_ANGLE:
                fb = "Straighten your body into a rigid decline plank"
            elif elbow_angle < SETUP_ELBOW_MIN_ANGLE:
                fb = "Lock out your arms at the top of the decline plank"
            else:
                fb = "Hold steady decline plank to begin..."
            return self._result("WAITING", 0, fb, elbow_angle, body_angle)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("DESCENDING", "BOTTOM", "ASCENDING"):
            self.min_elbow = min(self.min_elbow, confirmed_low_elbow)
            self.min_body = min(self.min_body, body_angle)
            if ear_vis:
                self.min_neck = min(self.min_neck, neck_angle)

            # Clean abort if user steps off bench and stands up to quit (0 phantom Bad Reps!)
            if self._step_debounce("stand_abort", stood_up, 4):
                self.state, self.is_ready = "WAITING", False
                self.plank_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = None
                self._clear_baselines()
                self._reset_rep_tracking()
                self.current_feedback = "Stepped off bench. Elevate feet in decline plank to resume."
                return self._result("WAITING", 0, self.current_feedback, elbow_angle, body_angle)

            if self._step_debounce("profile", not is_side_active, DEBOUNCE_PROFILE):
                if self.is_side_view:
                    print(f"[DECLINE PUSHUP FAULT] Lost side view: span={sh_span_ratio:.2f}", flush=True)
                self.is_side_view = False

            if self._step_debounce("flat", elev_ratio < ACTIVE_MIN_FEET_ELEV_RATIO, DEBOUNCE_FLAT):
                if self.is_decline_elevation:
                    print(f"[DECLINE PUSHUP FAULT] Feet dropped to floor level: elev={elev_ratio:.2f}", flush=True)
                self.is_decline_elevation = False

            # True Decline Sag (hip drops BELOW shoulder->ankle line)
            is_sag_mild = hip_dev > HIP_LINE_DEV_MARGIN and body_angle < ADVISORY_SAG_BODY_ANGLE
            is_sag_ext = hip_dev > HIP_LINE_DEV_MARGIN and body_angle < EXTREME_SAG_BODY_ANGLE
            if self._step_debounce("m_sag", is_sag_mild, DEBOUNCE_DIAG):
                self.mild_flags.add("sag")
            if self._step_debounce("x_sag", is_sag_ext, DEBOUNCE_EXTREME):
                if "sag" not in self.extreme_flags:
                    print(f"[DECLINE PUSHUP FAULT] Core sagging: body={body_angle:.1f}°, dev={hip_dev:+.2f}", flush=True)
                self.extreme_flags.add("sag")

            # True Decline Pike (hip rises ABOVE shoulder->ankle line)
            is_pike_mild = hip_dev < -HIP_LINE_DEV_MARGIN and body_angle < ADVISORY_PIKE_BODY_ANGLE
            is_pike_ext = hip_dev < -HIP_LINE_DEV_MARGIN and body_angle < EXTREME_PIKE_BODY_ANGLE
            if self._step_debounce("m_pike", is_pike_mild, DEBOUNCE_DIAG):
                self.mild_flags.add("pike")
            if self._step_debounce("x_pike", is_pike_ext, DEBOUNCE_EXTREME):
                if "pike" not in self.extreme_flags:
                    print(f"[DECLINE PUSHUP FAULT] Hip piking: body={body_angle:.1f}°, dev={hip_dev:+.2f}", flush=True)
                self.extreme_flags.add("pike")

            # Neck Drop (guarded by ear visibility)
            if ear_vis:
                if self._step_debounce("m_neck", neck_angle < ADVISORY_NECK_MIN_ANGLE, DEBOUNCE_DIAG):
                    self.mild_flags.add("neck")
                if self._step_debounce("x_neck", neck_angle < EXTREME_NECK_MIN_ANGLE, DEBOUNCE_EXTREME):
                    if "neck" not in self.extreme_flags:
                        print(f"[DECLINE PUSHUP FAULT] Severe neck drop: neck={neck_angle:.1f}°", flush=True)
                    self.extreme_flags.add("neck")

            # Elbow Flare Check (Advisory + Extreme, properly debounced)
            if self.state in ("DESCENDING", "BOTTOM") and confirmed_low_elbow <= VERTICAL_CHECK_ELBOW_ANGLE:
                el_vert_tilt = math.degrees(math.atan2(abs(sh.x - el.x), max(abs(el.y - sh.y), 0.02)))
                if self._step_debounce("m_flare", el_vert_tilt <= ADVISORY_ELBOW_FLARE_DEG, DEBOUNCE_DIAG):
                    self.mild_flags.add("flare")
                if self._step_debounce("x_flare", el_vert_tilt <= EXTREME_ELBOW_FLARE_DEG, DEBOUNCE_EXTREME):
                    if "flare" not in self.extreme_flags:
                        print(f"[DECLINE PUSHUP FAULT] Severe elbow flare: tilt={el_vert_tilt:.1f}°, elbow={elbow_angle:.1f}°", flush=True)
                    self.extreme_flags.add("flare")
            else:
                self._step_debounce("m_flare", False, DEBOUNCE_DIAG)
                self._step_debounce("x_flare", False, DEBOUNCE_EXTREME)

            # Scale-Invariant Hand Stagger Advisory (only when BOTH wrists are clearly unoccluded)
            if l_wr.visibility > 0.65 and r_wr.visibility > 0.65:
                wr_y_diff = abs(l_wr.y - r_wr.y) / torso_len
                wr_x_stag = abs(l_wr.x - r_wr.x) / torso_len
                if self._step_debounce("m_hands", wr_y_diff > ADVISORY_WRIST_Y_DIFF_RATIO or wr_x_stag > ADVISORY_WRIST_X_STAGGER_RATIO, DEBOUNCE_DIAG):
                    self.mild_flags.add("hands")

            # Corroborated Eccentric Free-Fall Monitor
            if self.state == "DESCENDING" and self.prev_elbow is not None and self.prev_sh_y is not None:
                drop_spd = self.prev_elbow - elbow_angle
                sh_drop = (sh.y - self.prev_sh_y) / torso_len
                if self._step_debounce("m_drop", drop_spd > ADVISORY_DROP_SPEED_MAX and sh_drop > ADVISORY_SH_DROP_MIN, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")
                if self._step_debounce("x_drop", drop_spd > EXTREME_DROP_SPEED_MAX and sh_drop > ADVISORY_SH_DROP_MIN, DEBOUNCE_DROP):
                    if "fast_drop" not in self.extreme_flags:
                        print(f"[DECLINE PUSHUP FAULT] Fast drop slam: spd={drop_spd:.1f}°/f, sh_drop={sh_drop:.2f}", flush=True)
                    self.extreme_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (NO PING-PONG + CONTINUOUS TURNAROUND)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_plank:
                self.unlock_frames += 1
                self.cnt["repush"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "PLANKING", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Lower chest toward floor."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and is_side_active and is_feet_elevated and not stood_up:
                    self.locked_bent_anchor = max(self.locked_bent_anchor, elbow_angle)
                    if self._step_debounce("repush", (self.locked_bent_anchor - elbow_angle) >= LOCKED_BENT_REPUSH_DELTA and elbow_angle <= DESCENT_START_ELBOW_ANGLE, DEBOUNCE_LOCKED_REPUSH):
                        self.locked_bent_anchor = None
                        self._start_new_pushup(elbow_angle, body_angle, landmarks, seed_pre_rep=False)
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, elbow_angle, body_angle)

        is_full_depth = confirmed_low_elbow <= FULL_DEPTH_ELBOW_ANGLE

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "PLANKING", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower chest toward floor with core braced!"

        elif self.state == "PLANKING":
            if not is_side_active or stood_up:
                self.cnt["desc_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES or (stood_up and self.rest_exit_frames >= 4):
                    self.state, self.is_ready = "WAITING", False
                    self.plank_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Stepped out of plank. Elevate feet on bench to resume."
            else:
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                # Allow descending while sideways even if feet just dropped off bench (catches flat-floor pushup BAD REP cleanly!)
                if self._step_debounce("desc_start", elbow_angle <= DESCENT_START_ELBOW_ANGLE, DEBOUNCE_DESCENT_START):
                    self.rest_exit_frames = 0
                    self._start_new_pushup(elbow_angle, body_angle, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Lower chest smoothly to 90 degrees..."
                elif elev_ratio < ACTIVE_MIN_FEET_ELEV_RATIO:
                    self.rest_exit_frames += 1
                    if self.rest_exit_frames >= REST_EXIT_FRAMES:
                        self.state, self.is_ready = "WAITING", False
                        self.plank_frames = self.rest_exit_frames = 0
                        self._clear_baselines()
                        self._reset_rep_tracking()
                        self.current_feedback = "Stepped off bench. Elevate feet on bench to resume."
                else:
                    self.rest_exit_frames = 0

        elif self.state == "DESCENDING" and not started_this_frame:
            if is_full_depth:
                self.depth_reached, self.state, self.cnt["rev"] = True, "BOTTOM", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Depth hit! Drive floor away."
            elif self._step_debounce("rev", (elbow_angle - self.min_elbow) > EARLY_ASCENT_DELTA, DEBOUNCE_HALF_REP):
                self.state = "ASCENDING"
                self.max_asc_elbow = self.stall_peak_elbow = elbow_angle
                self.min_asc_sh_y = sh.y
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Half rep: Pressing up before reaching 90° depth..."
                print(f"[DECLINE PUSHUP FAULT] Early reversal / half-rep: min_elbow={self.min_elbow:.1f}° (required <= {FULL_DEPTH_ELBOW_ANGLE}°)", flush=True)

        elif self.state == "BOTTOM" and elbow_angle > ASCENT_START_ELBOW_ANGLE and (elbow_angle - self.min_elbow) >= ASCENT_MIN_RISE_DELTA:
            self.state = "ASCENDING"
            self.max_asc_elbow = self.stall_peak_elbow = elbow_angle
            self.min_asc_sh_y = sh.y
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Press all the way up to full lockout!"

        elif self.state == "ASCENDING":
            confirmed_high_elbow = min(elbow_angle, self.prev_elbow) if self.prev_elbow is not None else elbow_angle
            self.max_asc_elbow = max(self.max_asc_elbow, confirmed_high_elbow)
            self.min_asc_sh_y = min(self.min_asc_sh_y, sh.y)
            ascended_enough = (self.max_asc_elbow - self.min_elbow) >= MIN_ASCENT_FOR_PARTIAL_REP

            if not self.depth_reached and not ascended_enough and is_full_depth:
                self.depth_reached, self.state = True, "BOTTOM"
                self.stall_frames = self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Depth hit! Drive floor away."
            else:
                clean_turn = self.max_asc_elbow >= REP_COMPLETE_ELBOW_ANGLE and (self.max_asc_elbow - elbow_angle) >= TURNAROUND_DROP_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                sh_drop_peak = (sh.y - self.min_asc_sh_y) / torso_len
                rebound_cond = (
                    ascended_enough and PARTIAL_TOP_REBOUND_MIN_ANGLE <= self.max_asc_elbow < REP_COMPLETE_ELBOW_ANGLE
                    and (self.max_asc_elbow - elbow_angle) > PARTIAL_TOP_REBOUND_DELTA
                    and (sh_drop_peak >= PARTIAL_TOP_REBOUND_DROP_MIN or (self.max_asc_elbow - elbow_angle) > PARTIAL_TOP_REBOUND_DELTA + 6.0)
                )
                if self._step_debounce("rebound", rebound_cond, DEBOUNCE_TOP_REBOUND):
                    self.full_lockout_top = False

                if ascended_enough and not is_arm_lockout and not clean_turn:
                    if elbow_angle >= self.stall_peak_elbow + ASCENDING_STALL_PROGRESS_DEG:
                        self.stall_peak_elbow, self.stall_frames = elbow_angle, 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= ASCENDING_STALL_FRAMES:
                            self.full_lockout_top = False
                else:
                    self.stall_frames, self.stall_peak_elbow = 0, elbow_angle

        if self.rep_started and not started_this_frame and self.state in ("DESCENDING", "BOTTOM", "ASCENDING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("PLANKING", "DESCENDING", "BOTTOM", "ASCENDING"):
            self.prev_elbow, self.prev_sh_y = elbow_angle, sh.y
        else:
            self.prev_elbow = self.prev_sh_y = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_top = self._step_debounce("complete", self.rep_started and not started_this_frame and is_arm_lockout, DEBOUNCE_COMPLETE)
        turned_top = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_lockout_top) and self.cnt.get("rebound", 0) >= DEBOUNCE_TOP_REBOUND
        stalled = (not self.full_lockout_top) and self.stall_frames >= ASCENDING_STALL_FRAMES

        if self.rep_started and not started_this_frame and self.state in ("ASCENDING", "BOTTOM", "DESCENDING") and (returned_top or turned_top or rebounded or stalled):
            if not self._is_real_attempt() and self.is_side_view and self.is_decline_elevation and self.full_lockout_top:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                self.state = "PLANKING"
                return self._result("PLANKING", 100, self.current_feedback, elbow_angle, body_angle)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Stay in side view! Hold decline plank to reset."
            elif not self.is_decline_elevation:
                reason = "Bad rep: Feet dropped to floor level! Keep feet elevated on bench."
            elif not self.depth_reached and not self.full_lockout_top:
                reason = "Bad rep: Half rep and no full lockout! Lower to 90° and press all the way up."
            elif not self.depth_reached:
                reason = "Bad rep: Half rep! Lower your chest until elbows reach 90°."
            elif not self.full_lockout_top:
                reason = "Bad rep: Press all the way up to full arm lockout!"
            elif "sag" in self.extreme_flags:
                reason = "Bad rep: Core collapsed (banana back)! Brace your abs and lift hips in line."
            elif "pike" in self.extreme_flags:
                reason = "Bad rep: Butt piked way too high! Keep a straight decline plank line."
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI detected plank breakdown or form instability.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            lost_setup = (not self.is_side_view) or (not self.is_decline_elevation)
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[DECLINE PUSHUP REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_elbow={self.min_elbow:.1f}°, min_body={self.min_body:.1f}°, elev={elev_ratio:+.2f}",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great decline push-up! Clean depth and rigid plank.")
                print(
                    f"[DECLINE PUSHUP REP #{rep_num} -> GOOD REP] {ml_str} | min_elbow={self.min_elbow:.1f}°, "
                    f"min_body={self.min_body:.1f}°, elev={elev_ratio:+.2f}",
                    flush=True,
                )

            # Never lock out continuous sets on form/ROM faults; only lock if side view/bench elevation lost or mid-air stall
            self.pre_rep_buffer.clear()
            if lost_setup or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = elbow_angle if (stalled and not lost_setup) else None
                self._reset_rep_tracking()
            elif (turned_top or (reason is not None and rebounded)) and is_side_active and is_feet_elevated and not stood_up:
                self._start_new_pushup(elbow_angle, body_angle, landmarks, seed_pre_rep=False)
                self.prev_elbow, self.prev_sh_y = elbow_angle, sh.y
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "PLANKING", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "PLANKING" else max(0, min(100, int(100 - abs(elbow_angle - 90.0) * 0.4)))
        if not self.is_side_view: score -= 35
        if not self.is_decline_elevation: score -= 35
        if not self.full_lockout_top: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.depth_reached and self.state == "ASCENDING": score -= 25

        return self._result(self.state, max(0, score), self.current_feedback, elbow_angle, body_angle, self.depth_reached)
