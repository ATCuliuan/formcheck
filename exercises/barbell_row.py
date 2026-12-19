import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Side View, Standing Hinge, Extended Arms)
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.35
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.46
SETUP_TORSO_MIN_ANGLE = 10.0
SETUP_TORSO_MAX_ANGLE = 70.0
SETUP_ELBOW_MIN_ANGLE = 130.0
KNEE_LOCKOUT_MAX = 168.0
SETUP_MAX_SETTLE_VELOCITY = 0.045
SETUP_MIN_READY_FRAMES = 5
UNLOCK_RESET_FRAMES = 6
MIN_VISIBILITY = 0.35
LEG_VISIBILITY = 0.40
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 12
PRE_REP_FRAMES = 5

# 2. Form Diagnostics & Extreme Safety Nets
ADVISORY_TORSO_MIN_ANGLE = 10.0
ADVISORY_TORSO_MAX_ANGLE = 72.0
EXTREME_TORSO_UPRIGHT_ANGLE = 80.0
ADVISORY_SPINE_MIN_ANGLE = 112.0
EXTREME_SPINE_MIN_ANGLE = 90.0
ADVISORY_FOREARM_MAX_TILT = 50.0
EXTREME_FOREARM_MAX_TILT = 72.0
ADVISORY_SHIN_MIN_ANGLE = 80.0
ADVISORY_SHIN_MAX_ANGLE = 100.0
ADVISORY_THIGH_MIN_ANGLE = 48.0
ADVISORY_THIGH_MAX_ANGLE = 88.0
EXTREME_KNEE_LOCKOUT_ANGLE = 175.0
ADVISORY_FOOT_ALIGN_RATIO = 0.28
ADVISORY_DROP_SPEED_MAX = 35.0

# 3. Pull Depth, Attempt Gate, Descent & Turnaround Thresholds
FULL_PULL_ELBOW_ANGLE = 92.0
ARM_HORIZONTAL_TILT_MAX = 22.0
ARM_HORIZONTAL_MAX_ELBOW = 112.0
ARM_ELBOW_SHOULDER_Y_RATIO = 0.10
PULL_START_ELBOW_ANGLE = 120.0
DEBOUNCE_PULL_START = 3
MIN_ATTEMPT_ELBOW_ANGLE = 112.0
MIN_VALID_REP_ELBOW_GAIN = 18.0
MIN_ATTEMPT_FRAMES = 6
RETURN_START_ELBOW_ANGLE = 100.0
RETURN_MIN_RISE_DELTA = 8.0
EARLY_REVERSAL_DELTA = 10.0
DEBOUNCE_HALF_REP = 3
REP_COMPLETE_ELBOW_ANGLE = 128.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_PULL_DELTA = 10.0
DEBOUNCE_TURNAROUND = 2

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 3
DEBOUNCE_DIAG = 6
DEBOUNCE_TORSO = 8
DEBOUNCE_EXTREME = 5
DEBOUNCE_DROP = 3

ML_FAULT_CONFIDENCE_THRESHOLD = 0.65
MIN_STGCN_REP_FRAMES = 4
SEQUENCE_LENGTH = 30
BARBELL_ROW_MASKED_JOINTS = (13, 14, 15, 17, 18, 19)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("spine", "Bad rep: AI flagged back rounding! Keep your spine flat and chest proud."),
    ("torso", "Bad rep: AI flagged torso lifting out of hinge! Stay hinged forward."),
    ("forearm", "Bad rep: AI flagged curling the bar! Drive elbows straight back."),
    ("knee", "Bad rep: AI flagged locked/stiff legs! Keep a soft bend in your knees."),
)
EXTREME_SAFETY = (
    ("torso", "Bad rep: Stood upright out of hinge! Stay hinged forward over the bar."),
    ("spine", "Bad rep: Severe back rounding! Flatten your spine before pulling."),
    ("forearm", "Bad rep: Severe bicep curl cheat! Drive elbows back with vertical forearms."),
    ("knee", "Bad rep: Knees locked stiff! Keep a soft athletic bend in your knees."),
)
GOOD_REMINDERS = (
    ("spine", "Good rep! Reminder: Brace your core tightly to keep a flatter spine."),
    ("torso", "Good rep! Reminder: Keep your torso angle steady throughout the row."),
    ("forearm", "Good rep! Reminder: Keep forearms vertical and drive through elbows."),
    ("knee", "Good rep! Reminder: Keep a soft bend in your knees without locking out."),
    ("shin", "Good rep! Reminder: Keep shins closer to vertical."),
    ("feet", "Good rep! Reminder: Keep both feet aligned parallel."),
    ("fast_drop", "Good rep! Reminder: Lower the bar slower with eccentric control."),
)


class BarbellRowTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = None
        self.ready_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Stand sideways, hinge at hips, keep knees softly bent"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_setup_history()
        self._reset_rep_tracking()

        self.interpreter = None
        resolved = os.path.join("models", "tflite", "st_gcn_barbell_row.tflite")
        if os.path.exists(resolved):
            try:
                self.interpreter = Interpreter(model_path=resolved)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[BARBELL ROW ST-GCN] Loaded {resolved} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[BARBELL ROW ERROR] Failed to load {resolved}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[BARBELL ROW ST-GCN] Model not found at {resolved}; running kinematics only.", flush=True)

    def _clear_setup_history(self):
        self.last_extended_elbow = self.prev_setup_wr = self.prev_setup_sh = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.pull_reached = False
        self.is_side_view = self.ml_ok = True
        self.rep_start_elbow = REP_COMPLETE_ELBOW_ANGLE
        self.min_elbow = self.min_spine = 180.0
        self.max_torso_angle = self.max_return_elbow = 0.0
        self.prev_elbow = None
        self.mild_flags = set()
        self.extreme_flags = set()
        self.cnt = {}
        self.frame_buffer = []

    def _step_debounce(self, key, cond, limit):
        val = (self.cnt.get(key, 0) + 1) if cond else max(0, self.cnt.get(key, 0) - 1)
        self.cnt[key] = val
        return val >= limit

    def _is_real_attempt(self):
        if self.pull_reached:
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
        ntu[0] = (ntu[12] + ntu[16]) * 0.5
        ntu[2] = (ntu[4] + ntu[8]) * 0.5
        ntu[1] = (ntu[0] + ntu[2]) * 0.5
        ntu[20] = ntu[2]
        return ntu

    def _prepare_stgcn_sequence(self, rep_frames):
        """Canonical 2D sagittal torso normalization (Z-free & 100% mirror-invariant) matching prepare_fit3d_data.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)
        seq[:, BARBELL_ROW_MASKED_JOINTS, :] = 0.0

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
            print(f"[BARBELL ROW ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[BARBELL ROW ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_row(self, elbow, landmarks, seed_pre_rep=True):
        prior_elbow = self.prev_elbow
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_elbow = prior_elbow
        self.state, self.rep_started = "ASCENDING", True
        anchor = self.last_extended_elbow if self.last_extended_elbow is not None else REP_COMPLETE_ELBOW_ANGLE
        self.rep_start_elbow = max(anchor, elbow)
        self.min_elbow = elbow
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, elbow=0.0, knee=0.0, hip=0.0, shin=0.0, thigh=0.0, depth=False):
        return {
            "exercise": "Barbell Row",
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
            "shin_angle": round(shin, 1),
            "thigh_angle": round(thigh, 1),
            "depth_reached": depth,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        PL = self.mp_pose.PoseLandmark
        l_ear, r_ear = landmarks[PL.LEFT_EAR.value], landmarks[PL.RIGHT_EAR.value]
        l_core = (landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.LEFT_ELBOW.value], landmarks[PL.LEFT_WRIST.value], landmarks[PL.LEFT_HIP.value])
        r_core = (landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_ELBOW.value], landmarks[PL.RIGHT_WRIST.value], landmarks[PL.RIGHT_HIP.value])
        l_sh, r_sh = l_core[0], r_core[0]
        l_kn, r_kn = landmarks[PL.LEFT_KNEE.value], landmarks[PL.RIGHT_KNEE.value]
        l_an, r_an = landmarks[PL.LEFT_ANKLE.value], landmarks[PL.RIGHT_ANKLE.value]
        l_vis_min, r_vis_min = min(p.visibility for p in l_core), min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping frame_buffer
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow = self.prev_setup_wr = self.prev_setup_sh = None
            self.cnt["pull_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.pull_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    self.current_feedback = "Bad rep: Finish lowering the bar inside the frame!"
                    print(f"[BARBELL ROW REP #{self.good_reps + self.bad_reps} -> BAD REP] Reason: {self.current_feedback} | {ml_str}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.ready_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.active_side = None
                self._clear_setup_history()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Step back to show full body profile (side view)")

        self.out_of_view_frames = 0

        # Active-side lock
        if not self.rep_started or self.active_side is None:
            l_sum = l_core[0].visibility + l_core[1].visibility + l_core[3].visibility + l_kn.visibility
            r_sum = r_core[0].visibility + r_core[1].visibility + r_core[3].visibility + r_kn.visibility
            self.active_side = "RIGHT" if r_sum > l_sum else "LEFT"
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_elbow = "LEFT", None
            self.prev_setup_wr = self.prev_setup_sh = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_elbow = "RIGHT", None
            self.prev_setup_wr = self.prev_setup_sh = None

        ear, (sh, el, wr, hip), kn, an = (r_ear, r_core, r_kn, r_an) if self.active_side == "RIGHT" else (l_ear, l_core, l_kn, l_an)

        # Core sagittal row geometry
        elbow = calculate_angle(sh, el, wr)
        confirmed_low_elbow = max(elbow, self.prev_elbow) if (self.rep_started and self.prev_elbow is not None) else elbow

        dx_torso, dy_torso = abs(sh.x - hip.x), abs(sh.y - hip.y)
        torso_len = max(math.hypot(dx_torso, dy_torso), 0.20)
        span_ratio = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = span_ratio < SETUP_MAX_SHOULDER_SPAN_RATIO
        is_side_active = span_ratio < ACTIVE_MAX_SHOULDER_SPAN_RATIO
        torso_angle_horiz = math.degrees(math.atan2(dy_torso, dx_torso)) if dx_torso > 1e-6 else 90.0

        spine_angle = calculate_angle(ear, sh, hip) if ear.visibility >= MIN_VISIBILITY else None
        kn_vis = kn.visibility >= LEG_VISIBILITY and 0.0 <= kn.y <= 1.05
        an_vis = an.visibility >= LEG_VISIBILITY and 0.0 <= an.y <= 1.05
        both_an_vis = l_an.visibility >= LEG_VISIBILITY and r_an.visibility >= LEG_VISIBILITY and 0.0 <= l_an.y <= 1.05 and 0.0 <= r_an.y <= 1.05

        raw_knee = calculate_angle(hip, kn, an) if (kn_vis and an_vis) else 155.0
        is_knee_locked = (kn_vis and an_vis) and raw_knee > KNEE_LOCKOUT_MAX

        if kn_vis:
            dx_th, dy_th = abs(hip.x - kn.x), abs(hip.y - kn.y)
            thigh_angle = math.degrees(math.atan2(dy_th, dx_th)) if dx_th > 1e-6 else 90.0
        else:
            thigh_angle = 68.0
        thigh_in_window = ADVISORY_THIGH_MIN_ANGLE <= thigh_angle <= ADVISORY_THIGH_MAX_ANGLE
        hip_hinge_angle = calculate_angle(sh, hip, kn) if kn_vis else 120.0
        is_standing_legs = (not kn_vis) or (thigh_angle >= 35.0 and hip_hinge_angle <= 155.0)

        if kn_vis and an_vis:
            dx_shn, dy_shn = abs(kn.x - an.x), abs(kn.y - an.y)
            shin_angle = math.degrees(math.atan2(dy_shn, dx_shn)) if dx_shn > 1e-6 else 90.0
        else:
            shin_angle = 90.0
        ankle_offset_ratio = (abs(l_an.x - r_an.x) / torso_len) if both_an_vis else 0.0

        dx_arm, dy_arm = abs(el.x - sh.x), abs(el.y - sh.y)
        arm_tilt_horiz = math.degrees(math.atan2(dy_arm, dx_arm)) if dx_arm > 1e-6 else 90.0
        is_upper_arm_horiz = confirmed_low_elbow <= ARM_HORIZONTAL_MAX_ELBOW and (arm_tilt_horiz <= ARM_HORIZONTAL_TILT_MAX or el.y <= sh.y + ARM_ELBOW_SHOULDER_Y_RATIO * torso_len)

        dx_fa, dy_fa = abs(wr.x - el.x), abs(wr.y - el.y)
        forearm_tilt = math.degrees(math.atan2(dx_fa, dy_fa)) if dy_fa > 1e-6 else 90.0

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Side View + Standing Hinge + Extended Arms + Soft Knees)
        # ---------------------------------------------------------
        is_in_hinge = (
            is_side_setup and is_standing_legs and not is_knee_locked
            and SETUP_TORSO_MIN_ANGLE <= torso_angle_horiz <= SETUP_TORSO_MAX_ANGLE
            and elbow > SETUP_ELBOW_MIN_ANGLE
        )

        if self.prev_setup_side != self.active_side:
            self.prev_setup_wr = self.prev_setup_sh = None
            self.prev_setup_side = self.active_side

        if self.prev_setup_wr is not None and self.prev_setup_sh is not None:
            wr_vel = math.hypot(wr.x - self.prev_setup_wr[0], wr.y - self.prev_setup_wr[1]) / torso_len
            sh_vel = math.hypot(sh.x - self.prev_setup_sh[0], sh.y - self.prev_setup_sh[1]) / torso_len
            settled = wr_vel <= SETUP_MAX_SETTLE_VELOCITY and sh_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_wr, self.prev_setup_sh = (wr.x, wr.y), (sh.x, sh.y)

        if elbow >= REP_COMPLETE_ELBOW_ANGLE:
            self.last_extended_elbow = elbow

        if is_in_hinge:
            self.ready_frames = (self.ready_frames + 1) if (self.is_ready or settled) else max(0, self.ready_frames - 1)
            if self.ready_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.ready_frames = max(0, self.ready_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Turn sideways to camera (side view)"
            elif not is_standing_legs:
                fb = "Stand on your feet and hinge at the hips"
            elif is_knee_locked:
                fb = "Bend knees slightly, avoid locking legs"
            elif torso_angle_horiz > SETUP_TORSO_MAX_ANGLE:
                fb = "Hinge forward at the hips (~30°-60°)"
            else:
                fb = "Hinge at hips, keep knees soft, let arms hang down"
            return self._result("WAITING", 0, fb, elbow, raw_knee, torso_angle_horiz, shin_angle, thigh_angle)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("ASCENDING", "TOP", "DESCENDING"):
            self.min_elbow = min(self.min_elbow, confirmed_low_elbow)
            self.max_torso_angle = max(self.max_torso_angle, torso_angle_horiz)
            if spine_angle is not None:
                self.min_spine = min(self.min_spine, spine_angle)

            if self._step_debounce("profile", not is_side_active, DEBOUNCE_PROFILE):
                if self.is_side_view:
                    print(f"[BARBELL ROW FAULT] Lost side view: ratio={span_ratio:.2f}", flush=True)
                self.is_side_view = False

            torso_out = torso_angle_horiz < ADVISORY_TORSO_MIN_ANGLE or torso_angle_horiz > ADVISORY_TORSO_MAX_ANGLE
            if self._step_debounce("m_torso", torso_out, DEBOUNCE_TORSO): self.mild_flags.add("torso")
            if self._step_debounce("x_torso", torso_angle_horiz > EXTREME_TORSO_UPRIGHT_ANGLE, DEBOUNCE_EXTREME): self.extreme_flags.add("torso")

            if spine_angle is not None:
                if self._step_debounce("m_spine", spine_angle < ADVISORY_SPINE_MIN_ANGLE, DEBOUNCE_DIAG): self.mild_flags.add("spine")
                if self._step_debounce("x_spine", spine_angle < EXTREME_SPINE_MIN_ANGLE, DEBOUNCE_EXTREME): self.extreme_flags.add("spine")

            if self._step_debounce("m_forearm", forearm_tilt >= ADVISORY_FOREARM_MAX_TILT, DEBOUNCE_DIAG): self.mild_flags.add("forearm")
            if self._step_debounce("x_forearm", forearm_tilt >= EXTREME_FOREARM_MAX_TILT, DEBOUNCE_EXTREME): self.extreme_flags.add("forearm")

            if kn_vis and an_vis:
                bad_knee = is_knee_locked or ((not thigh_in_window) and raw_knee > 164.0)
                if self._step_debounce("m_knee", bad_knee, DEBOUNCE_DIAG): self.mild_flags.add("knee")
                if self._step_debounce("x_knee", raw_knee > EXTREME_KNEE_LOCKOUT_ANGLE, DEBOUNCE_EXTREME): self.extreme_flags.add("knee")
                bad_shin = shin_angle < ADVISORY_SHIN_MIN_ANGLE or shin_angle > ADVISORY_SHIN_MAX_ANGLE
                if self._step_debounce("m_shin", bad_shin, DEBOUNCE_DIAG): self.mild_flags.add("shin")

            if both_an_vis and self._step_debounce("m_feet", ankle_offset_ratio > ADVISORY_FOOT_ALIGN_RATIO, DEBOUNCE_DIAG):
                self.mild_flags.add("feet")

            if self.state == "DESCENDING" and self.prev_elbow is not None:
                if self._step_debounce("m_drop", (elbow - self.prev_elbow) > ADVISORY_DROP_SPEED_MAX, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (NO PING-PONG + CONTINUOUS TURNAROUND)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_in_hinge:
                self.unlock_frames += 1
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames = "EXTENDED", 0
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Pull bar toward your lower chest/belly."
            else:
                self.unlock_frames = 0
            return self._result(self.state, 0, self.current_feedback, elbow, raw_knee, torso_angle_horiz, shin_angle, thigh_angle)

        is_full_row = confirmed_low_elbow <= FULL_PULL_ELBOW_ANGLE or is_upper_arm_horiz

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "EXTENDED", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Pull bar toward your lower chest/belly!"

        elif self.state == "EXTENDED":
            left_hinge = (not is_side_active) or (not is_standing_legs) or torso_angle_horiz > EXTREME_TORSO_UPRIGHT_ANGLE
            if left_hinge:
                self.cnt["pull_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.ready_frames = self.rest_exit_frames = 0
                    self._clear_setup_history()
                    self._reset_rep_tracking()
                    self.current_feedback = "Standing up. Hinge forward sideways to resume rows."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                if self._step_debounce("pull_start", torso_angle_horiz <= ADVISORY_TORSO_MAX_ANGLE and elbow < PULL_START_ELBOW_ANGLE, DEBOUNCE_PULL_START):
                    self._start_new_row(elbow, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Drive elbows up past your torso..."

        elif self.state == "ASCENDING" and not started_this_frame:
            if is_full_row:
                self.pull_reached, self.state, self.cnt["rev"] = True, "TOP", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full row depth hit! Lower under control."
            elif self._step_debounce("rev", (elbow - self.min_elbow) > EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP):
                self.state, self.max_return_elbow, self.cnt["turn"] = "DESCENDING", elbow, 0
                self.current_feedback = "Perform a full rep! Pull elbows up level with your torso."
                print(f"[BARBELL ROW FAULT] Early reversal before row depth: min_elbow={self.min_elbow:.1f}°", flush=True)

        elif self.state == "TOP" and elbow > RETURN_START_ELBOW_ANGLE and (elbow - self.min_elbow) >= RETURN_MIN_RISE_DELTA:
            self.state, self.max_return_elbow, self.cnt["turn"] = "DESCENDING", elbow, 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Control the bar down..."

        elif self.state == "DESCENDING":
            self.max_return_elbow = max(self.max_return_elbow, elbow)
            if not self.pull_reached and is_full_row:
                self.pull_reached, self.state = True, "TOP"
                self.cnt["rev"] = self.cnt["turn"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full row depth hit! Lower under control."
            else:
                clean_turn = self.max_return_elbow >= REP_COMPLETE_ELBOW_ANGLE and (self.max_return_elbow - elbow) >= TURNAROUND_PULL_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

        if self.rep_started and not started_this_frame and self.state in ("ASCENDING", "TOP", "DESCENDING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        self.prev_elbow = elbow if self.state in ("EXTENDED", "ASCENDING", "TOP", "DESCENDING") else None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_extended = self._step_debounce("complete", self.rep_started and not started_this_frame and elbow >= REP_COMPLETE_ELBOW_ANGLE, DEBOUNCE_COMPLETE)
        turned_bottom = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND

        if self.rep_started and not started_this_frame and self.state in ("DESCENDING", "TOP", "ASCENDING") and (returned_extended or turned_bottom):
            if not self._is_real_attempt():
                self._reset_rep_tracking()
                if is_side_active and is_standing_legs and torso_angle_horiz <= EXTREME_TORSO_UPRIGHT_ANGLE:
                    self.state = "EXTENDED"
                    return self._result("EXTENDED", 100, self.current_feedback, elbow, raw_knee, torso_angle_horiz, shin_angle, thigh_angle)
                self.state, self.is_ready, self.ready_frames = "WAITING", False, 0
                self._clear_setup_history()
                return self._result("WAITING", 0, "Standing up. Hinge forward sideways to resume rows.", elbow, raw_knee, torso_angle_horiz, shin_angle, thigh_angle)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Stay in side view! Stand sideways and hinge at hips to reset."
            elif not self.pull_reached:
                reason = "Bad rep: Half rep! Pull elbows higher until level with your torso."
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged barbell row spinal or posture breakdown.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + 1
            lost_hinge_setup = (not self.is_side_view) or (not is_standing_legs) or (torso_angle_horiz > EXTREME_TORSO_UPRIGHT_ANGLE)
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[BARBELL ROW REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_elbow={self.min_elbow:.1f}°, max_torso={self.max_torso_angle:.1f}°, min_spine={self.min_spine:.1f}°",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great barbell row! Clean hinge and full back contraction.")
                print(
                    f"[BARBELL ROW REP #{rep_num} -> GOOD REP] {ml_str} | "
                    f"min_elbow={self.min_elbow:.1f}°, max_torso={self.max_torso_angle:.1f}°, min_spine={self.min_spine:.1f}°",
                    flush=True,
                )

            # Never lock out continuous sets on normal form/ROM faults (fixes 128° vs 130° gap bug); only lock if side view or hinge stance was lost
            if lost_hinge_setup:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self._reset_rep_tracking()
            elif turned_bottom and is_side_active and is_standing_legs and torso_angle_horiz <= EXTREME_TORSO_UPRIGHT_ANGLE:
                self._start_new_row(elbow, landmarks, seed_pre_rep=False)
                self.prev_elbow = elbow
            else:
                self.state = "EXTENDED"
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "EXTENDED" else int(max(0.0, min(1.0, (150.0 - elbow) / 60.0)) * 100)
        if not self.is_side_view: score -= 35
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.pull_reached and self.rep_started: score -= 25

        return self._result(self.state, max(0, score), self.current_feedback, elbow, raw_knee, torso_angle_horiz, shin_angle, thigh_angle, self.pull_reached)
