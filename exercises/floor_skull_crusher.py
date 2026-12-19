import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Supine Lying Flat, Side View, Arms Stacked Above Chest + Settled)
SETUP_LOCKOUT_MIN_ELBOW_ANGLE = 148.0
SETUP_UPPER_ARM_MIN_ANGLE = 64.0
SETUP_UPPER_ARM_MAX_ANGLE = 124.0
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.44
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.56
SETUP_MIN_ELBOW_ABOVE_SHOULDER = 0.08
SETUP_MIN_WRIST_ABOVE_SHOULDER = 0.16
SETUP_MAX_SETTLE_VELOCITY = 0.065
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 4
MIN_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 15
PRE_REP_FRAMES = 5

# 2. Exercise Identity & Non-Muting Form Diagnostics / Extreme Safety Nets
PRESS_CHEAT_MIN_ELBOW_ABOVE = 0.04       # Elbow dropping to/below shoulder line -> floor bench press cheat
ADVISORY_UPPER_ARM_MIN_ANGLE = 62.0
ADVISORY_UPPER_ARM_MAX_ANGLE = 126.0
EXTREME_UPPER_ARM_MIN_ANGLE = 48.0
EXTREME_UPPER_ARM_MAX_ANGLE = 142.0
ADVISORY_UPPER_ARM_SWING_DEG = 28.0
EXTREME_UPPER_ARM_SWING_DEG = 44.0
ADVISORY_ECCENTRIC_DROP_SPEED = 26.0
ADVISORY_WRIST_DROP_MIN = 0.06

# 3. Depth, Half-Rep, Continuous Turnaround & Full-Lockout ROM Thresholds
FULL_DEPTH_MAX_ELBOW_ANGLE = 85.0
HALF_DEPTH_MAX_ELBOW_ANGLE = 112.0
MIN_VALID_REP_ELBOW_ANGLE = 132.0
MIN_ACTIVE_REP_FRAMES = 8
MIN_ATTEMPT_FRAMES = 6
LOWERING_START_ELBOW_ANGLE = 142.0
DEBOUNCE_LOWER_START = 2
PRESSING_START_ELBOW_ANGLE = 92.0
PRESSING_MIN_RISE_DELTA = 8.0
EARLY_REVERSAL_DELTA = 10.0
REP_COMPLETE_ELBOW_ANGLE = 148.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_DROP_DELTA = 8.0
DEBOUNCE_TURNAROUND = 2
MIN_ASCENT_FOR_PARTIAL_REP = 18.0
PARTIAL_TOP_REBOUND_MIN_ANGLE = 114.0
PARTIAL_TOP_REBOUND_DELTA = 12.0
PARTIAL_TOP_REBOUND_DROP_MIN = 0.05
DEBOUNCE_TOP_REBOUND = 3
PRESSING_STALL_FRAMES = 26
PRESSING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_REDROP_DELTA = 14.0
DEBOUNCE_LOCKED_REDROP = 3

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 4
DEBOUNCE_PRESS_CHEAT = 4
DEBOUNCE_DRIFT_DIAG = 4
DEBOUNCE_EXTREME_DRIFT = 5
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 4

ML_FAULT_CONFIDENCE_THRESHOLD = 0.70
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
SKULL_CRUSHER_MASKED_JOINTS = (3, 7, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 24)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("fwd", "Bad rep: AI flagged elbows drifting toward your hips! Keep upper arms vertical."),
    ("bwd", "Bad rep: AI flagged elbows drifting behind your head! Keep upper arms fixed."),
    ("swing", "Bad rep: AI flagged upper-arm swinging! Lock elbows in place and hinge only at the elbow."),
)
EXTREME_SAFETY = (
    ("fwd", "Bad rep: Upper arms collapsed toward your hips! Keep elbows stacked over shoulders."),
    ("bwd", "Bad rep: Elbows swung far behind your head! Rotate only at the elbow joint."),
    ("swing", "Bad rep: Excess upper-arm swing! Keep elbows fixed vertically over your shoulders."),
)
GOOD_REMINDERS = (
    ("fwd", "Good rep! Reminder: Keep upper arms vertical, avoid drifting toward hips."),
    ("bwd", "Good rep! Reminder: Keep elbows stacked over shoulders, avoid pulling back."),
    ("swing", "Good rep! Reminder: Keep elbows locked still as you lower and press."),
    ("fast_drop", "Good rep! Reminder: Lower slower toward your forehead with control."),
)


class FloorSkullCrusherTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = self.locked_bent_anchor = None
        self.setup_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Lie flat sideways on your back, arms straight up above chest"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_floor_skull_crusher.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[FLOOR SKULL CRUSHER ST-GCN] Loaded {model_path} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[FLOOR SKULL CRUSHER ERROR] Failed to load {model_path}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[FLOOR SKULL CRUSHER ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.prev_setup_sh = self.prev_setup_wr = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.full_depth_reached = self.half_depth_reached = False
        self.full_lockout_top = self.is_side_view = self.is_lying_supine = self.shoulders_stable = self.ml_ok = True
        self.min_elbow = self.min_uarm = self.pressing_base_elbow = 180.0
        self.min_el_abv = 1.0
        self.min_pressing_wr_y = 1.0
        self.max_uarm = self.max_pressing_elbow = self.stall_peak_elbow = 0.0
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
        if self.active_rep_frames < MIN_ACTIVE_REP_FRAMES:
            return False
        if self.full_depth_reached:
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

        # Side-view far-arm occlusion lock: mirror camera-facing near arm ONLY when far elbow/wrist is occluded
        near_is_right = (self.active_side == "RIGHT") if self.active_side is not None else (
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
        """Aspect-ratio-invariant 2D sagittal normalization (X/p90_torso_dx, Y/p90_arm_reach_dy, Z=0, head+leg-masked, mirror-invariant, clipped ±5.0) matching prepare_raw_video.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)

        hip_dx = float(np.mean(seq[:, 0, 0] - seq[:, 2, 0]))
        head_dx = float(np.mean(seq[:, 2, 0] - seq[:, 3, 0]))
        facing_sign = (1.0 if hip_dx >= 0.0 else -1.0) if abs(hip_dx) >= 0.015 else (1.0 if head_dx >= 0.0 else -1.0)

        if facing_sign < 0.0:
            for l_i, r_i in LR_SWAP_PAIRS:
                tmp = seq[:, l_i, :].copy()
                seq[:, l_i, :] = seq[:, r_i, :]
                seq[:, r_i, :] = tmp

        scale_x = max(float(np.percentile(np.abs(seq[:, 0, 0] - seq[:, 2, 0]), 90)), 0.04)
        top_wr_y = np.minimum(seq[:, 6, 1], seq[:, 10, 1])
        scale_y = max(float(np.percentile(np.abs(seq[:, 2, 1] - top_wr_y), 90)), 0.04)

        seq[:, SKULL_CRUSHER_MASKED_JOINTS, :] = 0.0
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
            n_ely = float(np.max(0.5 * (seq[:, 5, 1] + seq[:, 9, 1])))
            n_elxr = float(np.ptp(0.5 * (seq[:, 5, 0] + seq[:, 9, 0])))
            n_wry = float(np.max(0.5 * (seq[:, 6, 1] + seq[:, 10, 1])))
            print(f"[FLOOR SKULL CRUSHER ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f} | in_span={n_span:.2f}, in_elY={n_ely:+.2f}, in_elXr={n_elxr:.2f}, in_wrYb={n_wry:+.2f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[FLOOR SKULL CRUSHER ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_rep(self, elbow_angle, upper_arm_angle, el_abv, landmarks, seed_pre_rep=True):
        p_el, p_wy = self.prev_elbow, self.prev_wrist_y
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_elbow, self.prev_wrist_y = p_el, p_wy
        self.state, self.rep_started = "LOWERING", True
        self.min_elbow = max(elbow_angle, p_el) if p_el is not None else elbow_angle
        self.min_uarm = self.max_uarm = upper_arm_angle
        self.min_el_abv = el_abv
        self.active_rep_frames = 1
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, el=0.0, depth=False):
        return {
            "exercise": "Floor Skull Crusher",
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

    def process_frame(self, landmarks):
        PL = self.mp_pose.PoseLandmark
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
        l_vis_min = min(p.visibility for p in l_core)
        r_vis_min = min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: per-joint min visibility on sh/el/wr/hip
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow = self.prev_wrist_y = self.prev_setup_sh = self.prev_setup_wr = None
            self.cnt["lower_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.full_depth_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Finish locking out overhead before stepping out of view!"
                    print(f"[FLOOR SKULL CRUSHER REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | {ml_str} | min_elbow={self.min_elbow:.1f}°", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.setup_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = self.active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Show full side profile lying down")

        self.out_of_view_frames = 0

        # Active-side lock with continuity resets on side switch
        if not self.rep_started or self.active_side is None:
            new_side = "RIGHT" if sum(p.visibility for p in r_core) >= sum(p.visibility for p in l_core) else "LEFT"
            if self.active_side is not None and new_side != self.active_side:
                self.prev_elbow = self.prev_wrist_y = self.prev_setup_sh = self.prev_setup_wr = None
            self.active_side = new_side
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side = "LEFT"
            self.prev_elbow = self.prev_wrist_y = self.prev_setup_sh = self.prev_setup_wr = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side = "RIGHT"
            self.prev_elbow = self.prev_wrist_y = self.prev_setup_sh = self.prev_setup_wr = None

        sh, el, wr, hip = r_core if self.active_side == "RIGHT" else l_core

        # Core Sagittal Joint Angles & Anatomical Scale
        elbow_angle = calculate_angle(sh, el, wr)
        upper_arm_angle = calculate_angle(hip, sh, el)

        dx_torso, dy_torso = abs(sh.x - hip.x), abs(sh.y - hip.y)
        torso_len = max(math.hypot(dx_torso, dy_torso), 0.16)
        sh_span = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = sh_span < SETUP_MAX_SHOULDER_SPAN_RATIO
        is_side_active = sh_span < ACTIVE_MAX_SHOULDER_SPAN_RATIO

        # Strict supine lying-flat check (<= 29° incline) + early sit-up / stand-up transition abort (> 33° incline -> 0 phantom Bad Reps when switching sides or quitting!)
        is_lying_horiz = dy_torso <= (dx_torso * 0.55)
        sat_up = dy_torso > (dx_torso * 0.65)
        el_abv = (sh.y - el.y) / torso_len
        wr_abv = (sh.y - wr.y) / torso_len
        elbows_above = el_abv >= SETUP_MIN_ELBOW_ABOVE_SHOULDER
        wrists_above = wr_abv >= SETUP_MIN_WRIST_ABOVE_SHOULDER

        confirmed_low_elbow = max(elbow_angle, self.prev_elbow) if (self.rep_started and self.prev_elbow is not None) else elbow_angle

        # Stillness lock during setup
        if self.prev_setup_side != self.active_side:
            self.prev_setup_sh = self.prev_setup_wr = None
            self.prev_setup_side = self.active_side

        if self.prev_setup_sh is not None and self.prev_setup_wr is not None:
            sh_vel = math.hypot(sh.x - self.prev_setup_sh[0], sh.y - self.prev_setup_sh[1]) / torso_len
            wr_vel = math.hypot(wr.x - self.prev_setup_wr[0], wr.y - self.prev_setup_wr[1]) / torso_len
            settled = sh_vel <= SETUP_MAX_SETTLE_VELOCITY and wr_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_sh, self.prev_setup_wr = (sh.x, sh.y), (wr.x, wr.y)

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Supine Side View + Locked Overhead Arms + Settled)
        # ---------------------------------------------------------
        is_arm_lockout = (elbow_angle >= REP_COMPLETE_ELBOW_ANGLE) and elbows_above and is_lying_horiz and (not sat_up)
        is_at_top = (
            is_side_setup and is_lying_horiz and elbows_above and wrists_above and (not sat_up)
            and (elbow_angle >= SETUP_LOCKOUT_MIN_ELBOW_ANGLE)
            and (SETUP_UPPER_ARM_MIN_ANGLE <= upper_arm_angle <= SETUP_UPPER_ARM_MAX_ANGLE)
        )

        if is_at_top:
            self.setup_frames = (self.setup_frames + 1) if (self.is_ready or settled) else max(0, self.setup_frames - 1)
            if self.setup_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.setup_frames = max(0, self.setup_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Turn sideways to camera (side view required)"
            elif not is_lying_horiz or sat_up:
                fb = "Lie flat on your back on the floor to begin"
            elif not (elbows_above and wrists_above):
                fb = "Raise arms straight up above your chest to begin"
            elif elbow_angle < SETUP_LOCKOUT_MIN_ELBOW_ANGLE:
                fb = "Lock arms straight vertically over your chest to begin"
            elif not (SETUP_UPPER_ARM_MIN_ANGLE <= upper_arm_angle <= SETUP_UPPER_ARM_MAX_ANGLE):
                fb = "Stack your elbows vertically above your shoulders to begin"
            else:
                fb = "Hold steady at overhead lockout to begin..."
            return self._result("WAITING", 0, fb, elbow_angle)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("LOWERING", "BOTTOM", "PRESSING"):
            self.min_elbow = min(self.min_elbow, confirmed_low_elbow)
            self.min_uarm = min(self.min_uarm, upper_arm_angle)
            self.max_uarm = max(self.max_uarm, upper_arm_angle)
            self.min_el_abv = min(self.min_el_abv, el_abv)
            ua_swing = self.max_uarm - self.min_uarm

            # Clean abort when user sits up / stands up to switch sides or press 'q' (fast 2-frame abort beats any completion trigger -> 0 phantom Bad Reps!)
            if self._step_debounce("sit_abort", sat_up, 2):
                self.state, self.is_ready = "WAITING", False
                self.setup_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = None
                self._clear_baselines()
                self._reset_rep_tracking()
                self.current_feedback = "Sat up. Lie flat with arms locked over chest to resume."
                return self._result("WAITING", 0, self.current_feedback, elbow_angle)

            if self._step_debounce("profile", (not is_side_active) or (not is_lying_horiz), DEBOUNCE_PROFILE):
                if not is_lying_horiz:
                    if self.is_lying_supine:
                        print("[FLOOR SKULL CRUSHER FAULT] Left lying flat floor position!", flush=True)
                    self.is_lying_supine = False
                else:
                    if self.is_side_view:
                        print(f"[FLOOR SKULL CRUSHER FAULT] Lost side view: ratio={sh_span:.2f}", flush=True)
                    self.is_side_view = False

            if self._step_debounce("press_cheat", el_abv < PRESS_CHEAT_MIN_ELBOW_ABOVE, DEBOUNCE_PRESS_CHEAT):
                if self.shoulders_stable:
                    print(f"[FLOOR SKULL CRUSHER FAULT] Elbow dropped to shoulder level (floor press cheat): el_abv={el_abv:+.2f}", flush=True)
                self.shoulders_stable = False

            if self._step_debounce("m_fwd", upper_arm_angle < ADVISORY_UPPER_ARM_MIN_ANGLE, DEBOUNCE_DRIFT_DIAG):
                self.mild_flags.add("fwd")
            if self._step_debounce("x_fwd", upper_arm_angle < EXTREME_UPPER_ARM_MIN_ANGLE, DEBOUNCE_EXTREME_DRIFT):
                if "fwd" not in self.extreme_flags:
                    print(f"[FLOOR SKULL CRUSHER FAULT] Extreme forward upper-arm collapse: uarm={upper_arm_angle:.1f}°", flush=True)
                self.extreme_flags.add("fwd")

            if self._step_debounce("m_bwd", upper_arm_angle > ADVISORY_UPPER_ARM_MAX_ANGLE, DEBOUNCE_DRIFT_DIAG):
                self.mild_flags.add("bwd")
            if self._step_debounce("x_bwd", upper_arm_angle > EXTREME_UPPER_ARM_MAX_ANGLE, DEBOUNCE_EXTREME_DRIFT):
                if "bwd" not in self.extreme_flags:
                    print(f"[FLOOR SKULL CRUSHER FAULT] Extreme backward pullover drift: uarm={upper_arm_angle:.1f}°", flush=True)
                self.extreme_flags.add("bwd")

            if self._step_debounce("m_swing", ua_swing > ADVISORY_UPPER_ARM_SWING_DEG, DEBOUNCE_DRIFT_DIAG):
                self.mild_flags.add("swing")
            if self._step_debounce("x_swing", ua_swing > EXTREME_UPPER_ARM_SWING_DEG, DEBOUNCE_EXTREME_DRIFT):
                if "swing" not in self.extreme_flags:
                    print(f"[FLOOR SKULL CRUSHER FAULT] Excess upper-arm swing: ua_rng={ua_swing:.1f}°", flush=True)
                self.extreme_flags.add("swing")

            if self.state == "LOWERING" and self.prev_elbow is not None and self.prev_wrist_y is not None:
                drop_spd = self.prev_elbow - elbow_angle
                wr_drop_spd = (wr.y - self.prev_wrist_y) / torso_len
                if self._step_debounce("m_drop", drop_spd > ADVISORY_ECCENTRIC_DROP_SPEED and wr_drop_spd > ADVISORY_WRIST_DROP_MIN, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (NO PING-PONG + CONTINUOUS TURNAROUNDS)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_at_top:
                self.unlock_frames += 1
                self.cnt["redrop"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "TOP", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Bend elbows, lower weight toward forehead."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and is_side_active and is_lying_horiz and elbows_above and (not sat_up):
                    self.locked_bent_anchor = max(self.locked_bent_anchor, elbow_angle)
                    if self._step_debounce("redrop", (self.locked_bent_anchor - elbow_angle) >= LOCKED_BENT_REDROP_DELTA and elbow_angle < LOWERING_START_ELBOW_ANGLE, DEBOUNCE_LOCKED_REDROP):
                        self.locked_bent_anchor = None
                        self._start_new_rep(elbow_angle, upper_arm_angle, el_abv, landmarks, seed_pre_rep=False)
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, elbow_angle)

        is_full_depth = confirmed_low_elbow <= FULL_DEPTH_MAX_ELBOW_ANGLE

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "TOP", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Bend elbows, lower weight slowly toward forehead!"

        elif self.state == "TOP":
            if (not is_side_active) or (not is_lying_horiz) or (not elbows_above) or sat_up:
                self.cnt["lower_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES or (sat_up and self.rest_exit_frames >= 2):
                    self.state, self.is_ready = "WAITING", False
                    self.setup_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Weights lowered. Lie flat with arms locked over chest to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                if self._step_debounce("lower_start", elbow_angle < LOWERING_START_ELBOW_ANGLE, DEBOUNCE_LOWER_START):
                    self._start_new_rep(elbow_angle, upper_arm_angle, el_abv, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Lower slowly toward forehead, keep elbows stacked..."

        elif self.state == "LOWERING" and not started_this_frame:
            if is_full_depth:
                self.full_depth_reached, self.state, self.cnt["rev"] = True, "BOTTOM", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full stretch! Extend straight back up."
            elif self._step_debounce("rev", (elbow_angle - self.min_elbow) > EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP):
                if self.min_elbow <= HALF_DEPTH_MAX_ELBOW_ANGLE:
                    self.half_depth_reached = True
                self.state, self.pressing_base_elbow = "PRESSING", self.min_elbow
                self.max_pressing_elbow = self.stall_peak_elbow = elbow_angle
                self.min_pressing_wr_y = wr.y
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Incomplete range! Extending back up early..."
                print(f"[FLOOR SKULL CRUSHER FAULT] Early reversal before depth: min_elbow={self.min_elbow:.1f}°", flush=True)

        elif self.state == "BOTTOM" and elbow_angle > PRESSING_START_ELBOW_ANGLE and (elbow_angle - self.min_elbow) >= PRESSING_MIN_RISE_DELTA:
            self.state, self.pressing_base_elbow = "PRESSING", self.min_elbow
            self.max_pressing_elbow = self.stall_peak_elbow = elbow_angle
            self.min_pressing_wr_y = wr.y
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Extend arms smoothly to full lockout..."

        elif self.state == "PRESSING":
            confirmed_high_elbow = min(elbow_angle, self.prev_elbow) if self.prev_elbow is not None else elbow_angle
            self.max_pressing_elbow = max(self.max_pressing_elbow, confirmed_high_elbow)
            self.min_pressing_wr_y = min(self.min_pressing_wr_y, wr.y)
            ascended_enough = (self.max_pressing_elbow - self.pressing_base_elbow) >= MIN_ASCENT_FOR_PARTIAL_REP

            if not self.full_depth_reached and not ascended_enough and is_full_depth:
                self.full_depth_reached, self.half_depth_reached, self.state = True, False, "BOTTOM"
                self.stall_frames = self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full stretch! Extend straight back up."
            else:
                clean_turn = self.max_pressing_elbow >= REP_COMPLETE_ELBOW_ANGLE and (self.max_pressing_elbow - elbow_angle) >= TURNAROUND_DROP_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                wr_drop = (wr.y - self.min_pressing_wr_y) / torso_len
                rebound_cond = (
                    ascended_enough and PARTIAL_TOP_REBOUND_MIN_ANGLE <= self.max_pressing_elbow < REP_COMPLETE_ELBOW_ANGLE
                    and (self.max_pressing_elbow - elbow_angle) > PARTIAL_TOP_REBOUND_DELTA
                    and (wr_drop >= PARTIAL_TOP_REBOUND_DROP_MIN or (self.max_pressing_elbow - elbow_angle) > PARTIAL_TOP_REBOUND_DELTA + 6.0)
                )
                if self._step_debounce("rebound", rebound_cond, DEBOUNCE_TOP_REBOUND):
                    self.full_lockout_top = False

                if ascended_enough and not is_arm_lockout and not clean_turn:
                    if elbow_angle >= self.stall_peak_elbow + PRESSING_STALL_PROGRESS_DEG:
                        self.stall_peak_elbow, self.stall_frames = elbow_angle, 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= PRESSING_STALL_FRAMES:
                            self.full_lockout_top = False
                else:
                    self.stall_frames, self.stall_peak_elbow = 0, elbow_angle

        if self.rep_started and not started_this_frame and self.state in ("LOWERING", "BOTTOM", "PRESSING"):
            self.active_rep_frames += 1
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("TOP", "LOWERING", "BOTTOM", "PRESSING"):
            self.prev_elbow, self.prev_wrist_y = elbow_angle, wr.y
        else:
            self.prev_elbow = self.prev_wrist_y = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_top = self._step_debounce("complete", self.rep_started and not started_this_frame and is_arm_lockout, DEBOUNCE_COMPLETE)
        turned_top = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_lockout_top) and self.cnt.get("rebound", 0) >= DEBOUNCE_TOP_REBOUND
        stalled = (not self.full_lockout_top) and self.stall_frames >= PRESSING_STALL_FRAMES

        if self.rep_started and not started_this_frame and self.state in ("PRESSING", "BOTTOM", "LOWERING") and (not sat_up) and (returned_top or turned_top or rebounded or stalled):
            if self.active_rep_frames < MIN_ACTIVE_REP_FRAMES:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                self.state = "TOP" if (is_side_active and is_lying_horiz and elbows_above) else "WAITING"
                if self.state == "WAITING":
                    self.is_ready = False
                    self.setup_frames = 0
                    self._clear_baselines()
                return self._result(self.state, 100 if self.state == "TOP" else 0, self.current_feedback, elbow_angle)

            if not self._is_real_attempt() and self.is_side_view and self.is_lying_supine and self.shoulders_stable and self.full_lockout_top:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                self.state = "TOP"
                return self._result("TOP", 100, self.current_feedback, elbow_angle)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_lying_supine:
                reason = "Bad rep: Stay lying flat on your back! Lock arms over chest to reset."
            elif not self.is_side_view:
                reason = "Bad rep: Lie sideways to camera! Return to start to reset."
            elif not self.shoulders_stable:
                reason = "Bad rep: Do not floor bench press! Keep elbows stacked above shoulders."
            elif not self.full_depth_reached and not self.full_lockout_top:
                reason = "Bad rep: Half rep and no full lockout! Lower deeper and lock out fully."
            elif not self.full_depth_reached:
                reason = (
                    "Bad rep: Half rep! Lower weight deeper toward forehead/floor."
                    if (self.min_elbow <= HALF_DEPTH_MAX_ELBOW_ANGLE or self.half_depth_reached)
                    else "Bad rep: Movement was too shallow! Bend elbows deeper."
                )
            elif not self.full_lockout_top:
                reason = "Bad rep: Extend all the way up to full arm lockout!"
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged elbow drift or poor triceps isolation.")

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            lost_setup = (not self.is_lying_supine) or (not self.is_side_view)
            ua_rng = self.max_uarm - self.min_uarm
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[FLOOR SKULL CRUSHER REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_elbow={self.min_elbow:.1f}°, uarm=[{self.min_uarm:.1f}°, {self.max_uarm:.1f}°] (rng={ua_rng:.1f}°), el_abv={self.min_el_abv:+.2f}",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great Floor Skull Crusher! Clean elbow isolation and full lockout.")
                print(
                    f"[FLOOR SKULL CRUSHER REP #{rep_num} -> GOOD REP] {ml_str} | min_elbow={self.min_elbow:.1f}°, "
                    f"uarm=[{self.min_uarm:.1f}°, {self.max_uarm:.1f}°] (rng={ua_rng:.1f}°), el_abv={self.min_el_abv:+.2f}",
                    flush=True,
                )

            # Never lock out continuous reps on form/ROM faults; only lock if setup lost or bent-arm stall
            self.pre_rep_buffer.clear()
            if lost_setup or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = elbow_angle if (stalled and not lost_setup) else None
                self._reset_rep_tracking()
            elif (turned_top or (reason is not None and rebounded)) and is_side_active and is_lying_horiz and elbows_above and (not sat_up):
                self._start_new_rep(elbow_angle, upper_arm_angle, el_abv, landmarks, seed_pre_rep=False)
                self.prev_elbow, self.prev_wrist_y = elbow_angle, wr.y
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "TOP", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "TOP" else int(60 + max(0.0, min(1.0, (REP_COMPLETE_ELBOW_ANGLE - elbow_angle) / 70.0)) * 40)
        if not self.is_lying_supine: score -= 40
        if not self.is_side_view: score -= 35
        if not self.shoulders_stable: score -= 35
        if not self.full_lockout_top: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.full_depth_reached and self.state == "PRESSING": score -= 30

        return self._result(self.state, max(0, score), self.current_feedback, elbow_angle, self.full_depth_reached)
