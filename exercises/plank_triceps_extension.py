import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Prone Forearm Plank, Elbows Under/Slightly Ahead of Shoulders + Settled)
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.42
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.54
SETUP_MAX_ELBOW_ANGLE = 118.0
SETUP_MIN_ELBOW_ANGLE = 55.0
SETUP_MAX_UPPER_ARM_TILT_DEG = 46.0
SETUP_MAX_FOREARM_SLOPE_RATIO = 0.34
SETUP_MIN_ELBOW_BELOW_SHOULDER = 0.08
SETUP_BODY_MIN_ANGLE = 148.0
SETUP_KNEE_MIN_ANGLE = 145.0
SETUP_MAX_SETTLE_VELOCITY = 0.055
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 4
MIN_VISIBILITY = 0.35
ARM_VISIBILITY = 0.35
FAR_ELBOW_VISIBILITY = 0.20
EAR_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 16
PRE_REP_FRAMES = 5

# 2. Identity Cheats & Scale-Invariant Form Diagnostics / Extreme Safety Nets
MIN_KNEE_STRAIGHT_ANGLE = 138.0
ADVISORY_SAG_BODY_ANGLE = 152.0
EXTREME_SAG_BODY_ANGLE = 140.0
ADVISORY_PIKE_BODY_ANGLE = 148.0
EXTREME_PIKE_BODY_ANGLE = 135.0
HIP_LINE_DEV_MARGIN = 0.05
ADVISORY_STAGGER_ELBOW_DEG = 34.0
EXTREME_STAGGER_ELBOW_DEG = 52.0
ADVISORY_ELBOW_Y_STAGGER = 0.24
EXTREME_ELBOW_Y_STAGGER = 0.38
ADVISORY_NECK_ANGLE = 105.0
ADVISORY_DROP_SPEED_MAX = 26.0
EXTREME_DROP_SPEED_MAX = 38.0
ADVISORY_SH_DROP_MIN = 0.06

# 3. Press-Up Lockout, Half-Rep, Continuous Turnaround & Forearm Return ROM Thresholds
PRESSING_START_ELBOW_ANGLE = 120.0
DEBOUNCE_PRESS_START = 2
MIN_VALID_REP_PEAK_ANGLE = 128.0
MIN_ATTEMPT_FRAMES = 6
HALF_REP_MIN_ELBOW_ANGLE = 128.0
FULL_LOCKOUT_MIN_ELBOW_ANGLE = 146.0
LOWERING_TRIGGER_DELTA = 10.0
REP_COMPLETE_ELBOW_ANGLE = 114.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_RISE_DELTA = 10.0
DEBOUNCE_TURNAROUND = 2
MIN_DESCENT_FOR_PARTIAL_REP = 16.0
PARTIAL_BOTTOM_REBOUND_MAX_ANGLE = 136.0
PARTIAL_BOTTOM_REBOUND_DELTA = 12.0
PARTIAL_BOTTOM_REBOUND_RISE_MIN = 0.05
DEBOUNCE_BOTTOM_REBOUND = 3
LOWERING_STALL_FRAMES = 26
LOWERING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_REPRESS_DELTA = 14.0
DEBOUNCE_LOCKED_REPRESS = 3

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 4
DEBOUNCE_KNEE_GROUND = 4
DEBOUNCE_DIAG = 4
DEBOUNCE_EXTREME = 4
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 4

ML_FAULT_CONFIDENCE_THRESHOLD = 0.70
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
PLANK_TRICEPS_MASKED_JOINTS = (3, 7, 11, 15, 19, 21, 22, 23, 24)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("sag", "Bad rep: AI flagged hips sagging! Brace core and squeeze glutes."),
    ("pike", "Bad rep: AI flagged hips piking up! Keep a straight plank line."),
    ("stagger", "Bad rep: AI flagged uneven press! Extend both elbows together."),
)
EXTREME_SAFETY = (
    ("sag", "Bad rep: Core collapsed (banana back)! Squeeze glutes and keep hips in line."),
    ("pike", "Bad rep: Hips piked way too high! Flatten back into a straight plank."),
    ("stagger", "Bad rep: Pressed one arm at a time! Extend both elbows simultaneously."),
    ("fast_drop", "Bad rep: Dropped too fast onto forearms! Lower under control."),
)
GOOD_REMINDERS = (
    ("sag", "Good rep! Reminder: Keep your glutes squeezed to prevent slight hip sag."),
    ("pike", "Good rep! Reminder: Keep hips slightly lower in line with shoulders."),
    ("stagger", "Good rep! Reminder: Press both forearms up evenly at the same time."),
    ("neck", "Good rep! Reminder: Keep your neck neutral in line with your spine."),
    ("fast_drop", "Good rep! Reminder: Lower forearms a little slower back to the floor."),
)


class PlankTricepsExtensionTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = self.locked_bent_anchor = None
        self.plank_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Set up in a forearm plank sideways to camera (elbows under shoulders)"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_plank_triceps_extension.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[PLANK TRICEPS ST-GCN] Loaded {model_path} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[PLANK TRICEPS ERROR] Failed to load {model_path}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[PLANK TRICEPS ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.prev_setup_sh = self.prev_setup_hip = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.lockout_reached = self.half_press_reached = False
        self.full_return_bottom = self.is_side_view = self.knees_off_floor = self.ml_ok = True
        self.max_elbow = self.low_base_elbow = self.max_low_sh_y = self.max_asym_deg = self.max_el_stagger = self.peak_abs_dev = 0.0
        self.peak_signed_dev = 0.0
        self.min_body = self.min_knee = self.min_low_elbow = self.stall_trough_elbow = 180.0
        self.stall_frames = 0
        self.prev_elbow = self.prev_sh_y = self.prev_knee = None
        self.mild_flags = set()
        self.extreme_flags = set()
        self.cnt = {}
        self.frame_buffer = []

    def _step_debounce(self, key, cond, limit):
        val = (self.cnt.get(key, 0) + 1) if cond else max(0, self.cnt.get(key, 0) - 1)
        self.cnt[key] = val
        return val >= limit

    def _is_real_attempt(self):
        if self.lockout_reached:
            return True
        return self.max_elbow >= MIN_VALID_REP_PEAK_ANGLE and len(self.frame_buffer) >= MIN_ATTEMPT_FRAMES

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
        # (prevents overlapping far-leg waggle while keeping both arms independent for staggered-press detection!)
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
        """Aspect-ratio-invariant 2D sagittal normalization (X/p90_torso_dx, Y/p90_arm_dy, Z=0, head-masked, mirror-invariant, clipped ±5.0) matching prepare_raw_video.py."""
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

        scale_x = max(float(np.percentile(np.abs(seq[:, 2, 0] - seq[:, 0, 0]), 90)), 0.05)
        floor_wr_y = np.maximum(seq[:, 6, 1], seq[:, 10, 1])
        scale_y = max(float(np.percentile(np.abs(floor_wr_y - seq[:, 2, 1]), 90)), 0.05)

        seq[:, PLANK_TRICEPS_MASKED_JOINTS, :] = 0.0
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
            n_any = float(np.mean(0.5 * (seq[:, 14, 1] + seq[:, 18, 1])))
            n_wry = float(np.max(np.maximum(seq[:, 6, 1], seq[:, 10, 1])))
            print(f"[PLANK TRICEPS ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f} | in_span={n_span:.2f}, in_anY={n_any:+.2f}, in_wrY={n_wry:+.2f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[PLANK TRICEPS ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_press(self, elbow_angle, body_angle, landmarks, seed_pre_rep=True):
        p_el, p_sy, p_kn = self.prev_elbow, self.prev_sh_y, self.prev_knee
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_elbow, self.prev_sh_y, self.prev_knee = p_el, p_sy, p_kn
        self.state, self.rep_started = "PRESSING_UP", True
        self.max_elbow = min(elbow_angle, p_el) if p_el is not None else elbow_angle
        self.min_body = body_angle
        self.min_knee = 180.0
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, el=0.0, body=0.0, depth=False):
        return {
            "exercise": "Plank Triceps Extension",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "elbow_angle": round(el, 1),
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
            landmarks[PL.LEFT_WRIST.value], landmarks[PL.LEFT_HIP.value],
            landmarks[PL.LEFT_KNEE.value], landmarks[PL.LEFT_ANKLE.value],
        )
        r_core = (
            landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_ELBOW.value],
            landmarks[PL.RIGHT_WRIST.value], landmarks[PL.RIGHT_HIP.value],
            landmarks[PL.RIGHT_KNEE.value], landmarks[PL.RIGHT_ANKLE.value],
        )
        l_sh, l_el, l_wr, l_hip, l_kn, l_an = l_core
        r_sh, r_el, r_wr, r_hip, r_kn, r_an = r_core
        l_vis_min = min(p.visibility for p in l_core)
        r_vis_min = min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: per-joint min visibility on sh/el/wr/hip/kn/an
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow = self.prev_sh_y = self.prev_knee = self.prev_setup_sh = self.prev_setup_hip = None
            self.cnt["press_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.lockout_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Finish lowering forearms to floor before stepping out of view!"
                    print(f"[PLANK TRICEPS REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | {ml_str} | max_elbow={self.max_elbow:.1f}°, min_body={self.min_body:.1f}°", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.plank_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = self.active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Show full side profile on the floor")

        self.out_of_view_frames = 0

        # Active side lock with continuity resets on side switch
        if not self.rep_started or self.active_side is None:
            new_side = "RIGHT" if sum(p.visibility for p in r_core) > sum(p.visibility for p in l_core) else "LEFT"
            if self.active_side is not None and new_side != self.active_side:
                self.prev_elbow = self.prev_sh_y = self.prev_knee = self.prev_setup_sh = self.prev_setup_hip = None
            self.active_side = new_side
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side = "LEFT"
            self.prev_elbow = self.prev_sh_y = self.prev_knee = self.prev_setup_sh = self.prev_setup_hip = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side = "RIGHT"
            self.prev_elbow = self.prev_sh_y = self.prev_knee = self.prev_setup_sh = self.prev_setup_hip = None

        ear, (sh, el, wr, hip, kn, an) = (r_ear, r_core) if self.active_side == "RIGHT" else (l_ear, l_core)

        # Sagittal joint angles + bilateral staggered-press asymmetry
        elbow_angle = calculate_angle(sh, el, wr)
        body_angle = calculate_angle(sh, hip, an)
        knee_angle = calculate_angle(hip, kn, an)
        neck_angle = calculate_angle(ear, sh, hip)
        ear_vis = ear.visibility >= EAR_VISIBILITY

        # Side-view occlusion-aware stagger check: uses far elbow down to vis>=0.20 (angle asym + vertical elbow-Y stagger!)
        both_elbows_vis = min(l_el.visibility, r_el.visibility) >= FAR_ELBOW_VISIBILITY
        both_arms_vis = min(l_el.visibility, l_wr.visibility, r_el.visibility, r_wr.visibility) >= ARM_VISIBILITY
        elbow_asym_deg = abs(calculate_angle(l_sh, l_el, l_wr) - calculate_angle(r_sh, r_el, r_wr)) if both_elbows_vis else 0.0
        arm_span_y = max(abs(max(l_wr.y, r_wr.y) - sh.y), 0.18)
        elbow_y_stagger = (abs(l_el.y - r_el.y) / arm_span_y) if both_elbows_vis else 0.0

        dx_torso, dy_torso = abs(sh.x - hip.x), abs(sh.y - hip.y)
        torso_len = max(math.hypot(dx_torso, dy_torso), 0.18)
        sh_span = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = sh_span < SETUP_MAX_SHOULDER_SPAN_RATIO
        is_side_active = sh_span < ACTIVE_MAX_SHOULDER_SPAN_RATIO

        # Horizontal prone forearm plank check + clean stood_up quit detection
        dx_body, dy_body = abs(sh.x - an.x), abs(sh.y - an.y)
        is_horiz = dx_body > dy_body * 0.90
        elbows_below = ((el.y - sh.y) / torso_len) >= SETUP_MIN_ELBOW_BELOW_SHOULDER
        stood_up = (dy_torso > dx_torso * 1.15) and ((an.y - hip.y) / torso_len > 0.35)

        upper_arm_tilt = math.degrees(math.atan2(abs(sh.x - el.x), max(abs(el.y - sh.y), 0.05)))
        elbows_under_sh = upper_arm_tilt <= SETUP_MAX_UPPER_ARM_TILT_DEG
        forearm_flat = (abs(el.y - wr.y) / torso_len) <= SETUP_MAX_FOREARM_SLOPE_RATIO
        is_forearm_bent = SETUP_MIN_ELBOW_ANGLE <= elbow_angle <= SETUP_MAX_ELBOW_ANGLE

        # True shoulder-to-ankle line deviation for sag vs. pike
        dx_sa = an.x - sh.x
        t_sa = max(0.0, min(1.0, (hip.x - sh.x) / dx_sa)) if abs(dx_sa) > 1e-4 else 0.5
        line_y = sh.y + t_sa * (an.y - sh.y)
        hip_dev = (hip.y - line_y) / torso_len  # >0 = sag down, <0 = pike up

        confirmed_high_elbow = min(elbow_angle, self.prev_elbow) if (self.rep_started and self.prev_elbow is not None) else elbow_angle
        confirmed_low_knee = max(knee_angle, self.prev_knee) if (self.rep_started and self.prev_knee is not None) else knee_angle

        kn_in = (0.0 <= kn.y <= 1.05) and (0.0 <= an.y <= 1.05)
        is_kneeling = (confirmed_low_knee < MIN_KNEE_STRAIGHT_ANGLE) or (kn_in and kn.y > max(hip.y, an.y) + 0.03)

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Prone Forearm Plank + Settled Velocity)
        # ---------------------------------------------------------
        is_forearms_returned = (elbow_angle <= REP_COMPLETE_ELBOW_ANGLE) and elbows_below
        is_forearm_plank = (
            is_side_setup and is_horiz and elbows_below and is_forearm_bent
            and elbows_under_sh and forearm_flat
            and body_angle >= SETUP_BODY_MIN_ANGLE and knee_angle >= SETUP_KNEE_MIN_ANGLE
            and (not is_kneeling) and (not stood_up)
        )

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

        if is_forearm_plank:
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
            elif not is_horiz or not elbows_below:
                fb = "Get down on the floor in a prone forearm plank"
            elif is_kneeling or knee_angle < SETUP_KNEE_MIN_ANGLE:
                fb = "Extend legs straight on your toes (lift knees off floor)"
            elif body_angle < SETUP_BODY_MIN_ANGLE:
                fb = "Brace core and glutes: keep body in a straight line"
            elif not is_forearm_bent or not forearm_flat:
                fb = "Start in a forearm plank: rest forearms and hands flat on floor"
            elif not elbows_under_sh:
                fb = "Place your elbows under or slightly ahead of your shoulders"
            else:
                fb = "Hold steady forearm plank to begin..."
            return self._result("WAITING", 0, fb, elbow_angle, body_angle)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("PRESSING_UP", "LOCKOUT_TOP", "LOWERING"):
            self.max_elbow = max(self.max_elbow, confirmed_high_elbow)
            self.min_body = min(self.min_body, body_angle)
            self.min_knee = min(self.min_knee, confirmed_low_knee)
            self.max_asym_deg = max(self.max_asym_deg, elbow_asym_deg)
            self.max_el_stagger = max(self.max_el_stagger, elbow_y_stagger)
            if abs(hip_dev) > self.peak_abs_dev:
                self.peak_abs_dev = abs(hip_dev)
                self.peak_signed_dev = hip_dev

            # Clean abort when user stands up to walk to laptop and press 'q' (0 phantom Bad Reps!)
            if self._step_debounce("stand_abort", stood_up, 4):
                self.state, self.is_ready = "WAITING", False
                self.plank_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = None
                self._clear_baselines()
                self._reset_rep_tracking()
                self.current_feedback = "Stepped out of plank. Hold forearm plank sideways to resume."
                return self._result("WAITING", 0, self.current_feedback, elbow_angle, body_angle)

            if self._step_debounce("profile", not is_side_active, DEBOUNCE_PROFILE):
                if self.is_side_view:
                    print(f"[PLANK TRICEPS FAULT] Lost side view: span={sh_span:.2f}", flush=True)
                self.is_side_view = False

            if self._step_debounce("knee_gnd", is_kneeling, DEBOUNCE_KNEE_GROUND):
                if self.knees_off_floor:
                    print(f"[PLANK TRICEPS FAULT] Knees dropped to floor: knee={confirmed_low_knee:.1f}°", flush=True)
                self.knees_off_floor = False

            if self._step_debounce("m_sag", hip_dev > HIP_LINE_DEV_MARGIN and body_angle < ADVISORY_SAG_BODY_ANGLE, DEBOUNCE_DIAG):
                self.mild_flags.add("sag")
            if self._step_debounce("x_sag", hip_dev > HIP_LINE_DEV_MARGIN and body_angle < EXTREME_SAG_BODY_ANGLE, DEBOUNCE_EXTREME):
                if "sag" not in self.extreme_flags:
                    print(f"[PLANK TRICEPS FAULT] Core sagging: body={body_angle:.1f}°, dev={hip_dev:+.2f}", flush=True)
                self.extreme_flags.add("sag")

            if self._step_debounce("m_pike", hip_dev < -HIP_LINE_DEV_MARGIN and body_angle < ADVISORY_PIKE_BODY_ANGLE, DEBOUNCE_DIAG):
                self.mild_flags.add("pike")
            if self._step_debounce("x_pike", hip_dev < -HIP_LINE_DEV_MARGIN and body_angle < EXTREME_PIKE_BODY_ANGLE, DEBOUNCE_EXTREME):
                if "pike" not in self.extreme_flags:
                    print(f"[PLANK TRICEPS FAULT] Hip piking: body={body_angle:.1f}°, dev={hip_dev:+.2f}", flush=True)
                self.extreme_flags.add("pike")

            m_stag_cond = (both_arms_vis and elbow_asym_deg > ADVISORY_STAGGER_ELBOW_DEG) or (both_elbows_vis and elbow_y_stagger > ADVISORY_ELBOW_Y_STAGGER)
            x_stag_cond = (both_arms_vis and elbow_asym_deg > EXTREME_STAGGER_ELBOW_DEG) or (both_elbows_vis and elbow_y_stagger > EXTREME_ELBOW_Y_STAGGER)
            if self._step_debounce("m_stagger", m_stag_cond, DEBOUNCE_DIAG):
                self.mild_flags.add("stagger")
            if self._step_debounce("x_stagger", x_stag_cond, DEBOUNCE_EXTREME):
                if "stagger" not in self.extreme_flags:
                    print(f"[PLANK TRICEPS FAULT] Staggered one-arm press: asym={elbow_asym_deg:.1f}°, el_y_diff={elbow_y_stagger:.2f}", flush=True)
                self.extreme_flags.add("stagger")

            if self._step_debounce("m_neck", ear_vis and neck_angle < ADVISORY_NECK_ANGLE, DEBOUNCE_DIAG):
                self.mild_flags.add("neck")

            if self.state == "LOWERING" and self.prev_elbow is not None and self.prev_sh_y is not None:
                drop_spd = self.prev_elbow - elbow_angle
                sh_drop = (sh.y - self.prev_sh_y) / torso_len
                if self._step_debounce("m_drop", drop_spd > ADVISORY_DROP_SPEED_MAX and sh_drop > ADVISORY_SH_DROP_MIN, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")
                if self._step_debounce("x_drop", drop_spd > EXTREME_DROP_SPEED_MAX and sh_drop > ADVISORY_SH_DROP_MIN, DEBOUNCE_DROP):
                    if "fast_drop" not in self.extreme_flags:
                        print(f"[PLANK TRICEPS FAULT] Dropped too fast onto forearms: spd={drop_spd:.1f}°/f", flush=True)
                    self.extreme_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (NO PING-PONG + CONTINUOUS TURNAROUNDS)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_forearm_plank:
                self.unlock_frames += 1
                self.cnt["repress"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "FOREARM_PLANK", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Drive through palms to extend elbows."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and is_side_active and is_horiz and elbows_below and (not stood_up):
                    self.locked_bent_anchor = min(self.locked_bent_anchor, elbow_angle)
                    if self._step_debounce("repress", (elbow_angle - self.locked_bent_anchor) >= LOCKED_BENT_REPRESS_DELTA and elbow_angle > PRESSING_START_ELBOW_ANGLE, DEBOUNCE_LOCKED_REPRESS):
                        self.locked_bent_anchor = None
                        self._start_new_press(elbow_angle, body_angle, landmarks, seed_pre_rep=False)
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, elbow_angle, body_angle)

        is_full_lockout = confirmed_high_elbow >= FULL_LOCKOUT_MIN_ELBOW_ANGLE

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "FOREARM_PLANK", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Drive through your palms and extend elbows until arms are straight!"

        elif self.state == "FOREARM_PLANK":
            if not is_side_active or not is_horiz or not elbows_below or stood_up:
                self.cnt["press_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES or (stood_up and self.rest_exit_frames >= 4):
                    self.state, self.is_ready = "WAITING", False
                    self.plank_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Stepped out of plank. Hold forearm plank sideways to resume."
            else:
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                # Allow starting press even if user dropped knees right before pressing (catches kneeling cheats!)
                if self._step_debounce("press_start", elbow_angle > PRESSING_START_ELBOW_ANGLE, DEBOUNCE_PRESS_START):
                    self.rest_exit_frames = 0
                    self._start_new_press(elbow_angle, body_angle, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Press up! Extend both elbows together and keep core tight..."
                elif is_kneeling:
                    self.rest_exit_frames += 1
                    if self.rest_exit_frames >= REST_EXIT_FRAMES:
                        self.state, self.is_ready = "WAITING", False
                        self.plank_frames = self.rest_exit_frames = 0
                        self._clear_baselines()
                        self._reset_rep_tracking()
                        self.current_feedback = "Stepped out of plank. Hold forearm plank sideways to resume."
                else:
                    self.rest_exit_frames = 0

        elif self.state == "PRESSING_UP" and not started_this_frame:
            if is_full_lockout:
                self.lockout_reached, self.state, self.cnt["rev"] = True, "LOCKOUT_TOP", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full lockout! Slowly lower forearms back to the floor."
            elif self._step_debounce("rev", (self.max_elbow - elbow_angle) > LOWERING_TRIGGER_DELTA, DEBOUNCE_HALF_REP):
                if self.max_elbow >= HALF_REP_MIN_ELBOW_ANGLE:
                    self.half_press_reached = True
                self.state, self.low_base_elbow = "LOWERING", self.max_elbow
                self.min_low_elbow = self.stall_trough_elbow = elbow_angle
                self.max_low_sh_y = sh.y
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Incomplete lockout! Lowering early..."
                print(f"[PLANK TRICEPS FAULT] Early lowering before lockout: max_elbow={self.max_elbow:.1f}° (required={FULL_LOCKOUT_MIN_ELBOW_ANGLE}°)", flush=True)

        elif self.state == "LOCKOUT_TOP" and (self.max_elbow - elbow_angle) > LOWERING_TRIGGER_DELTA:
            self.state, self.low_base_elbow = "LOWERING", self.max_elbow
            self.min_low_elbow = self.stall_trough_elbow = elbow_angle
            self.max_low_sh_y = sh.y
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower forearms slowly to floor without sagging hips..."

        elif self.state == "LOWERING":
            confirmed_low_elbow = max(elbow_angle, self.prev_elbow) if self.prev_elbow is not None else elbow_angle
            self.min_low_elbow = min(self.min_low_elbow, confirmed_low_elbow)
            self.max_low_sh_y = max(self.max_low_sh_y, sh.y)
            lowered_enough = (self.low_base_elbow - self.min_low_elbow) >= MIN_DESCENT_FOR_PARTIAL_REP

            if not self.lockout_reached and not lowered_enough and is_full_lockout:
                self.lockout_reached, self.half_press_reached, self.state = True, False, "LOCKOUT_TOP"
                self.stall_frames = self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full lockout! Slowly lower forearms back to the floor."
            else:
                clean_turn = self.min_low_elbow <= REP_COMPLETE_ELBOW_ANGLE and (elbow_angle - self.min_low_elbow) >= TURNAROUND_RISE_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                sh_rise = (self.max_low_sh_y - sh.y) / torso_len
                rebound_cond = (
                    lowered_enough and REP_COMPLETE_ELBOW_ANGLE < self.min_low_elbow <= PARTIAL_BOTTOM_REBOUND_MAX_ANGLE
                    and (elbow_angle - self.min_low_elbow) > PARTIAL_BOTTOM_REBOUND_DELTA
                    and (sh_rise >= PARTIAL_BOTTOM_REBOUND_RISE_MIN or (elbow_angle - self.min_low_elbow) > PARTIAL_BOTTOM_REBOUND_DELTA + 6.0)
                )
                if self._step_debounce("rebound", rebound_cond, DEBOUNCE_BOTTOM_REBOUND):
                    self.full_return_bottom = False

                if lowered_enough and not is_forearms_returned and not clean_turn:
                    if elbow_angle <= self.stall_trough_elbow - LOWERING_STALL_PROGRESS_DEG:
                        self.stall_trough_elbow, self.stall_frames = elbow_angle, 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= LOWERING_STALL_FRAMES:
                            self.full_return_bottom = False
                else:
                    self.stall_frames, self.stall_trough_elbow = 0, elbow_angle

        if self.rep_started and not started_this_frame and self.state in ("PRESSING_UP", "LOCKOUT_TOP", "LOWERING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("FOREARM_PLANK", "PRESSING_UP", "LOCKOUT_TOP", "LOWERING"):
            self.prev_elbow, self.prev_sh_y, self.prev_knee = elbow_angle, sh.y, knee_angle
        else:
            self.prev_elbow = self.prev_sh_y = self.prev_knee = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_floor = self._step_debounce("complete", self.rep_started and not started_this_frame and is_forearms_returned, DEBOUNCE_COMPLETE)
        turned_floor = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_return_bottom) and self.cnt.get("rebound", 0) >= DEBOUNCE_BOTTOM_REBOUND
        stalled = (not self.full_return_bottom) and self.stall_frames >= LOWERING_STALL_FRAMES

        if self.rep_started and not started_this_frame and self.state in ("LOWERING", "LOCKOUT_TOP", "PRESSING_UP") and (returned_floor or turned_floor or rebounded or stalled):
            if not self._is_real_attempt() and self.knees_off_floor and self.is_side_view and self.full_return_bottom:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                self.state = "FOREARM_PLANK"
                return self._result("FOREARM_PLANK", 100, self.current_feedback, elbow_angle, body_angle)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Stay sideways to camera! Hold forearm plank to reset."
            elif not self.knees_off_floor:
                reason = "Bad rep: Knees touched floor! Stay on your toes in a full plank."
            elif not self.lockout_reached and not self.full_return_bottom:
                reason = "Bad rep: Half press and did not lower forearms to floor! Use full range."
            elif not self.lockout_reached:
                reason = (
                    "Bad rep: Half rep! Extend elbows until arms are fully straight."
                    if (self.max_elbow >= HALF_REP_MIN_ELBOW_ANGLE or self.half_press_reached)
                    else "Bad rep: Press was too shallow! Extend arms fully to lockout."
                )
            elif not self.full_return_bottom:
                reason = "Bad rep: Lower your forearms all the way back onto the floor!"
            elif "sag" in self.extreme_flags:
                reason = "Bad rep: Core collapsed (banana back)! Squeeze glutes and keep hips in line."
            elif "pike" in self.extreme_flags:
                reason = "Bad rep: Hips piked way too high! Flatten back into a straight plank."
            elif "stagger" in self.extreme_flags:
                reason = "Bad rep: Pressed one arm at a time! Extend both elbows simultaneously."
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged broken plank or triceps press mechanics.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            lost_setup = (not self.is_side_view) or (not self.knees_off_floor)
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[PLANK TRICEPS REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"max_elbow={self.max_elbow:.1f}°, min_low={self.min_low_elbow:.1f}°, min_body={self.min_body:.1f}°, min_knee={self.min_knee:.1f}°, dev={self.peak_signed_dev:+.2f}, asym={self.max_asym_deg:.1f}°",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great Plank Triceps Extension! Solid lockout and core control.")
                print(
                    f"[PLANK TRICEPS REP #{rep_num} -> GOOD REP] {ml_str} | max_elbow={self.max_elbow:.1f}°, "
                    f"min_body={self.min_body:.1f}°, min_knee={self.min_knee:.1f}°, dev={self.peak_signed_dev:+.2f}, asym={self.max_asym_deg:.1f}°",
                    flush=True,
                )

            # Never lock out continuous presses on form/ROM faults; only lock if setup lost or bent-arm stall
            self.pre_rep_buffer.clear()
            if lost_setup or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = elbow_angle if (stalled and not lost_setup) else None
                self._reset_rep_tracking()
            elif (turned_floor or (reason is not None and rebounded)) and is_side_active and is_horiz and elbows_below and (not is_kneeling) and (not stood_up):
                self._start_new_press(elbow_angle, body_angle, landmarks, seed_pre_rep=False)
                self.prev_elbow, self.prev_sh_y, self.prev_knee = elbow_angle, sh.y, knee_angle
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "FOREARM_PLANK", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "FOREARM_PLANK" else int(60 + max(0.0, min(1.0, (elbow_angle - REP_COMPLETE_ELBOW_ANGLE) / 40.0)) * 40)
        if not self.is_side_view: score -= 35
        if not self.knees_off_floor: score -= 40
        if not self.full_return_bottom: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.lockout_reached and self.state == "LOWERING": score -= 25

        return self._result(self.state, max(0, score), self.current_feedback, elbow_angle, body_angle, self.lockout_reached)
