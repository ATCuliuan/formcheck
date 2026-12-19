import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Prone High Plank on Dumbbells, Side View + Settled)
SETUP_PLANK_ELBOW_MIN_ANGLE = 146.0
SETUP_PLANK_BODY_MIN_ANGLE = 148.0
SETUP_KNEE_EXT_MIN_ANGLE = 145.0
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.42
SETUP_MAX_HIP_SPAN_RATIO = 0.38
MAX_CAMERA_POV_LOSS_RATIO = 0.56
SETUP_MAX_ARM_VERTICAL_TILT_DEG = 38.0
SETUP_MAX_SETTLE_VELOCITY = 0.055
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 4
MIN_VISIBILITY = 0.35
ARM_VISIBILITY = 0.35
FAR_ELBOW_VISIBILITY = 0.25
EAR_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 16
PRE_REP_FRAMES = 5

# 2. Identity Cheats & Scale-Invariant Form Diagnostics / Extreme Safety Nets
MIN_KNEE_OFF_FLOOR_ANGLE = 138.0
MIN_SUPPORT_ARM_ANGLE = 134.0
ADVISORY_HIP_TWIST_DELTA = 0.20
ADVISORY_SHOULDER_TWIST_DELTA = 0.24
ADVISORY_BODY_TWIST_SPAN_RATIO = 0.38
EXTREME_HIP_TWIST_RATIO = 0.40
EXTREME_HIP_TWIST_DELTA = 0.30
EXTREME_BODY_TWIST_SPAN_RATIO = 0.50
ADVISORY_SAG_BODY_ANGLE = 152.0
EXTREME_SAG_BODY_ANGLE = 140.0
ADVISORY_PIKE_BODY_ANGLE = 148.0
EXTREME_PIKE_BODY_ANGLE = 135.0
HIP_LINE_DEV_MARGIN = 0.05
ADVISORY_DROP_SPEED_MAX = 26.0
EXTREME_DROP_SPEED_MAX = 38.0
ADVISORY_WRIST_DROP_MIN = 0.06

# 3. Pull Depth, Half-Rep, Continuous Turnaround & Floor Return Lockout Thresholds
PULLING_START_ELBOW_ANGLE = 138.0
DEBOUNCE_PULL_START = 2
MIN_VALID_REP_FLEXION_ANGLE = 130.0
MIN_ATTEMPT_FRAMES = 6
FULL_ROW_MAX_ELBOW_ANGLE = 96.0
FAR_FULL_ROW_MAX_ELBOW_ANGLE = 104.0
MIN_WRIST_LIFT_RATIO = 0.20
MIN_FAR_ELBOW_LIFT_RATIO = 0.24
PUSHUP_SH_DROP_RATIO = 0.16
HALF_ROW_MAX_ELBOW_ANGLE = 122.0
LOWERING_START_ELBOW_ANGLE = 104.0
LOWERING_MIN_RISE_DELTA = 8.0
EARLY_REVERSAL_DELTA = 10.0
REP_COMPLETE_ELBOW_ANGLE = 146.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_DROP_DELTA = 10.0
DEBOUNCE_TURNAROUND = 2
MIN_DESCENT_FOR_PARTIAL_REP = 20.0
PARTIAL_BOTTOM_REBOUND_MIN_ANGLE = 110.0
PARTIAL_BOTTOM_REBOUND_DELTA = 12.0
PARTIAL_BOTTOM_REBOUND_RISE_MIN = 0.05
DEBOUNCE_BOTTOM_REBOUND = 3
LOWERING_STALL_FRAMES = 26
LOWERING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_REPULL_DELTA = 14.0
DEBOUNCE_LOCKED_REPULL = 3

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 4
DEBOUNCE_KNEE_FLOOR = 4
DEBOUNCE_ELBOW_PLANK = 3
DEBOUNCE_SUPPORT = 4
DEBOUNCE_DIAG = 4
DEBOUNCE_EXTREME = 4
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 4

ML_FAULT_CONFIDENCE_THRESHOLD = 0.70
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
RENEGADE_ROW_MASKED_JOINTS = (3, 7, 11, 15, 19, 21, 22, 23, 24)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("twist", "Bad rep: AI flagged body twisting! Keep shoulders and hips squared to the floor."),
    ("sag", "Bad rep: AI flagged hips sagging! Brace core and squeeze glutes."),
    ("pike", "Bad rep: AI flagged hips piking up! Keep a straight plank line."),
)
EXTREME_SAFETY = (
    ("twist", "Bad rep: Severe body twist! Keep shoulders and hips squared to the floor."),
    ("sag", "Bad rep: Core collapsed (banana back)! Squeeze glutes and lift hips into plank."),
    ("pike", "Bad rep: Hips piked way too high! Keep a straight line from head to heels."),
    ("fast_drop", "Bad rep: Slammed dumbbell back to floor! Lower under control."),
)
GOOD_REMINDERS = (
    ("twist", "Good rep! Reminder: Brace your abs to reduce hip/torso rotation."),
    ("sag", "Good rep! Reminder: Squeeze your glutes to prevent slight hip sag."),
    ("pike", "Good rep! Reminder: Keep hips slightly lower in line with shoulders."),
    ("fast_drop", "Good rep! Reminder: Lower the dumbbell a little slower with control."),
)


def _ema(prev, val, alpha=0.10):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class RenegadeRowTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_profile_side = self.locked_rowing_side = self.locked_bent_anchor = None
        self.plank_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Get in a prone (face-down) high plank sideways to camera"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_renegade_row.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[RENEGADE ROW ST-GCN] Loaded {model_path} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[RENEGADE ROW ERROR] Failed to load {model_path}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[RENEGADE ROW ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.baseline_floor_wrist_y = self.baseline_plank_elbow_y = self.baseline_plank_sh_y = None
        self.baseline_hip_dy = self.baseline_sh_dy = None
        self.prev_setup_sh = self.prev_setup_hip = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.depth_reached = self.was_half_rep = False
        self.full_return_bottom = self.is_side_view = self.is_prone_plank = True
        self.knees_off_ground = self.no_elbow_plank = self.support_arm_locked = self.ml_ok = True
        self.locked_rowing_side = None
        self.min_row_elbow = self.min_body = self.low_base_elbow = 180.0
        self.max_wrist_lift = self.max_elbow_lift = self.max_twist_span = self.max_low_elbow = self.max_low_wrist_y = self.stall_peak_elbow = 0.0
        self.stall_frames = 0
        self.prev_row_elbow = self.prev_row_wrist_y = self.prev_knee = self.prev_sup_elbow = None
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
        return self.min_row_elbow <= MIN_VALID_REP_FLEXION_ANGLE and len(self.frame_buffer) >= MIN_ATTEMPT_FRAMES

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
        # (prevents overlapping far-leg waggle while keeping BOTH arms AND BOTH hips independent for unilateral row & twist!)
        near_is_right = (self.active_profile_side == "RIGHT") if self.active_profile_side is not None else (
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

        seq[:, RENEGADE_ROW_MASKED_JOINTS, :] = 0.0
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
            n_htw = float(np.percentile(np.abs(seq[:, 12, 1] - seq[:, 16, 1]), 90))
            n_any = float(np.mean(0.5 * (seq[:, 14, 1] + seq[:, 18, 1])))
            n_wry = float(np.max(np.maximum(seq[:, 6, 1], seq[:, 10, 1])))
            print(f"[RENEGADE ROW ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f} | in_span={n_span:.2f}, in_htw={n_htw:.2f}, in_anY={n_any:+.2f}, in_wrY={n_wry:+.2f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[RENEGADE ROW ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_row(self, row_with_left, elbow_angle, body_angle, wrist_lift, elbow_lift, landmarks, seed_pre_rep=True):
        p_el, p_wy, p_kn, p_se = self.prev_row_elbow, self.prev_row_wrist_y, self.prev_knee, self.prev_sup_elbow
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_row_elbow, self.prev_row_wrist_y, self.prev_knee, self.prev_sup_elbow = p_el, p_wy, p_kn, p_se
        self.state, self.rep_started = "PULLING", True
        self.locked_rowing_side = "LEFT" if row_with_left else "RIGHT"
        self.min_row_elbow = max(elbow_angle, p_el) if p_el is not None else elbow_angle
        self.min_body = body_angle
        self.max_wrist_lift = wrist_lift
        self.max_elbow_lift = elbow_lift
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, row_el=0.0, body=0.0, depth=False):
        return {
            "exercise": "Renegade Row",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "row_elbow_angle": round(row_el, 1),
            "body_angle": round(body, 1),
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
            landmarks[PL.LEFT_KNEE.value], landmarks[PL.LEFT_ANKLE.value],
        )
        r_core = (
            landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_ELBOW.value],
            landmarks[PL.RIGHT_WRIST.value], landmarks[PL.RIGHT_HIP.value],
            landmarks[PL.RIGHT_KNEE.value], landmarks[PL.RIGHT_ANKLE.value],
        )
        l_sh, l_el, l_wr, l_hip, l_kn, l_an = l_core
        r_sh, r_el, r_wr, r_hip, r_kn, r_an = r_core
        l_vis_min = min(l_sh.visibility, l_el.visibility, l_hip.visibility, l_kn.visibility, l_an.visibility)
        r_vis_min = min(r_sh.visibility, r_el.visibility, r_hip.visibility, r_kn.visibility, r_an.visibility)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: per-joint min visibility on sh/el/hip/kn/an
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_row_elbow = self.prev_row_wrist_y = self.prev_knee = self.prev_sup_elbow = self.prev_setup_sh = self.prev_setup_hip = None
            self.cnt["pull_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.depth_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Return dumbbell to the floor before stepping out of view!"
                    print(f"[RENEGADE ROW REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | {ml_str} | min_elbow={self.min_row_elbow:.1f}°, wrist_lift={self.max_wrist_lift:.2f}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.plank_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = self.active_profile_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Show full side profile in prone high plank")

        self.out_of_view_frames = 0

        # Active profile-side lock with continuity resets on side switch
        if not self.rep_started or self.active_profile_side is None:
            new_side = "RIGHT" if sum(p.visibility for p in r_core) > sum(p.visibility for p in l_core) else "LEFT"
            if self.active_profile_side is not None and new_side != self.active_profile_side:
                self.prev_knee = self.prev_setup_sh = self.prev_setup_hip = None
            self.active_profile_side = new_side
        elif self.active_profile_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_profile_side = "LEFT"
            self.prev_knee = self.prev_setup_sh = self.prev_setup_hip = None
        elif self.active_profile_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_profile_side = "RIGHT"
            self.prev_knee = self.prev_setup_sh = self.prev_setup_hip = None

        ear, (sh, el, wr, hip, kn, an) = (r_ear, r_core) if self.active_profile_side == "RIGHT" else (l_ear, l_core)

        # Alternating-row occlusion-aware bilateral arm selection:
        # Near arm requires full elbow+wrist visibility; far arm behind torso stays trackable as soon as its elbow peeks out (>=0.25)!
        l_is_far = self.active_profile_side == "RIGHT"
        r_is_far = not l_is_far
        l_arm_valid = l_el.visibility >= (FAR_ELBOW_VISIBILITY if l_is_far else ARM_VISIBILITY) and (l_wr.visibility >= ARM_VISIBILITY or l_is_far)
        r_arm_valid = r_el.visibility >= (FAR_ELBOW_VISIBILITY if r_is_far else ARM_VISIBILITY) and (r_wr.visibility >= ARM_VISIBILITY or r_is_far)
        l_el_ang = calculate_angle(l_sh, l_el, l_wr) if l_arm_valid else 168.0
        r_el_ang = calculate_angle(r_sh, r_el, r_wr) if r_arm_valid else 168.0
        both_arms_vis = l_arm_valid and r_arm_valid

        # Compare elbow height rise too so an occluded far-arm pull (elbow poking above back while near arm stays locked straight) is always picked!
        ref_el_y = self.baseline_plank_elbow_y if self.baseline_plank_elbow_y is not None else max(l_el.y, r_el.y)
        l_el_rise = max(0.0, ref_el_y - l_el.y) if l_arm_valid else 0.0
        r_el_rise = max(0.0, ref_el_y - r_el.y) if r_arm_valid else 0.0

        if self.rep_started and self.locked_rowing_side is not None:
            row_left = self.locked_rowing_side == "LEFT"
        elif both_arms_vis:
            l_pull_score = (180.0 - l_el_ang) + 220.0 * l_el_rise
            r_pull_score = (180.0 - r_el_ang) + 220.0 * r_el_rise
            row_left = l_pull_score > r_pull_score
        else:
            row_left = l_arm_valid and (not r_arm_valid)

        is_far_arm_row = (row_left and l_is_far) or ((not row_left) and r_is_far)
        if row_left:
            row_el_ang, row_el, row_wr, row_sh = l_el_ang, l_el, l_wr, l_sh
            sup_el_ang, sup_el, sup_wr, sup_sh = (r_el_ang, r_el, r_wr, r_sh) if r_arm_valid else (168.0, el, wr, sh)
        else:
            row_el_ang, row_el, row_wr, row_sh = r_el_ang, r_el, r_wr, r_sh
            sup_el_ang, sup_el, sup_wr, sup_sh = (l_el_ang, l_el, l_wr, l_sh) if l_arm_valid else (168.0, el, wr, sh)

        # Core plank & unilateral row kinematics
        body_angle = calculate_angle(sh, hip, an)
        knee_angle = calculate_angle(hip, kn, an)
        dx_torso, dy_torso = abs(sh.x - hip.x), abs(sh.y - hip.y)
        torso_len = max(math.hypot(dx_torso, dy_torso), 0.18)

        sh_span = abs(l_sh.x - r_sh.x) / torso_len
        hip_span = abs(l_hip.x - r_hip.x) / torso_len
        max_span = max(sh_span, hip_span)
        is_flat_setup = sh_span < SETUP_MAX_SHOULDER_SPAN_RATIO and hip_span < SETUP_MAX_HIP_SPAN_RATIO
        is_side_pov = sh_span < MAX_CAMERA_POV_LOSS_RATIO

        # Prone (face-down) high plank check + clean stood_up quit detection
        dx_body, dy_body = abs(sh.x - an.x), abs(sh.y - an.y)
        is_horiz = dx_body > dy_body * 1.10
        hands_below = ((sup_wr.y - sup_sh.y) / torso_len) > 0.22
        an_in = 0.0 <= an.y <= 1.05
        kn_in = 0.0 <= kn.y <= 1.05
        feet_low = (an.y > sh.y - 0.05) if an_in else True
        face_vis = ear.visibility >= EAR_VISIBILITY and nose.visibility >= EAR_VISIBILITY
        face_down = (nose.y >= ear.y - 0.05) if face_vis else True
        is_prone = is_horiz and hands_below and feet_low and face_down
        stood_up = (dy_torso > dx_torso * 1.15) and ((an.y - hip.y) / torso_len > 0.35)

        sup_tilt = math.degrees(math.atan2(abs(sup_sh.x - sup_wr.x), max(abs(sup_wr.y - sup_sh.y), 0.05)))
        hand_under_sh = sup_tilt <= SETUP_MAX_ARM_VERTICAL_TILT_DEG

        # True shoulder-to-ankle line deviation for sag vs. pike
        dx_sa = an.x - sh.x
        t_sa = max(0.0, min(1.0, (hip.x - sh.x) / dx_sa)) if abs(dx_sa) > 1e-4 else 0.5
        line_y = sh.y + t_sa * (an.y - sh.y)
        hip_dev = (hip.y - line_y) / torso_len  # >0 = sag down, <0 = pike up

        floor_y = self.baseline_floor_wrist_y if self.baseline_floor_wrist_y is not None else max(l_wr.y, r_wr.y)
        plank_el_y = self.baseline_plank_elbow_y if self.baseline_plank_elbow_y is not None else max(l_el.y, r_el.y)
        arm_len = max(abs(floor_y - row_sh.y), 0.20)
        wrist_lift = max(0.0, (floor_y - row_wr.y) / arm_len)
        elbow_lift = max(0.0, (plank_el_y - row_el.y) / arm_len)
        sh_drop_from_plank = ((sh.y - self.baseline_plank_sh_y) / torso_len) if self.baseline_plank_sh_y is not None else 0.0

        confirmed_low_elbow = max(row_el_ang, self.prev_row_elbow) if (self.rep_started and self.prev_row_elbow is not None) else row_el_ang
        confirmed_low_knee = max(knee_angle, self.prev_knee) if (self.rep_started and self.prev_knee is not None) else knee_angle
        confirmed_sup_elbow = max(sup_el_ang, self.prev_sup_elbow) if (self.rep_started and self.prev_sup_elbow is not None) else sup_el_ang

        is_kneeling = (confirmed_low_knee < MIN_KNEE_OFF_FLOOR_ANGLE) or (kn_in and an_in and kn.y > max(hip.y, an.y) + 0.03)
        is_on_elbows = (
            (sup_el.y >= sup_wr.y - 0.025 and confirmed_sup_elbow < 125.0)
            or (row_el.y >= row_wr.y - 0.025 and confirmed_low_elbow < 125.0 and wrist_lift < 0.10)
        )

        # Camera-perspective & aspect-ratio-invariant anti-rotation twist diagnostics:
        # Normalizes vertical Y differences by vertical arm_len and subtracts settled plank baselines!
        hip_dy_signed = (l_hip.y - r_hip.y) / arm_len
        sh_dy_signed = (l_sh.y - r_sh.y) / arm_len
        hip_twist = abs(hip_dy_signed)
        hip_twist_delta = abs(hip_dy_signed - self.baseline_hip_dy) if self.baseline_hip_dy is not None else hip_twist
        sh_twist_delta = abs(sh_dy_signed - self.baseline_sh_dy) if self.baseline_sh_dy is not None else abs(sh_dy_signed)
        is_mild_twist = hip_twist_delta > ADVISORY_HIP_TWIST_DELTA or sh_twist_delta > ADVISORY_SHOULDER_TWIST_DELTA or max_span > ADVISORY_BODY_TWIST_SPAN_RATIO
        is_ext_twist = hip_twist > EXTREME_HIP_TWIST_RATIO or hip_twist_delta > EXTREME_HIP_TWIST_DELTA or max_span > EXTREME_BODY_TWIST_SPAN_RATIO

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Prone High Plank on Dumbbells + Settled)
        # ---------------------------------------------------------
        is_arm_lockout = row_el_ang >= REP_COMPLETE_ELBOW_ANGLE
        is_plank = (
            is_flat_setup and is_prone and hand_under_sh
            and row_el_ang >= SETUP_PLANK_ELBOW_MIN_ANGLE and sup_el_ang >= SETUP_PLANK_ELBOW_MIN_ANGLE
            and body_angle >= SETUP_PLANK_BODY_MIN_ANGLE and knee_angle >= SETUP_KNEE_EXT_MIN_ANGLE
            and (not is_kneeling) and (not is_on_elbows) and (hip_twist <= EXTREME_HIP_TWIST_RATIO) and (not stood_up)
        )

        if self.prev_setup_side != self.active_profile_side:
            self.prev_setup_sh = self.prev_setup_hip = None
            self.prev_setup_side = self.active_profile_side

        if self.prev_setup_sh is not None and self.prev_setup_hip is not None:
            sh_vel = math.hypot(sh.x - self.prev_setup_sh[0], sh.y - self.prev_setup_sh[1]) / torso_len
            hip_vel = math.hypot(hip.x - self.prev_setup_hip[0], hip.y - self.prev_setup_hip[1]) / torso_len
            settled = sh_vel <= SETUP_MAX_SETTLE_VELOCITY and hip_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_sh, self.prev_setup_hip = (sh.x, sh.y), (hip.x, hip.y)

        if is_plank:
            self.plank_frames = (self.plank_frames + 1) if (self.is_ready or settled) else max(0, self.plank_frames - 1)
            if not self.rep_started and (settled or self.baseline_floor_wrist_y is None):
                self.baseline_floor_wrist_y = _ema(self.baseline_floor_wrist_y, max(l_wr.y, r_wr.y) if both_arms_vis else sup_wr.y, 0.10)
                self.baseline_plank_elbow_y = _ema(self.baseline_plank_elbow_y, max(l_el.y, r_el.y) if both_arms_vis else sup_el.y, 0.10)
                self.baseline_plank_sh_y = _ema(self.baseline_plank_sh_y, sh.y, 0.10)
                self.baseline_hip_dy = _ema(self.baseline_hip_dy, hip_dy_signed, 0.10)
                self.baseline_sh_dy = _ema(self.baseline_sh_dy, sh_dy_signed, 0.10)
            if self.plank_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.plank_frames = max(0, self.plank_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_pov:
                fb = "Turn sideways to camera (side view required)"
            elif not is_prone:
                fb = "Get down into a prone (face-down) high plank on your dumbbells"
            elif is_kneeling:
                fb = "Lift knees off the floor into a full toe plank"
            elif is_on_elbows:
                fb = "Hold a high plank on hands/dumbbells (not on elbows)"
            elif not hand_under_sh:
                fb = "Stack your hands directly under your shoulders"
            elif is_mild_twist or not is_flat_setup:
                fb = "Square your shoulders and hips flat to the floor"
            elif body_angle < SETUP_PLANK_BODY_MIN_ANGLE:
                fb = "Engage core and glutes: form a straight plank line"
            else:
                fb = "Hold steady prone high plank to begin..."
            return self._result("WAITING", 0, fb, row_el_ang, body_angle)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("PULLING", "TOP", "LOWERING"):
            self.min_row_elbow = min(self.min_row_elbow, confirmed_low_elbow)
            self.min_body = min(self.min_body, body_angle)
            self.max_wrist_lift = max(self.max_wrist_lift, wrist_lift)
            self.max_elbow_lift = max(self.max_elbow_lift, elbow_lift)
            self.max_twist_span = max(self.max_twist_span, max_span)

            # Clean abort when user stands up to walk to laptop and press 'q' (0 phantom Bad Reps!)
            if self._step_debounce("stand_abort", stood_up, 4):
                self.state, self.is_ready = "WAITING", False
                self.plank_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = None
                self._clear_baselines()
                self._reset_rep_tracking()
                self.current_feedback = "Stepped out of plank. Hold prone high plank sideways to resume."
                return self._result("WAITING", 0, self.current_feedback, row_el_ang, body_angle)

            if self._step_debounce("profile", (not is_side_pov) or (not is_prone), DEBOUNCE_PROFILE):
                if not is_prone:
                    if self.is_prone_plank:
                        print("[RENEGADE ROW FAULT] Left prone high plank position!", flush=True)
                    self.is_prone_plank = False
                elif self.is_side_view:
                    print(f"[RENEGADE ROW FAULT] Lost side view: span={sh_span:.2f}", flush=True)
                    self.is_side_view = False

            if self._step_debounce("knee_flr", is_kneeling, DEBOUNCE_KNEE_FLOOR):
                if self.knees_off_ground:
                    print(f"[RENEGADE ROW FAULT] Knees dropped to floor: knee={confirmed_low_knee:.1f}°", flush=True)
                self.knees_off_ground = False

            if self._step_debounce("el_plank", is_on_elbows, DEBOUNCE_ELBOW_PLANK):
                if self.no_elbow_plank:
                    print("[RENEGADE ROW FAULT] Dropped onto forearms/elbows!", flush=True)
                self.no_elbow_plank = False

            # True push-up cheat: support arm bends, OR near arm bends without lifting wrist AND shoulders drop toward floor
            # (Never false-triggers on an occluded far-arm row where the near support arm stays straight and shoulders stay high!)
            pushup_cheat = (not is_far_arm_row) and (wrist_lift < 0.10) and (confirmed_low_elbow < 115.0) and (sh_drop_from_plank > PUSHUP_SH_DROP_RATIO or confirmed_sup_elbow < 140.0)
            if self._step_debounce("support", (both_arms_vis and confirmed_sup_elbow < MIN_SUPPORT_ARM_ANGLE) or pushup_cheat, DEBOUNCE_SUPPORT):
                if self.support_arm_locked:
                    print(f"[RENEGADE ROW FAULT] Support arm bent / push-up cheat: sup_el={confirmed_sup_elbow:.1f}°, lift={wrist_lift:.2f}", flush=True)
                self.support_arm_locked = False

            if self._step_debounce("m_twist", is_mild_twist, DEBOUNCE_DIAG):
                self.mild_flags.add("twist")
            if self._step_debounce("x_twist", is_ext_twist, DEBOUNCE_EXTREME):
                if "twist" not in self.extreme_flags:
                    print(f"[RENEGADE ROW FAULT] Severe body twist: hip_tw={hip_twist:.2f}, span={max_span:.2f}", flush=True)
                self.extreme_flags.add("twist")

            if self._step_debounce("m_sag", hip_dev > HIP_LINE_DEV_MARGIN and body_angle < ADVISORY_SAG_BODY_ANGLE, DEBOUNCE_DIAG):
                self.mild_flags.add("sag")
            if self._step_debounce("x_sag", hip_dev > HIP_LINE_DEV_MARGIN and body_angle < EXTREME_SAG_BODY_ANGLE, DEBOUNCE_EXTREME):
                if "sag" not in self.extreme_flags:
                    print(f"[RENEGADE ROW FAULT] Core sagging: body={body_angle:.1f}°, dev={hip_dev:+.2f}", flush=True)
                self.extreme_flags.add("sag")

            if self._step_debounce("m_pike", hip_dev < -HIP_LINE_DEV_MARGIN and body_angle < ADVISORY_PIKE_BODY_ANGLE, DEBOUNCE_DIAG):
                self.mild_flags.add("pike")
            if self._step_debounce("x_pike", hip_dev < -HIP_LINE_DEV_MARGIN and body_angle < EXTREME_PIKE_BODY_ANGLE, DEBOUNCE_EXTREME):
                if "pike" not in self.extreme_flags:
                    print(f"[RENEGADE ROW FAULT] Hip piking: body={body_angle:.1f}°, dev={hip_dev:+.2f}", flush=True)
                self.extreme_flags.add("pike")

            if self.state == "LOWERING" and self.prev_row_elbow is not None and self.prev_row_wrist_y is not None:
                drop_spd = row_el_ang - self.prev_row_elbow
                wr_drop = (row_wr.y - self.prev_row_wrist_y) / arm_len
                if self._step_debounce("m_drop", drop_spd > ADVISORY_DROP_SPEED_MAX and wr_drop > ADVISORY_WRIST_DROP_MIN, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")
                if self._step_debounce("x_drop", drop_spd > EXTREME_DROP_SPEED_MAX and wr_drop > ADVISORY_WRIST_DROP_MIN, DEBOUNCE_DROP):
                    if "fast_drop" not in self.extreme_flags:
                        print(f"[RENEGADE ROW FAULT] Slammed dumbbell down: spd={drop_spd:.1f}°/f, wr_drop={wr_drop:.2f}", flush=True)
                    self.extreme_flags.add("fast_drop")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (NO PING-PONG + CONTINUOUS ALTERNATING ROWS)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_plank:
                self.unlock_frames += 1
                self.cnt["repull"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "PLANKING", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Row dumbbell to rib cage without twisting."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and is_side_pov and is_prone and (not is_kneeling) and (not stood_up):
                    self.locked_bent_anchor = max(self.locked_bent_anchor, row_el_ang)
                    if self._step_debounce("repull", (self.locked_bent_anchor - row_el_ang) >= LOCKED_BENT_REPULL_DELTA and row_el_ang < PULLING_START_ELBOW_ANGLE, DEBOUNCE_LOCKED_REPULL):
                        self.locked_bent_anchor = None
                        self._start_new_row(row_left, row_el_ang, body_angle, wrist_lift, elbow_lift, landmarks, seed_pre_rep=False)
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, row_el_ang, body_angle)

        # Supports both unoccluded near-arm pulls (elbow<=96° + wrist lift) AND occluded far-arm alternating pulls (elbow<=104° + elbow peeking high above plank)
        is_full_row = (
            (confirmed_low_elbow <= FULL_ROW_MAX_ELBOW_ANGLE and self.max_wrist_lift >= MIN_WRIST_LIFT_RATIO)
            or (is_far_arm_row and confirmed_low_elbow <= FAR_FULL_ROW_MAX_ELBOW_ANGLE and self.max_elbow_lift >= MIN_FAR_ELBOW_LIFT_RATIO)
        )

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "PLANKING", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Brace core and pull dumbbell up toward your rib cage!"

        elif self.state == "PLANKING":
            if not is_side_pov or not is_prone or stood_up:
                self.cnt["pull_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES or (stood_up and self.rest_exit_frames >= 4):
                    self.state, self.is_ready = "WAITING", False
                    self.plank_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Stepped out of plank. Hold prone high plank sideways to resume."
            else:
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                # Allow starting row even if user dropped knees right before pulling (catches kneeling cheat!)
                pull_cond = (row_el_ang < PULLING_START_ELBOW_ANGLE) or (is_far_arm_row and elbow_lift >= MIN_FAR_ELBOW_LIFT_RATIO and sup_el_ang >= 145.0)
                if self._step_debounce("pull_start", pull_cond, DEBOUNCE_PULL_START):
                    self.rest_exit_frames = 0
                    self._start_new_row(row_left, row_el_ang, body_angle, wrist_lift, elbow_lift, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Pull dumbbell to rib cage, keep hips squared..."
                elif is_kneeling or is_on_elbows:
                    self.rest_exit_frames += 1
                    if self.rest_exit_frames >= REST_EXIT_FRAMES:
                        self.state, self.is_ready = "WAITING", False
                        self.plank_frames = self.rest_exit_frames = 0
                        self._clear_baselines()
                        self._reset_rep_tracking()
                        self.current_feedback = "Stepped out of plank. Hold prone high plank sideways to resume."
                else:
                    self.rest_exit_frames = 0

        elif self.state == "PULLING" and not started_this_frame:
            if is_full_row:
                self.depth_reached, self.state, self.cnt["rev"] = True, "TOP", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Rib-cage squeeze! Slowly return dumbbell to floor."
            elif self._step_debounce("rev", (row_el_ang - self.min_row_elbow) > EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP):
                self.was_half_rep = True
                self.state, self.low_base_elbow = "LOWERING", self.min_row_elbow
                self.max_low_elbow = self.stall_peak_elbow = row_el_ang
                self.max_low_wrist_y = row_wr.y
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Incomplete row! Lowering weight early..."
                print(f"[RENEGADE ROW FAULT] Early reversal before rib cage: min_elbow={self.min_row_elbow:.1f}°, wrist_lift={self.max_wrist_lift:.2f}", flush=True)

        elif self.state == "TOP" and row_el_ang > LOWERING_START_ELBOW_ANGLE and (row_el_ang - self.min_row_elbow) >= LOWERING_MIN_RISE_DELTA:
            self.state, self.low_base_elbow = "LOWERING", self.min_row_elbow
            self.max_low_elbow = self.stall_peak_elbow = row_el_ang
            self.max_low_wrist_y = row_wr.y
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Lower dumbbell slowly back to the floor..."

        elif self.state == "LOWERING":
            confirmed_high_elbow = min(row_el_ang, self.prev_row_elbow) if self.prev_row_elbow is not None else row_el_ang
            self.max_low_elbow = max(self.max_low_elbow, confirmed_high_elbow)
            self.max_low_wrist_y = max(self.max_low_wrist_y, row_wr.y)
            lowered_enough = (self.max_low_elbow - self.low_base_elbow) >= MIN_DESCENT_FOR_PARTIAL_REP

            if not self.depth_reached and not lowered_enough and is_full_row:
                self.depth_reached, self.was_half_rep, self.state = True, False, "TOP"
                self.stall_frames = self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Rib-cage squeeze! Slowly return dumbbell to floor."
            else:
                clean_turn = self.max_low_elbow >= REP_COMPLETE_ELBOW_ANGLE and (self.max_low_elbow - row_el_ang) >= TURNAROUND_DROP_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                wr_rise = (self.max_low_wrist_y - row_wr.y) / arm_len
                rebound_cond = (
                    lowered_enough and PARTIAL_BOTTOM_REBOUND_MIN_ANGLE <= self.max_low_elbow < REP_COMPLETE_ELBOW_ANGLE
                    and (self.max_low_elbow - row_el_ang) > PARTIAL_BOTTOM_REBOUND_DELTA
                    and (wr_rise >= PARTIAL_BOTTOM_REBOUND_RISE_MIN or (self.max_low_elbow - row_el_ang) > PARTIAL_BOTTOM_REBOUND_DELTA + 6.0)
                )
                if self._step_debounce("rebound", rebound_cond, DEBOUNCE_BOTTOM_REBOUND):
                    self.full_return_bottom = False

                if lowered_enough and not is_arm_lockout and not clean_turn:
                    if row_el_ang >= self.stall_peak_elbow + LOWERING_STALL_PROGRESS_DEG:
                        self.stall_peak_elbow, self.stall_frames = row_el_ang, 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= LOWERING_STALL_FRAMES:
                            self.full_return_bottom = False
                else:
                    self.stall_frames, self.stall_peak_elbow = 0, row_el_ang

        if self.rep_started and not started_this_frame and self.state in ("PULLING", "TOP", "LOWERING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("PLANKING", "PULLING", "TOP", "LOWERING"):
            self.prev_row_elbow, self.prev_row_wrist_y, self.prev_knee, self.prev_sup_elbow = row_el_ang, row_wr.y, knee_angle, sup_el_ang
        else:
            self.prev_row_elbow = self.prev_row_wrist_y = self.prev_knee = self.prev_sup_elbow = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_floor = self._step_debounce("complete", self.rep_started and not started_this_frame and is_arm_lockout, DEBOUNCE_COMPLETE)
        turned_floor = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_return_bottom) and self.cnt.get("rebound", 0) >= DEBOUNCE_BOTTOM_REBOUND
        stalled = (not self.full_return_bottom) and self.stall_frames >= LOWERING_STALL_FRAMES

        if self.rep_started and not started_this_frame and self.state in ("LOWERING", "TOP", "PULLING") and (returned_floor or turned_floor or rebounded or stalled):
            if not self._is_real_attempt() and self.knees_off_ground and self.no_elbow_plank and self.is_prone_plank and self.is_side_view and self.full_return_bottom:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                self.state = "PLANKING"
                return self._result("PLANKING", 100, self.current_feedback, row_el_ang, body_angle)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_prone_plank:
                reason = "Bad rep: Stay in a prone (face-down) high plank position!"
            elif not self.is_side_view:
                reason = "Bad rep: Stay sideways to camera in high plank!"
            elif not self.knees_off_ground:
                reason = "Bad rep: Knees touched the floor! Stay in a full plank on toes."
            elif not self.no_elbow_plank:
                reason = "Bad rep: Do not drop to elbows! Stay in a high plank on your hands."
            elif not self.support_arm_locked:
                reason = "Bad rep: Keep supporting arm straight and row the dumbbell up to your ribs!"
            elif (self.was_half_rep or not self.depth_reached) and not self.full_return_bottom:
                reason = "Bad rep: Half rep and did not return weight to floor! Use full range."
            elif self.was_half_rep or not self.depth_reached:
                reason = (
                    "Bad rep: Half rep! Pull dumbbell all the way up to your rib cage."
                    if self.min_row_elbow <= HALF_ROW_MAX_ELBOW_ANGLE
                    else "Bad rep: Row was too shallow! Pull dumbbell up toward your rib cage."
                )
            elif not self.full_return_bottom:
                reason = "Bad rep: Return the dumbbell all the way down to the floor!"
            elif "sag" in self.extreme_flags:
                reason = "Bad rep: Core collapsed (banana back)! Squeeze glutes and lift hips into plank."
            elif "pike" in self.extreme_flags:
                reason = "Bad rep: Hips piked way too high! Keep a straight line from head to heels."
            elif "twist" in self.extreme_flags:
                reason = "Bad rep: Severe body twist! Keep shoulders and hips squared to the floor."
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged unstable plank or torso rotation.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            lost_setup = (not self.is_prone_plank) or (not self.is_side_view) or (not self.knees_off_ground) or (not self.no_elbow_plank)
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[RENEGADE ROW REP #{rep_num} ({self.locked_rowing_side}) -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_elbow={self.min_row_elbow:.1f}°, lift={self.max_wrist_lift:.2f}, el_lift={self.max_elbow_lift:.2f}, twist={self.max_twist_span:.2f}, min_body={self.min_body:.1f}°",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great Renegade Row! Clean anti-rotation plank and full pull.")
                print(
                    f"[RENEGADE ROW REP #{rep_num} ({self.locked_rowing_side}) -> GOOD REP] {ml_str} | min_elbow={self.min_row_elbow:.1f}°, "
                    f"lift={self.max_wrist_lift:.2f}, el_lift={self.max_elbow_lift:.2f}, twist={self.max_twist_span:.2f}, min_body={self.min_body:.1f}°",
                    flush=True,
                )

            # Never lock out continuous alternating rows on form/ROM faults; only lock if setup lost or suspended stall
            self.pre_rep_buffer.clear()
            if lost_setup or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = row_el_ang if (stalled and not lost_setup) else None
                self._reset_rep_tracking()
            elif (turned_floor or (reason is not None and rebounded)) and is_side_pov and is_prone and (not is_kneeling) and (not stood_up):
                self._start_new_row(row_left, row_el_ang, body_angle, wrist_lift, elbow_lift, landmarks, seed_pre_rep=False)
                self.prev_row_elbow, self.prev_row_wrist_y, self.prev_knee, self.prev_sup_elbow = row_el_ang, row_wr.y, knee_angle, sup_el_ang
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "PLANKING", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "PLANKING" else max(0, min(100, int(100 - abs(row_el_ang - 90.0) * 0.4)))
        if not self.is_prone_plank: score -= 40
        if not self.is_side_view: score -= 35
        if not self.knees_off_ground: score -= 40
        if not self.no_elbow_plank: score -= 40
        if not self.support_arm_locked: score -= 30
        if not self.full_return_bottom: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if (self.was_half_rep or not self.depth_reached) and self.state == "LOWERING": score -= 25

        return self._result(self.state, max(0, score), self.current_feedback, row_el_ang, body_angle, self.depth_reached)
