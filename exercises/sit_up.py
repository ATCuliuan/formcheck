import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Starting Guard (Side View, Lie Flat Supine on Mat, ~90° Bent Knees, Hands at Ears/Chest + Settled)
SETUP_MAX_SHOULDER_SPAN_RATIO = 0.40
SETUP_MAX_HIP_SPAN_RATIO = 0.36
ACTIVE_MAX_SHOULDER_SPAN_RATIO = 0.52
ACTIVE_MAX_HIP_SPAN_RATIO = 0.46
SETUP_MIN_SUPINE_TILT_DEG = 66.0
SETUP_MAX_SH_HIP_Y_RATIO = 0.45
SETUP_MAX_AN_HIP_Y_RATIO = 0.50
SETUP_HIP_MIN_ANGLE = 98.0
SETUP_KNEE_MIN_ANGLE = 40.0
SETUP_KNEE_MAX_ANGLE = 128.0
SETUP_MIN_KNEE_ABOVE_HIP_RATIO = 0.12
SETUP_MAX_SETTLE_VELOCITY = 0.050
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 4
MIN_VISIBILITY = 0.35
EAR_VISIBILITY = 0.35
WRIST_VISIBILITY = 0.35
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 18
STAND_EXIT_HIP_LIFT_RATIO = 0.38
PRE_REP_FRAMES = 5

# 2. Arm Placement, Floor Anchor & Scale-Invariant Form Diagnostics
MAX_HAND_ANCHOR_RATIO = 0.76
MAX_WRIST_FWD_CHEST_RATIO = 0.58
MAX_WRIST_PAST_HIP_RECLINED_RATIO = 0.12
FLOOR_PUSH_ELBOW_HIP_RATIO = 0.14
DEBOUNCE_ARM_SUPPORT = 3
ADVISORY_MIN_NECK_ANGLE = 105.0
EXTREME_MIN_NECK_ANGLE = 85.0
ADVISORY_FOOT_LIFT_RATIO = 0.16
EXTREME_FOOT_LIFT_RATIO = 0.25
ADVISORY_HIP_LIFT_RATIO = 0.18
EXTREME_HIP_LIFT_RATIO = 0.28
ACTIVE_KNEE_MAX_ANGLE = 136.0
ADVISORY_DROP_SPEED_MAX = 24.0
EXTREME_DROP_SPEED_MAX = 36.0
ADVISORY_SH_DROP_MIN = 0.05

# 3. Sit-Up Curl & Unroll ROM, Half-Rep, Rebound & Turnaround Thresholds
ASCENDING_START_TILT_DEG = 60.0
DEBOUNCE_ASCEND_START = 3
MIN_VALID_REP_TILT_DEG = 54.0
MIN_ATTEMPT_FRAMES = 6
HALF_SITUP_MAX_TILT_DEG = 48.0
FULL_VERTICAL_MAX_TILT_DEG = 32.0
FULL_COMPRESSION_MAX_HIP_ANGLE = 84.0
DESCENDING_START_TILT_DEG = 38.0
DESCENDING_MIN_RISE_DELTA = 8.0
EARLY_REVERSAL_DELTA = 10.0
REP_COMPLETE_TILT_DEG = 65.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_CURL_DELTA = 10.0
DEBOUNCE_TURNAROUND = 2
MIN_DESCENT_FOR_PARTIAL_REP = 16.0
PARTIAL_BOTTOM_REBOUND_MIN_TILT = 42.0
PARTIAL_BOTTOM_REBOUND_DELTA = 10.0
DEBOUNCE_BOTTOM_REBOUND = 3
DESCENDING_STALL_FRAMES = 26
DESCENDING_STALL_PROGRESS_DEG = 4.0
LOCKED_BENT_RESIT_DELTA = 12.0
DEBOUNCE_LOCKED_RESIT = 3

# 4. Debounce Limits, ST-GCN Settings & Feedback Lookup Tables
DEBOUNCE_PROFILE = 4
DEBOUNCE_FEET = 3
DEBOUNCE_KNEES = 4
DEBOUNCE_DIAG = 4
DEBOUNCE_EXTREME = 4
DEBOUNCE_DROP = 3
DEBOUNCE_HALF_REP = 3

ML_FAULT_CONFIDENCE_THRESHOLD = 0.65
MIN_STGCN_REP_FRAMES = 6
SEQUENCE_LENGTH = 30
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("foot_lift", "Bad rep: AI flagged feet or hips lifting! Keep heels planted flat on the floor."),
    ("neck_yank", "Bad rep: AI flagged neck yanking! Curl smoothly with your abs."),
    ("fast_drop", "Bad rep: AI flagged fast slam-back! Unroll your spine slowly to the mat."),
)
EXTREME_SAFETY = (
    ("foot_lift", "Bad rep: Feet or hips lifted off the floor! Keep heels and hips planted flat."),
    ("neck_yank", "Bad rep: Do not yank your head/neck forward! Lift smoothly with your abs."),
    ("fast_drop", "Bad rep: Dropped too fast onto the mat! Unroll your spine under control."),
)
GOOD_REMINDERS = (
    ("foot_lift", "Good rep! Reminder: Keep your heels pressed slightly firmer into the floor."),
    ("neck_yank", "Good rep! Reminder: Relax your neck and avoid pulling on your head."),
    ("fast_drop", "Good rep! Reminder: Unroll your back slightly slower onto the mat."),
)


def _ema(prev, val, alpha=0.10):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class SitUpTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = self.locked_bent_anchor = None
        self.lying_frames = self.unlock_frames = self.out_of_view_frames = self.rest_exit_frames = self.post_rep_timer = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Lie flat on back sideways to camera, knees bent ~90°, hands at ears or chest"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        model_path = os.path.join("models", "tflite", "st_gcn_sit_up.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[SIT-UP ST-GCN] Loaded {model_path} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[SIT-UP ERROR] Failed to load {model_path}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[SIT-UP ST-GCN] Model not found at {model_path}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.baseline_ankle_y = self.baseline_hip_y = None
        self.prev_setup_sh = self.prev_setup_hip = self.prev_setup_side = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.depth_reached = self.was_half_rep = False
        self.full_return_bottom = self.is_side_view = self.arms_in_position = self.knees_stayed_bent = self.ml_ok = True
        self.min_hip = self.min_neck = 180.0
        self.min_tilt = 90.0
        self.max_desc_tilt = self.stall_peak_tilt = self.max_foot_lift = 0.0
        self.stall_frames = 0
        self.prev_tilt = self.prev_hip = self.prev_sh_y = None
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
        return self.min_tilt <= MIN_VALID_REP_TILT_DEG and len(self.frame_buffer) >= MIN_ATTEMPT_FRAMES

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

        # Side-view far-limb occlusion guard: mirror near elbow/wrist/knee/ankle if far side is occluded
        for l_ntu, r_ntu, l_mp, r_mp in ((5, 9, 13, 14), (6, 10, 15, 16), (13, 17, 25, 26), (14, 18, 27, 28)):
            lv, rv = landmarks[l_mp].visibility, landmarks[r_mp].visibility
            if lv < 0.40 and rv >= 0.45:
                ntu[l_ntu, :2] = ntu[r_ntu, :2]
                if l_ntu == 6:
                    for lj, rj in ((7, 11), (21, 23), (22, 24)):
                        ntu[lj, :2] = ntu[rj, :2]
            elif rv < 0.40 and lv >= 0.45:
                ntu[r_ntu, :2] = ntu[l_ntu, :2]
                if r_ntu == 10:
                    for lj, rj in ((7, 11), (21, 23), (22, 24)):
                        ntu[rj, :2] = ntu[lj, :2]

        ntu[0] = (ntu[12] + ntu[16]) * 0.5
        ntu[2] = (ntu[4] + ntu[8]) * 0.5
        ntu[1] = (ntu[0] + ntu[2]) * 0.5
        ntu[20] = ntu[2]
        return ntu

    def _prepare_stgcn_sequence(self, rep_frames):
        """Canonical 2D sagittal torso normalization (90th-pct torso scale, Z=0, mirror-invariant, clipped ±5.0) matching prepare_raw_video.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)

        kn_dx = float(np.mean(0.5 * (seq[:, 13, 0] + seq[:, 17, 0]) - seq[:, 0, 0]))
        an_dx = float(np.mean(0.5 * (seq[:, 14, 0] + seq[:, 18, 0]) - seq[:, 0, 0]))
        cue = kn_dx + 0.5 * an_dx
        facing_sign = (1.0 if cue >= 0.0 else -1.0) if abs(cue) >= 0.015 else (1.0 if float(np.mean(seq[:, 0, 0] - seq[:, 2, 0])) >= 0.0 else -1.0)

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
            print(f"[SIT-UP ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[SIT-UP ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_situp(self, tilt, hip_angle, landmarks, seed_pre_rep=True):
        p_t, p_h, p_sy = self.prev_tilt, self.prev_hip, self.prev_sh_y
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_tilt, self.prev_hip, self.prev_sh_y = p_t, p_h, p_sy
        self.state, self.rep_started = "ASCENDING", True
        self.min_tilt = max(tilt, p_t) if p_t is not None else tilt
        self.min_hip = max(hip_angle, p_h) if p_h is not None else hip_angle
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, hip=0.0, neck=0.0, depth=False):
        return {
            "exercise": "Sit-Up",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "hip_angle": round(hip, 1),
            "neck_angle": round(neck, 1),
            "depth_reached": depth,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        PL = self.mp_pose.PoseLandmark
        nose = landmarks[PL.NOSE.value]
        l_ear, r_ear = landmarks[PL.LEFT_EAR.value], landmarks[PL.RIGHT_EAR.value]
        l_el, r_el = landmarks[PL.LEFT_ELBOW.value], landmarks[PL.RIGHT_ELBOW.value]
        l_wr, r_wr = landmarks[PL.LEFT_WRIST.value], landmarks[PL.RIGHT_WRIST.value]
        l_core = (landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.LEFT_HIP.value], landmarks[PL.LEFT_KNEE.value], landmarks[PL.LEFT_ANKLE.value])
        r_core = (landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_HIP.value], landmarks[PL.RIGHT_KNEE.value], landmarks[PL.RIGHT_ANKLE.value])
        l_sh, r_sh, l_hip, r_hip = l_core[0], r_core[0], l_core[1], r_core[1]
        l_vis_min, r_vis_min = min(p.visibility for p in l_core), min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce (per-joint min visibility on sh/hip/kn/an; survives MediaPipe blinks without wiping buffers)
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_tilt = self.prev_hip = self.prev_sh_y = self.prev_setup_sh = self.prev_setup_hip = None
            self.cnt["asc_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.depth_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    rep_num = self.good_reps + self.bad_reps + self.half_reps
                    self.current_feedback = "Bad rep: Finish unrolling back to the mat before stepping out of view!"
                    print(f"[SIT-UP REP #{rep_num} -> BAD REP] Reason: {self.current_feedback} | {ml_str} | min_hip={self.min_hip:.1f}°, min_tilt={self.min_tilt:.1f}°", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.lying_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = self.active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Step back: Full side profile not visible on mat")

        self.out_of_view_frames = 0

        # Active-side lock with full continuity resets on side switch
        if not self.rep_started or self.active_side is None:
            new_side = "RIGHT" if sum(p.visibility for p in r_core) > sum(p.visibility for p in l_core) else "LEFT"
            if self.active_side is not None and new_side != self.active_side:
                self.prev_tilt = self.prev_hip = self.prev_sh_y = self.prev_setup_sh = self.prev_setup_hip = None
            self.active_side = new_side
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side = "LEFT"
            self.prev_tilt = self.prev_hip = self.prev_sh_y = self.prev_setup_sh = self.prev_setup_hip = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side = "RIGHT"
            self.prev_tilt = self.prev_hip = self.prev_sh_y = self.prev_setup_sh = self.prev_setup_hip = None

        ear, el, wr, (sh, hip, kn, an) = (r_ear, r_el, r_wr, r_core) if self.active_side == "RIGHT" else (l_ear, l_el, l_wr, l_core)

        # Core sagittal sit-up kinematics
        hip_angle = calculate_angle(sh, hip, kn)
        neck_angle = calculate_angle(ear, sh, hip)
        knee_angle = calculate_angle(hip, kn, an)
        ear_vis = ear.visibility >= EAR_VISIBILITY

        torso_len = max(math.hypot(sh.x - hip.x, sh.y - hip.y), 0.18)
        # Torso tilt from vertical: 90° = lying flat (or reclined), 0° = vertical upright
        torso_tilt = math.degrees(math.atan2(abs(sh.x - hip.x), max(hip.y - sh.y, 1e-4)))

        sh_aspect = abs(l_sh.x - r_sh.x) / torso_len
        hip_aspect = abs(l_hip.x - r_hip.x) / torso_len
        is_side_setup = sh_aspect < SETUP_MAX_SHOULDER_SPAN_RATIO and hip_aspect < SETUP_MAX_HIP_SPAN_RATIO
        is_side_active = sh_aspect < ACTIVE_MAX_SHOULDER_SPAN_RATIO and hip_aspect < ACTIVE_MAX_HIP_SPAN_RATIO

        confirmed_low_tilt = max(torso_tilt, self.prev_tilt) if (self.rep_started and self.prev_tilt is not None) else torso_tilt
        confirmed_low_hip = max(hip_angle, self.prev_hip) if (self.rep_started and self.prev_hip is not None) else hip_angle

        on_floor_plane = (abs(sh.y - hip.y) / torso_len <= SETUP_MAX_SH_HIP_Y_RATIO) and (abs(an.y - hip.y) / torso_len <= SETUP_MAX_AN_HIP_Y_RATIO)
        is_supine = (nose.y <= ear.y + 0.16 * torso_len) if (ear_vis and nose.visibility >= MIN_VISIBILITY) else True

        # Scale-invariant Hands-at-Ears / Crossed-Over-Chest check (rejects throwing arms forward, grabbing thighs, or pushing elbows off floor)
        leg_dir = 1.0 if kn.x >= hip.x else -1.0
        up_chest_x, up_chest_y = 0.72 * sh.x + 0.28 * hip.x, 0.72 * sh.y + 0.28 * hip.y
        mid_chest_x, mid_chest_y = 0.50 * sh.x + 0.50 * hip.x, 0.50 * sh.y + 0.50 * hip.y
        if wr.visibility >= WRIST_VISIBILITY:
            d_ear = math.hypot(wr.x - ear.x, wr.y - ear.y) if ear_vis else 99.0
            d_sh = math.hypot(wr.x - sh.x, wr.y - sh.y)
            d_uc = math.hypot(wr.x - up_chest_x, wr.y - up_chest_y)
            d_mc = math.hypot(wr.x - mid_chest_x, wr.y - mid_chest_y)
            hand_anchor_ratio = min(d_ear, d_sh, d_uc, d_mc) / torso_len
            wrist_fwd_chest = ((wr.x - up_chest_x) * leg_dir) / torso_len
            # Only block wrists passing hip.x while reclined (>40°); at full vertical top (<=32°) chest & hands naturally lean over hips!
            reaching_for_thighs = (
                (wrist_fwd_chest > MAX_WRIST_FWD_CHEST_RATIO)
                or (torso_tilt > 40.0 and ((wr.x - hip.x) * leg_dir) > (MAX_WRIST_PAST_HIP_RECLINED_RATIO * torso_len))
            )
            is_hands_in_pos = (hand_anchor_ratio <= MAX_HAND_ANCHOR_RATIO) and (not reaching_for_thighs)
        else:
            hand_anchor_ratio = 0.0
            is_hands_in_pos = True

        foot_lift_ratio = ((self.baseline_ankle_y - an.y) / torso_len) if self.baseline_ankle_y is not None else 0.0
        hip_lift_ratio = ((self.baseline_hip_y - hip.y) / torso_len) if self.baseline_hip_y is not None else 0.0
        stood_up = hip_lift_ratio > STAND_EXIT_HIP_LIFT_RATIO and (knee_angle > ACTIVE_KNEE_MAX_ANGLE or torso_tilt < 25.0)

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Side View + Supine on Mat + ~90° Bent Knees + Hands at Ears/Chest + Settled)
        # ---------------------------------------------------------
        is_knees_bent_90 = (SETUP_KNEE_MIN_ANGLE <= knee_angle <= SETUP_KNEE_MAX_ANGLE) and ((hip.y - kn.y) / torso_len >= SETUP_MIN_KNEE_ABOVE_HIP_RATIO)
        is_lying = is_side_setup and is_supine and on_floor_plane and torso_tilt >= SETUP_MIN_SUPINE_TILT_DEG and hip_angle >= SETUP_HIP_MIN_ANGLE and is_knees_bent_90 and is_hands_in_pos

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

        if is_lying:
            self.lying_frames = (self.lying_frames + 1) if (self.is_ready or settled) else max(0, self.lying_frames - 1)
            if not self.rep_started and (settled or self.baseline_ankle_y is None):
                self.baseline_ankle_y = _ema(self.baseline_ankle_y, an.y, 0.10)
                self.baseline_hip_y = _ema(self.baseline_hip_y, hip.y, 0.10)
            if self.lying_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.lying_frames = max(0, self.lying_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Turn sideways to camera (side view required)"
            elif not is_supine or torso_tilt < SETUP_MIN_SUPINE_TILT_DEG or not on_floor_plane:
                fb = "Lie flat on your back (face-up) on the mat to begin"
            elif not is_knees_bent_90:
                fb = "Bend your knees at ~90° and plant your feet flat on the floor"
            elif not is_hands_in_pos:
                fb = "Place fingertips behind ears or cross arms over your chest"
            else:
                fb = "Hold steady lying flat on mat to begin..."
            return self._result("WAITING", 0, fb, hip_angle, neck_angle if ear_vis else 0.0)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("ASCENDING", "TOP", "DESCENDING"):
            self.min_hip = min(self.min_hip, confirmed_low_hip)
            self.min_tilt = min(self.min_tilt, confirmed_low_tilt)
            self.max_foot_lift = max(self.max_foot_lift, foot_lift_ratio)
            if ear_vis:
                self.min_neck = min(self.min_neck, neck_angle)

            if self._step_debounce("profile", not is_side_active, DEBOUNCE_PROFILE):
                if self.is_side_view:
                    print(f"[SIT-UP FAULT] Lost side view: sh={sh_aspect:.2f}, hip={hip_aspect:.2f}", flush=True)
                self.is_side_view = False

            elbow_push_mat = (torso_tilt > 38.0) and (el.visibility >= WRIST_VISIBILITY) and ((el.y - hip.y) / torso_len > FLOOR_PUSH_ELBOW_HIP_RATIO)
            if self._step_debounce("arms", elbow_push_mat or (not is_hands_in_pos), DEBOUNCE_ARM_SUPPORT):
                if self.arms_in_position:
                    print(f"[SIT-UP FAULT] Arm cheat: ratio={hand_anchor_ratio:.2f}, elbow_push={elbow_push_mat}", flush=True)
                self.arms_in_position = False

            if self._step_debounce("knees", knee_angle > ACTIVE_KNEE_MAX_ANGLE or kn.y >= hip.y, DEBOUNCE_KNEES):
                if self.knees_stayed_bent:
                    print(f"[SIT-UP FAULT] Legs straightened mid-rep: knee={knee_angle:.1f}°", flush=True)
                self.knees_stayed_bent = False

            if self._step_debounce("m_foot", foot_lift_ratio > ADVISORY_FOOT_LIFT_RATIO or hip_lift_ratio > ADVISORY_HIP_LIFT_RATIO, DEBOUNCE_DIAG):
                self.mild_flags.add("foot_lift")
            if self._step_debounce("x_foot", foot_lift_ratio > EXTREME_FOOT_LIFT_RATIO or hip_lift_ratio > EXTREME_HIP_LIFT_RATIO, DEBOUNCE_FEET):
                if "foot_lift" not in self.extreme_flags:
                    print(f"[SIT-UP FAULT] Feet/hips lifted off floor: foot={foot_lift_ratio:.2f}, hip={hip_lift_ratio:.2f}", flush=True)
                self.extreme_flags.add("foot_lift")

            if ear_vis and torso_tilt > 30.0:
                if self._step_debounce("m_neck", neck_angle < ADVISORY_MIN_NECK_ANGLE, DEBOUNCE_DIAG):
                    self.mild_flags.add("neck_yank")
                if self._step_debounce("x_neck", neck_angle < EXTREME_MIN_NECK_ANGLE, DEBOUNCE_EXTREME):
                    if "neck_yank" not in self.extreme_flags:
                        print(f"[SIT-UP FAULT] Neck yanked forward: neck={neck_angle:.1f}°", flush=True)
                    self.extreme_flags.add("neck_yank")

            if self.state == "DESCENDING" and self.prev_tilt is not None and self.prev_sh_y is not None:
                drop_spd = torso_tilt - self.prev_tilt
                sh_drop = (sh.y - self.prev_sh_y) / torso_len
                if self._step_debounce("m_drop", drop_spd > ADVISORY_DROP_SPEED_MAX and sh_drop > ADVISORY_SH_DROP_MIN, DEBOUNCE_DROP):
                    self.mild_flags.add("fast_drop")
                if self._step_debounce("x_drop", drop_spd > EXTREME_DROP_SPEED_MAX and sh_drop > ADVISORY_SH_DROP_MIN, DEBOUNCE_DROP):
                    if "fast_drop" not in self.extreme_flags:
                        print(f"[SIT-UP FAULT] Slapped back hard onto mat: drop={drop_spd:.1f}°/f, sh_drop={sh_drop:.2f}", flush=True)
                    self.extreme_flags.add("fast_drop")

            # Clean abort without phantom Bad Rep if user stands up off the mat to quit
            if self._step_debounce("stand_abort", stood_up, 3):
                self.state, self.is_ready = "WAITING", False
                self.lying_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = None
                self._clear_baselines()
                self._reset_rep_tracking()
                self.current_feedback = "Stood up. Lie flat sideways on mat with knees bent to resume."
                return self._result("WAITING", 0, self.current_feedback, hip_angle, neck_angle if ear_vis else 0.0)

        # ---------------------------------------------------------
        # 3. STATE MACHINE (NO PING-PONG + CONTINUOUS TURNAROUND)
        # ---------------------------------------------------------
        started_this_frame = False

        if self.state == "LOCKED_FAULT":
            if is_lying:
                self.unlock_frames += 1
                self.cnt["resit"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "BOTTOM", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Keep hands at ears or chest and curl all the way up."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and is_side_active and not stood_up:
                    self.locked_bent_anchor = max(self.locked_bent_anchor, torso_tilt)
                    if self._step_debounce("resit", (self.locked_bent_anchor - torso_tilt) >= LOCKED_BENT_RESIT_DELTA and torso_tilt < ASCENDING_START_TILT_DEG, DEBOUNCE_LOCKED_RESIT):
                        self.locked_bent_anchor = None
                        self._start_new_situp(torso_tilt, hip_angle, landmarks, seed_pre_rep=False)
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, hip_angle, neck_angle if ear_vis else 0.0)

        is_vertical_top = confirmed_low_tilt <= FULL_VERTICAL_MAX_TILT_DEG and confirmed_low_hip <= FULL_COMPRESSION_MAX_HIP_ANGLE

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "BOTTOM", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Tuck chin slightly and curl torso all the way up to vertical!"

        elif self.state == "BOTTOM":
            if not is_side_active or stood_up or knee_angle > ACTIVE_KNEE_MAX_ANGLE or kn.y >= hip.y:
                self.cnt["asc_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES or (stood_up and self.rest_exit_frames >= 4):
                    self.state, self.is_ready = "WAITING", False
                    self.lying_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Stepped away. Lie flat sideways with knees bent to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                # Allow curling up while sideways on mat even if arms drop/throw so arm-cheat BAD REPS are caught cleanly
                if self._step_debounce("asc_start", torso_tilt < ASCENDING_START_TILT_DEG, DEBOUNCE_ASCEND_START):
                    self._start_new_situp(torso_tilt, hip_angle, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Contract abs and curl all the way up until torso is vertical..."

        elif self.state == "ASCENDING" and not started_this_frame:
            if is_vertical_top:
                self.depth_reached, self.state, self.cnt["rev"] = True, "TOP", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Vertical top reached! Unroll spine slowly back down to mat."
            elif self._step_debounce("rev", (torso_tilt - self.min_tilt) > EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP):
                if self.min_tilt <= HALF_SITUP_MAX_TILT_DEG:
                    self.was_half_rep = True
                self.state = "DESCENDING"
                self.max_desc_tilt = self.stall_peak_tilt = torso_tilt
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Incomplete sit-up! Lowering back early..."
                print(f"[SIT-UP FAULT] Early reversal before vertical top: min_tilt={self.min_tilt:.1f}°, min_hip={self.min_hip:.1f}°", flush=True)

        elif self.state == "TOP" and torso_tilt > DESCENDING_START_TILT_DEG and (torso_tilt - self.min_tilt) >= DESCENDING_MIN_RISE_DELTA:
            self.state = "DESCENDING"
            self.max_desc_tilt = self.stall_peak_tilt = torso_tilt
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Unroll spine segment by segment back to the mat..."

        elif self.state == "DESCENDING":
            confirmed_high_tilt = min(torso_tilt, self.prev_tilt) if self.prev_tilt is not None else torso_tilt
            self.max_desc_tilt = max(self.max_desc_tilt, confirmed_high_tilt)
            unrolled_enough = (self.max_desc_tilt - self.min_tilt) >= MIN_DESCENT_FOR_PARTIAL_REP

            if not self.depth_reached and not unrolled_enough and is_vertical_top:
                self.depth_reached, self.was_half_rep, self.state = True, False, "TOP"
                self.stall_frames = self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Vertical top reached! Unroll spine slowly back down to mat."
            else:
                clean_turn = self.max_desc_tilt >= REP_COMPLETE_TILT_DEG and (self.max_desc_tilt - torso_tilt) >= TURNAROUND_CURL_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                rebound_cond = unrolled_enough and PARTIAL_BOTTOM_REBOUND_MIN_TILT <= self.max_desc_tilt < REP_COMPLETE_TILT_DEG and (self.max_desc_tilt - torso_tilt) > PARTIAL_BOTTOM_REBOUND_DELTA
                if self._step_debounce("rebound", rebound_cond, DEBOUNCE_BOTTOM_REBOUND):
                    self.full_return_bottom = False

                if unrolled_enough and torso_tilt < REP_COMPLETE_TILT_DEG and not clean_turn:
                    if torso_tilt >= self.stall_peak_tilt + DESCENDING_STALL_PROGRESS_DEG:
                        self.stall_peak_tilt, self.stall_frames = torso_tilt, 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= DESCENDING_STALL_FRAMES:
                            self.full_return_bottom = False
                else:
                    self.stall_frames, self.stall_peak_tilt = 0, torso_tilt

        if self.rep_started and not started_this_frame and self.state in ("ASCENDING", "TOP", "DESCENDING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        if self.state in ("BOTTOM", "ASCENDING", "TOP", "DESCENDING"):
            self.prev_tilt, self.prev_hip, self.prev_sh_y = torso_tilt, hip_angle, sh.y
        else:
            self.prev_tilt = self.prev_hip = self.prev_sh_y = None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_mat = self._step_debounce("complete", self.rep_started and not started_this_frame and torso_tilt >= REP_COMPLETE_TILT_DEG, DEBOUNCE_COMPLETE)
        turned_mat = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_return_bottom) and self.cnt.get("rebound", 0) >= DEBOUNCE_BOTTOM_REBOUND
        stalled = (not self.full_return_bottom) and self.stall_frames >= DESCENDING_STALL_FRAMES

        if self.rep_started and not started_this_frame and self.state in ("DESCENDING", "TOP", "ASCENDING") and (returned_mat or turned_mat or rebounded or stalled):
            if not self._is_real_attempt() and self.is_side_view and self.arms_in_position and self.full_return_bottom:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                self.state = "BOTTOM"
                return self._result("BOTTOM", 100, self.current_feedback, hip_angle, neck_angle if ear_vis else 0.0)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Lie sideways to camera! Return to start to reset."
            elif not self.arms_in_position:
                reason = "Bad rep: Keep hands at ears or across chest! Do not throw arms or push off floor."
            elif not self.knees_stayed_bent:
                reason = "Bad rep: Keep your knees bent at ~90°! Do not kick legs straight."
            elif (self.was_half_rep or not self.depth_reached) and not self.full_return_bottom:
                reason = "Bad rep: Half rep and did not unroll back to mat! Use full range of motion."
            elif self.was_half_rep or not self.depth_reached:
                reason = (
                    "Bad rep: Half rep! Curl all the way up until your torso is vertical."
                    if self.min_tilt <= HALF_SITUP_MAX_TILT_DEG
                    else "Bad rep: Sit-up was too shallow! Curl chest all the way to your thighs."
                )
            elif not self.full_return_bottom:
                reason = "Bad rep: Unroll your shoulders all the way back to the mat!"
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged body swing or sit-up breakdown.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + self.half_reps + 1
            lost_profile = not self.is_side_view
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[SIT-UP REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"min_hip={self.min_hip:.1f}°, min_tilt={self.min_tilt:.1f}°, foot_lift={self.max_foot_lift:.2f}",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great Sit-Up! Clean vertical curl and controlled unroll.")
                print(
                    f"[SIT-UP REP #{rep_num} -> GOOD REP] {ml_str} | min_hip={self.min_hip:.1f}°, "
                    f"min_tilt={self.min_tilt:.1f}°, foot_lift={self.max_foot_lift:.2f}",
                    flush=True,
                )

            # Never lock out continuous sets on form/ROM/arm/foot faults; only lock if side view was lost or half-up stall
            self.pre_rep_buffer.clear()
            if lost_profile or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = torso_tilt if (stalled and not lost_profile) else None
                self._reset_rep_tracking()
            elif (turned_mat or (reason is not None and rebounded)) and is_side_active and not stood_up:
                self._start_new_situp(torso_tilt, hip_angle, landmarks, seed_pre_rep=False)
                self.prev_tilt, self.prev_hip, self.prev_sh_y = torso_tilt, hip_angle, sh.y
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "BOTTOM", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "BOTTOM" else int(max(0.0, min(1.0, (90.0 - torso_tilt) / 65.0)) * 100)
        if not self.is_side_view: score -= 35
        if not self.arms_in_position: score -= 35
        if not self.knees_stayed_bent: score -= 30
        if not self.full_return_bottom: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if (self.was_half_rep or not self.depth_reached) and self.state == "DESCENDING": score -= 30

        return self._result(self.state, max(0, score), self.current_feedback, hip_angle, neck_angle if ear_vis else 0.0, self.depth_reached)
