import math
import os
from collections import deque
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import mediapipe as mp
from core.kinematics import calculate_angle

# 1. Setup & Kickback-Pose Identity Guard
SETUP_MAX_SIDE_SPAN_RATIO = 0.45
ACTIVE_MAX_SIDE_SPAN_RATIO = 0.56
SETUP_MIN_TORSO_TILT_DEG = 30.0
ACTIVE_MIN_TORSO_TILT_DEG = 22.0
SETUP_TORSO_MAX_ANGLE = 152.0
ACTIVE_TORSO_MAX_ANGLE = 158.0
SETUP_ELBOW_MIN_ANGLE = 45.0
SETUP_ELBOW_MAX_ANGLE = 118.0
SETUP_UPPER_ARM_MAX_ANGLE = 52.0
SETUP_MIN_WRIST_BELOW_ELBOW = 0.02
SETUP_MAX_SETTLE_VELOCITY = 0.040
SETUP_MIN_READY_FRAMES = 6
UNLOCK_RESET_FRAMES = 4
MIN_VISIBILITY = 0.35
KNEE_VISIBILITY = 0.45
OUT_OF_VIEW_RESET_FRAMES = 15
REST_EXIT_FRAMES = 14
PRE_REP_FRAMES = 5

# 2. Form Diagnostics & Extreme Safety Nets
ADVISORY_UPPER_ARM_DROP_ANGLE = 40.0
EXTREME_UPPER_ARM_DROP_ANGLE = 64.0
ADVISORY_ELBOW_DROP_DELTA = 0.14
EXTREME_ELBOW_DROP_DELTA = 0.30
ADVISORY_ELBOW_HIKE_ANGLE = 45.0
EXTREME_ELBOW_HIKE_RATIO = 0.22
ADVISORY_TORSO_HEAVE_DEG = 15.0
EXTREME_TORSO_HEAVE_DEG = 26.0
ADVISORY_DROP_SPEED_MAX = 26.0
MIN_LOCKOUT_WRIST_BACK_RATIO = 0.05

# 3. Kickback ROM, Half-Rep & Continuous Turnaround Thresholds
EXTEND_START_REL_DELTA = 14.0
EXTEND_START_ABS_ANGLE = 122.0
EXTEND_START_CLEARANCE_DEG = 6.0
DEBOUNCE_EXTEND_START = 3
MIN_VALID_REP_ELBOW_GAIN = 20.0
MIN_ATTEMPT_PEAK_ANGLE = 130.0
MIN_ATTEMPT_FRAMES = 6
FULL_LOCKOUT_MIN_ANGLE = 150.0
HALF_EXT_THRESHOLD_ANGLE = 130.0
RETURNING_START_DELTA = 10.0
EARLY_REVERSAL_DELTA = 10.0
DEBOUNCE_HALF_REP = 3
REP_COMPLETE_ELBOW_ANGLE = 114.0
RETURN_MARGIN_DEG = 12.0
DEBOUNCE_COMPLETE = 2
TURNAROUND_RISE_DELTA = 10.0
DEBOUNCE_TURNAROUND = 2
MIN_RETURN_FOR_PARTIAL_REP = 16.0
PARTIAL_RETURN_MAX_ANGLE = 138.0
PARTIAL_RETURN_REBOUND_DELTA = 12.0
DEBOUNCE_RETURN_REBOUND = 3
RETURNING_STALL_FRAMES = 26
RETURNING_STALL_PROGRESS_DEG = 4.0
LOCKED_REKICK_DELTA = 14.0
DEBOUNCE_LOCKED_REKICK = 3

# 4. ST-GCN Settings & Feedback Lookup Tables
ML_FAULT_CONFIDENCE_THRESHOLD = 0.65
MIN_STGCN_REP_FRAMES = 4
SEQUENCE_LENGTH = 30
KICKBACK_MASKED_JOINTS = (0, 12, 13, 14, 15, 16, 17, 18, 19)
LR_SWAP_PAIRS = ((4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19), (21, 23), (22, 24))
POST_REP_FEEDBACK_FRAMES = 40

ML_ENRICH = (
    ("elbow_drop", "Bad rep: AI flagged elbow dropping! Keep upper arm pinned along your ribs."),
    ("elbow_hike", "Bad rep: AI flagged elbow hiking above your back! Keep upper arm steady."),
    ("torso_heave", "Bad rep: AI flagged torso swinging! Brace core without heaving chest."),
)
EXTREME_SAFETY = (
    ("elbow_drop", "Bad rep: Elbow dropped way down! Keep upper arm pinned high by your ribs."),
    ("elbow_hike", "Bad rep: Elbow hiked way past your back! Keep upper arm parallel to torso."),
    ("torso_heave", "Bad rep: Severe torso heave! Keep your chest still and isolate triceps."),
)
GOOD_REMINDERS = (
    ("elbow_drop", "Good rep! Reminder: Keep your elbow pinned slightly higher along your ribs."),
    ("elbow_hike", "Good rep! Reminder: Keep upper arm parallel to torso without hiking elbow."),
    ("torso_heave", "Good rep! Reminder: Brace your core to avoid slight torso bobbing."),
    ("fast_return", "Good rep! Reminder: Lower the dumbbell slower back to 90° with control."),
)


def _ema(prev, val, alpha=0.10):
    return val if prev is None else (1.0 - alpha) * prev + alpha * val


class DumbbellKickbackTracker:
    def __init__(self):
        self.state = "WAITING"
        self.good_reps = self.bad_reps = self.half_reps = 0
        self.is_ready = False
        self.active_side = self.locked_bent_anchor = None
        self.post_rep_timer = self.setup_frames = self.unlock_frames = 0
        self.out_of_view_frames = self.rest_exit_frames = 0
        self.last_ml_bad_prob = self.last_ml_good_prob = None
        self.current_feedback = "Hinge forward sideways, pin elbow to ribs, let hand hang straight down"
        self.mp_pose = mp.solutions.pose
        self.pre_rep_buffer = deque(maxlen=PRE_REP_FRAMES)

        self._clear_baselines()
        self._reset_rep_tracking()

        self.interpreter = None
        resolved = os.path.join("models", "tflite", "st_gcn_dumbbell_kickback.tflite")
        if os.path.exists(resolved):
            try:
                self.interpreter = Interpreter(model_path=resolved)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[DUMBBELL KICKBACK ST-GCN] Loaded {resolved} | input={self.input_details[0]['shape']} output={self.output_details[0]['shape']}", flush=True)
            except Exception as exc:
                print(f"[DUMBBELL KICKBACK ERROR] Failed to load {resolved}: {exc}", flush=True)
                self.interpreter = None
        else:
            print(f"[DUMBBELL KICKBACK ST-GCN] Model not found at {resolved}; running kinematics only.", flush=True)

    def _clear_baselines(self):
        self.base_cocked_elbow = self.base_torso_tilt = self.base_elbow_rel_y = None
        self.prev_setup_wrist = self.prev_setup_elbow = None
        self.pre_rep_buffer.clear()

    def _reset_rep_tracking(self):
        self.rep_started = self.target_reached = self.half_ext_reached = self.kicked_backward = False
        self.full_return_bottom = self.is_side_view = self.torso_hinged = self.no_curl_cheat = self.ml_ok = True
        self.rep_start_elbow = self.base_cocked_elbow if self.base_cocked_elbow is not None else 95.0
        self.max_extension = self.max_upper_arm = self.max_elbow_drop = self.max_torso_heave = self.return_base_elbow = 0.0
        self.min_return_elbow = self.stall_trough_elbow = 180.0
        self.stall_frames = 0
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
        if self.target_reached:
            return True
        return (
            self.max_extension >= MIN_ATTEMPT_PEAK_ANGLE
            and (self.max_extension - self.rep_start_elbow) >= MIN_VALID_REP_ELBOW_GAIN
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

        # Side-view far-arm occlusion guard: mirror near elbow/wrist/hands when far side is occluded behind torso
        for l_ntu, r_ntu, l_mp, r_mp in ((5, 9, 13, 14), (6, 10, 15, 16)):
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
        """Canonical 2D sagittal upper-body normalization (pre-mask 90th-pct torso scale, Z=0, mirror-invariant, clipped ±5.0) matching prepare_raw_video.py."""
        idx = np.linspace(0, len(rep_frames) - 1, SEQUENCE_LENGTH, dtype=int)
        seq = np.array([rep_frames[i] for i in idx], dtype=np.float32)

        sh_dx = float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
        head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
        cue = sh_dx if abs(sh_dx) >= 0.02 else head_dx
        facing_sign = 1.0 if cue >= 0.0 else -1.0
        if facing_sign < 0.0:
            for l_i, r_i in LR_SWAP_PAIRS:
                tmp = seq[:, l_i, :].copy()
                seq[:, l_i, :] = seq[:, r_i, :]
                seq[:, r_i, :] = tmp

        # Compute 2D torso scale BEFORE masking hips/legs
        torso_lens = np.linalg.norm(seq[:, 0, :2] - seq[:, 2, :2], axis=1)
        scale = max(float(np.percentile(torso_lens, 90)), 0.05)

        seq[:, KICKBACK_MASKED_JOINTS, :] = 0.0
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
            print(f"[DUMBBELL KICKBACK ST-GCN] {tag} ({len(self.frame_buffer)} frames): p_bad={p_bad:.3f}, p_good={p_good:.3f}", flush=True)
            return p_bad, p_good
        except Exception as exc:
            print(f"[DUMBBELL KICKBACK ERROR] _evaluate_rep_with_stgcn: {exc}", flush=True)
            return None, None

    def _start_new_kickback(self, elbow, uarm, landmarks, seed_pre_rep=True):
        prior_elbow = self.prev_elbow
        seed_frames = list(self.pre_rep_buffer) if seed_pre_rep else []
        self._reset_rep_tracking()
        self.prev_elbow = prior_elbow
        self.state, self.rep_started = "EXTENDING", True
        self.rep_start_elbow = min(
            self.base_cocked_elbow if self.base_cocked_elbow is not None else elbow,
            prior_elbow if prior_elbow is not None else elbow,
        )
        self.max_extension, self.max_upper_arm = elbow, uarm
        self.frame_buffer.extend(seed_frames)
        self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

    def _result(self, state, form_score, feedback, elbow=0.0, torso_angle=0.0, depth=False):
        return {
            "exercise": "Dumbbell Kickback",
            "state": state,
            "good_reps": self.good_reps,
            "bad_reps": self.bad_reps,
            "half_reps": self.half_reps,
            "total_reps": self.good_reps + self.bad_reps + self.half_reps,
            "form_score": form_score,
            "feedback": feedback,
            "elbow_angle": round(elbow, 1),
            "torso_angle": round(torso_angle, 1),
            "depth_reached": depth,
            "ml_bad_prob": self.last_ml_bad_prob,
            "ml_good_prob": self.last_ml_good_prob,
        }

    def process_frame(self, landmarks):
        PL = self.mp_pose.PoseLandmark
        l_core = (landmarks[PL.LEFT_SHOULDER.value], landmarks[PL.LEFT_ELBOW.value], landmarks[PL.LEFT_WRIST.value], landmarks[PL.LEFT_HIP.value])
        r_core = (landmarks[PL.RIGHT_SHOULDER.value], landmarks[PL.RIGHT_ELBOW.value], landmarks[PL.RIGHT_WRIST.value], landmarks[PL.RIGHT_HIP.value])
        l_sh, r_sh = l_core[0], r_core[0]
        l_kn, r_kn = landmarks[PL.LEFT_KNEE.value], landmarks[PL.RIGHT_KNEE.value]
        l_vis_min, r_vis_min = min(p.visibility for p in l_core), min(p.visibility for p in r_core)

        if self.post_rep_timer > 0:
            self.post_rep_timer -= 1

        # Out-of-view debounce: survives brief MediaPipe blinks without wiping frame_buffer
        if max(l_vis_min, r_vis_min) < MIN_VISIBILITY:
            self.out_of_view_frames += 1
            self.prev_elbow = self.prev_setup_wrist = self.prev_setup_elbow = None
            self.cnt["ext_start"] = 0
            if self.out_of_view_frames >= OUT_OF_VIEW_RESET_FRAMES:
                if self.rep_started and self._is_real_attempt() and (self.is_side_view or self.target_reached) and (self.torso_hinged or self.target_reached):
                    p_bad, p_good = self._evaluate_rep_with_stgcn()
                    ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
                    self.bad_reps += 1
                    self.current_feedback = "Bad rep: Finish returning forearm to 90° before stepping out of view!"
                    print(f"[DUMBBELL KICKBACK REP #{self.good_reps + self.bad_reps} -> BAD REP] Reason: {self.current_feedback} | {ml_str}", flush=True)
                    self.post_rep_timer = POST_REP_FEEDBACK_FRAMES
                self.state, self.is_ready = "WAITING", False
                self.setup_frames = self.unlock_frames = self.rest_exit_frames = 0
                self.locked_bent_anchor = self.active_side = None
                self._clear_baselines()
                self._reset_rep_tracking()
            return self._result("WAITING", 0, self.current_feedback if self.post_rep_timer > 0 else "Show full side profile hinged forward")

        self.out_of_view_frames = 0

        # Active-side lock
        if not self.rep_started or self.active_side is None:
            new_side = "RIGHT" if sum(p.visibility for p in r_core) > sum(p.visibility for p in l_core) else "LEFT"
            if self.active_side is not None and new_side != self.active_side:
                self.prev_setup_wrist = self.prev_setup_elbow = None
            self.active_side = new_side
        elif self.active_side == "RIGHT" and r_vis_min < MIN_VISIBILITY and l_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_elbow = "LEFT", None
            self.prev_setup_wrist = self.prev_setup_elbow = None
        elif self.active_side == "LEFT" and l_vis_min < MIN_VISIBILITY and r_vis_min >= MIN_VISIBILITY:
            self.active_side, self.prev_elbow = "RIGHT", None
            self.prev_setup_wrist = self.prev_setup_elbow = None

        (sh, el, wr, hip), kn = (r_core, r_kn) if self.active_side == "RIGHT" else (l_core, l_kn)

        # Core side-view kinematics
        elbow = calculate_angle(sh, el, wr)
        upper_arm_angle = calculate_angle(hip, sh, el)
        torso_len = max(math.hypot(sh.x - hip.x, sh.y - hip.y), 0.20)
        span_ratio = abs(l_sh.x - r_sh.x) / torso_len
        is_side_setup = span_ratio <= SETUP_MAX_SIDE_SPAN_RATIO
        is_side_active = span_ratio <= ACTIVE_MAX_SIDE_SPAN_RATIO

        torso_tilt = math.degrees(math.atan2(abs(sh.x - hip.x), max(abs(hip.y - sh.y), 1e-6)))
        kn_in_frame = kn.visibility >= KNEE_VISIBILITY and 0.0 <= kn.y <= 1.05
        torso_angle = calculate_angle(sh, hip, kn) if kn_in_frame else max(0.0, 180.0 - torso_tilt)
        is_hinged_setup = torso_tilt >= SETUP_MIN_TORSO_TILT_DEG and (not kn_in_frame or torso_angle <= SETUP_TORSO_MAX_ANGLE)
        is_hinged_active = torso_tilt >= ACTIVE_MIN_TORSO_TILT_DEG and (not kn_in_frame or torso_angle <= ACTIVE_TORSO_MAX_ANGLE)

        forearm_len = max(math.hypot(wr.x - el.x, wr.y - el.y), 0.10)
        forearm_hanging = ((wr.y - el.y) / forearm_len) >= SETUP_MIN_WRIST_BELOW_ELBOW
        back_dir = 1.0 if (hip.x - sh.x) >= 0 else -1.0
        wrist_back_ratio = ((wr.x - sh.x) * back_dir) / torso_len
        elbow_rel_y = (el.y - sh.y) / torso_len
        elbow_drop_delta = max(0.0, elbow_rel_y - self.base_elbow_rel_y) if self.base_elbow_rel_y is not None else 0.0
        elbow_hike_ratio = (min(sh.y, hip.y) - el.y) / torso_len
        torso_heave = abs(torso_tilt - self.base_torso_tilt) if self.base_torso_tilt is not None else 0.0
        confirmed_high_elbow = min(elbow, self.prev_elbow) if (self.rep_started and self.prev_elbow is not None) else elbow

        if self.prev_setup_wrist is not None and self.prev_setup_elbow is not None:
            wr_vel = math.hypot(wr.x - self.prev_setup_wrist[0], wr.y - self.prev_setup_wrist[1]) / torso_len
            el_vel = math.hypot(el.x - self.prev_setup_elbow[0], el.y - self.prev_setup_elbow[1]) / torso_len
            settled = wr_vel <= SETUP_MAX_SETTLE_VELOCITY and el_vel <= SETUP_MAX_SETTLE_VELOCITY
        else:
            settled = False
        self.prev_setup_wrist, self.prev_setup_elbow = (wr.x, wr.y), (el.x, el.y)

        # ---------------------------------------------------------
        # 1. SETUP GUARD (Side View + Hinged + Pinned Upper Arm + Hanging Forearm + Settled)
        # ---------------------------------------------------------
        return_thresh = max(REP_COMPLETE_ELBOW_ANGLE, min(SETUP_ELBOW_MAX_ANGLE, self.base_cocked_elbow + RETURN_MARGIN_DEG)) if self.base_cocked_elbow is not None else REP_COMPLETE_ELBOW_ANGLE
        is_returned_cocked = elbow <= return_thresh and wr.y > el.y
        is_in_hinge = (
            is_side_setup and is_hinged_setup and forearm_hanging
            and upper_arm_angle <= SETUP_UPPER_ARM_MAX_ANGLE
            and SETUP_ELBOW_MIN_ANGLE <= elbow <= SETUP_ELBOW_MAX_ANGLE
        )

        if is_in_hinge:
            self.setup_frames = (self.setup_frames + 1) if (self.is_ready or settled) else max(0, self.setup_frames - 1)
            at_rest = self.state in ("WAITING", "READY") and elbow <= return_thresh
            if not self.rep_started and (not self.is_ready or (at_rest and settled)):
                self.base_cocked_elbow = _ema(self.base_cocked_elbow, elbow, 0.12)
                self.base_torso_tilt = _ema(self.base_torso_tilt, torso_tilt, 0.12)
                self.base_elbow_rel_y = _ema(self.base_elbow_rel_y, elbow_rel_y, 0.12)
            if self.setup_frames >= SETUP_MIN_READY_FRAMES:
                self.is_ready = True
        else:
            self.setup_frames = max(0, self.setup_frames - 1)

        if not self.is_ready and self.state != "LOCKED_FAULT":
            self.state = "WAITING"
            self.frame_buffer.clear()
            if not is_side_setup:
                fb = "Turn sideways to camera"
            elif not is_hinged_setup:
                fb = "Hinge forward at hips (~45°)"
            elif upper_arm_angle > SETUP_UPPER_ARM_MAX_ANGLE:
                fb = "Pin upper arm up against ribs"
            elif not forearm_hanging:
                fb = "Let hand hang straight down vertically under elbow"
            else:
                fb = "Hold position steady to start..."
            return self._result("WAITING", 0, fb, elbow, torso_angle)

        # ---------------------------------------------------------
        # 2. ACTIVE-REP IDENTITY GUARDS & NON-MUTING DIAGNOSTICS
        # ---------------------------------------------------------
        if self.rep_started and self.state in ("EXTENDING", "LOCKED", "RETURNING"):
            self.max_extension = max(self.max_extension, confirmed_high_elbow)
            self.max_upper_arm = max(self.max_upper_arm, upper_arm_angle)
            self.max_elbow_drop = max(self.max_elbow_drop, elbow_drop_delta)
            self.max_torso_heave = max(self.max_torso_heave, torso_heave)
            if wrist_back_ratio >= MIN_LOCKOUT_WRIST_BACK_RATIO:
                self.kicked_backward = True

            if self._step_debounce("side", not is_side_active, 4):
                if self.is_side_view:
                    print(f"[DUMBBELL KICKBACK FAULT] Lost side view: ratio={span_ratio:.2f}", flush=True)
                self.is_side_view = False

            if self._step_debounce("hinge", not is_hinged_active, 4):
                if self.torso_hinged:
                    print(f"[DUMBBELL KICKBACK FAULT] Stood up out of hinge: tilt={torso_tilt:.1f}°, torso={torso_angle:.1f}°", flush=True)
                self.torso_hinged = False

            is_curling = (wr.y < el.y - 0.04 * torso_len) and elbow < 120.0 and wrist_back_ratio < 0.0
            if self._step_debounce("curl", is_curling, 3):
                if self.no_curl_cheat:
                    print(f"[DUMBBELL KICKBACK FAULT] Curling forward instead of kicking back: elbow={elbow:.1f}°", flush=True)
                self.no_curl_cheat = False

            mild_drop = (upper_arm_angle > ADVISORY_UPPER_ARM_DROP_ANGLE and el.y > sh.y) or elbow_drop_delta > ADVISORY_ELBOW_DROP_DELTA
            severe_drop = (upper_arm_angle > EXTREME_UPPER_ARM_DROP_ANGLE and el.y > sh.y) or elbow_drop_delta > EXTREME_ELBOW_DROP_DELTA
            if self._step_debounce("m_drop", mild_drop, 4): self.mild_flags.add("elbow_drop")
            if self._step_debounce("x_drop", severe_drop, 5): self.extreme_flags.add("elbow_drop")

            mild_hike = (upper_arm_angle > ADVISORY_ELBOW_HIKE_ANGLE and el.y < sh.y) or elbow_hike_ratio > 0.12
            if self._step_debounce("m_hike", mild_hike, 4): self.mild_flags.add("elbow_hike")
            if self._step_debounce("x_hike", elbow_hike_ratio > EXTREME_ELBOW_HIKE_RATIO, 5): self.extreme_flags.add("elbow_hike")

            if self._step_debounce("m_heave", torso_heave > ADVISORY_TORSO_HEAVE_DEG, 4): self.mild_flags.add("torso_heave")
            if self._step_debounce("x_heave", torso_heave > EXTREME_TORSO_HEAVE_DEG, 5): self.extreme_flags.add("torso_heave")

            if self.state == "RETURNING" and self.prev_elbow is not None:
                if self._step_debounce("fast_ret", (self.prev_elbow - elbow) > ADVISORY_DROP_SPEED_MAX, 3):
                    self.mild_flags.add("fast_return")

        # ---------------------------------------------------------
        # 3. STATE MACHINE (NO PING-PONG + CONTINUOUS TURNAROUND)
        # ---------------------------------------------------------
        started_this_frame = False
        start_elbow_thresh = max(
            EXTEND_START_ABS_ANGLE,
            return_thresh + EXTEND_START_CLEARANCE_DEG,
            (self.base_cocked_elbow + EXTEND_START_REL_DELTA) if self.base_cocked_elbow is not None else EXTEND_START_ABS_ANGLE,
        )
        initiated_kickback = is_side_active and is_hinged_active and elbow >= start_elbow_thresh

        if self.state == "LOCKED_FAULT":
            if is_in_hinge:
                self.unlock_frames += 1
                self.cnt["rekick"] = 0
                if self.unlock_frames >= UNLOCK_RESET_FRAMES:
                    self.state, self.unlock_frames, self.locked_bent_anchor = "READY", 0, None
                    self._reset_rep_tracking()
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Reset complete! Pin elbow to ribs and extend back."
            else:
                self.unlock_frames = 0
                if self.locked_bent_anchor is not None and is_side_active and is_hinged_active:
                    self.locked_bent_anchor = min(self.locked_bent_anchor, elbow)
                    if self._step_debounce("rekick", (elbow - self.locked_bent_anchor) >= LOCKED_REKICK_DELTA, DEBOUNCE_LOCKED_REKICK):
                        self.locked_bent_anchor = None
                        self._start_new_kickback(elbow, upper_arm_angle, landmarks, seed_pre_rep=False)
                        started_this_frame = True
            if not started_this_frame:
                return self._result(self.state, 0, self.current_feedback, elbow, torso_angle)

        is_full_lockout = confirmed_high_elbow >= FULL_LOCKOUT_MIN_ANGLE and wrist_back_ratio >= MIN_LOCKOUT_WRIST_BACK_RATIO

        if self.state == "WAITING" and self.is_ready:
            self.state, self.rest_exit_frames = "READY", 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Extend your forearm straight back!"

        elif self.state == "READY":
            if not (is_side_active and is_hinged_active):
                self.cnt["ext_start"] = 0
                self.rest_exit_frames += 1
                if self.rest_exit_frames >= REST_EXIT_FRAMES:
                    self.state, self.is_ready = "WAITING", False
                    self.setup_frames = self.rest_exit_frames = 0
                    self._clear_baselines()
                    self._reset_rep_tracking()
                    self.current_feedback = "Stepped out of hinge. Bend forward sideways with arm at 90° to resume."
            else:
                self.rest_exit_frames = 0
                self.pre_rep_buffer.append(self._mediapipe_to_ntu25(landmarks))
                if self._step_debounce("ext_start", initiated_kickback, DEBOUNCE_EXTEND_START):
                    self._start_new_kickback(elbow, upper_arm_angle, landmarks, seed_pre_rep=True)
                    started_this_frame = True
                    if self.post_rep_timer == 0:
                        self.current_feedback = "Lock arm straight back and squeeze triceps..."

        elif self.state == "EXTENDING" and not started_this_frame:
            if is_full_lockout:
                self.target_reached, self.kicked_backward, self.state, self.cnt["rev"] = True, True, "LOCKED", 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full triceps contraction! Lower under control."
            elif self._step_debounce("rev", (self.max_extension - elbow) >= EARLY_REVERSAL_DELTA, DEBOUNCE_HALF_REP):
                if self.max_extension >= HALF_EXT_THRESHOLD_ANGLE:
                    self.half_ext_reached = True
                self.state, self.return_base_elbow = "RETURNING", self.max_extension
                self.min_return_elbow = self.stall_trough_elbow = elbow
                self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Incomplete extension! Returning forearm early..."
                print(f"[DUMBBELL KICKBACK FAULT] Early return before lockout: max_elbow={self.max_extension:.1f}°", flush=True)

        elif self.state == "LOCKED" and (self.max_extension - elbow) >= RETURNING_START_DELTA:
            self.state, self.return_base_elbow = "RETURNING", self.max_extension
            self.min_return_elbow = self.stall_trough_elbow = elbow
            self.stall_frames = self.cnt["turn"] = self.cnt["rebound"] = 0
            if self.post_rep_timer == 0:
                self.current_feedback = "Control the weight back to 90°..."

        elif self.state == "RETURNING":
            self.min_return_elbow = min(self.min_return_elbow, elbow)
            returned_enough = (self.return_base_elbow - self.min_return_elbow) >= MIN_RETURN_FOR_PARTIAL_REP
            if not self.target_reached and not returned_enough and is_full_lockout:
                self.target_reached, self.half_ext_reached, self.kicked_backward = True, False, True
                self.state, self.stall_frames = "LOCKED", 0
                self.cnt["rev"] = self.cnt["turn"] = self.cnt["rebound"] = 0
                if self.post_rep_timer == 0:
                    self.current_feedback = "Full triceps contraction! Lower under control."
            else:
                clean_turn = self.min_return_elbow <= return_thresh and (elbow - self.min_return_elbow) >= TURNAROUND_RISE_DELTA
                self._step_debounce("turn", clean_turn, DEBOUNCE_TURNAROUND)

                rebound_cond = returned_enough and return_thresh < self.min_return_elbow <= PARTIAL_RETURN_MAX_ANGLE and (elbow - self.min_return_elbow) >= PARTIAL_RETURN_REBOUND_DELTA
                if self._step_debounce("rebound", rebound_cond, DEBOUNCE_RETURN_REBOUND):
                    self.full_return_bottom = False

                if returned_enough and not is_returned_cocked and not clean_turn:
                    if elbow <= self.stall_trough_elbow - RETURNING_STALL_PROGRESS_DEG:
                        self.stall_trough_elbow, self.stall_frames = elbow, 0
                    else:
                        self.stall_frames += 1
                        if self.stall_frames >= RETURNING_STALL_FRAMES:
                            self.full_return_bottom = False
                else:
                    self.stall_frames, self.stall_trough_elbow = 0, elbow

        if self.rep_started and not started_this_frame and self.state in ("EXTENDING", "LOCKED", "RETURNING"):
            self.frame_buffer.append(self._mediapipe_to_ntu25(landmarks))

        self.prev_elbow = elbow if self.state in ("READY", "EXTENDING", "LOCKED", "RETURNING") else None

        # ---------------------------------------------------------
        # 4. REP COMPLETION & HYBRID EVALUATION
        # ---------------------------------------------------------
        returned_cocked = self._step_debounce("complete", self.rep_started and not started_this_frame and is_returned_cocked, DEBOUNCE_COMPLETE)
        turned_bottom = self.cnt.get("turn", 0) >= DEBOUNCE_TURNAROUND
        rebounded = (not self.full_return_bottom) and self.cnt.get("rebound", 0) >= DEBOUNCE_RETURN_REBOUND
        stalled = (not self.full_return_bottom) and self.stall_frames >= RETURNING_STALL_FRAMES

        if self.rep_started and not started_this_frame and self.state in ("RETURNING", "LOCKED", "EXTENDING") and (returned_cocked or turned_bottom or rebounded or stalled):
            if not self._is_real_attempt() and self.no_curl_cheat:
                self._reset_rep_tracking()
                self.pre_rep_buffer.clear()
                if is_side_active and is_hinged_active:
                    self.state = "READY"
                    return self._result("READY", 100, self.current_feedback, elbow, torso_angle)
                self.state, self.is_ready, self.setup_frames = "WAITING", False, 0
                self._clear_baselines()
                return self._result("WAITING", 0, "Bend forward sideways with arm at 90° to resume.", elbow, torso_angle)

            p_bad, p_good = self._evaluate_rep_with_stgcn()
            ml_str = f"stgcn_bad={p_bad:.2f}, stgcn_good={p_good:.2f}" if p_bad is not None else "stgcn=OFF"
            reason = None

            if not self.is_side_view:
                reason = "Bad rep: Stand sideways to the camera! Reset in hinge."
            elif not self.no_curl_cheat:
                reason = "Bad rep: Do not curl forward! Kick your arm straight back behind you."
            elif not self.torso_hinged:
                reason = "Bad rep: Stay hinged forward! Do not stand upright to swing."
            elif "elbow_drop" in self.extreme_flags and self.max_extension >= FULL_LOCKOUT_MIN_ANGLE:
                reason = "Bad rep: Elbow dropped way down! Keep upper arm pinned high by your ribs."
            elif not self.kicked_backward and self.max_extension >= FULL_LOCKOUT_MIN_ANGLE:
                reason = "Bad rep: Extend your arm backward behind your body, not forward!"
            elif not self.target_reached and not self.full_return_bottom:
                reason = "Bad rep: Half kickback and incomplete return! Lock out fully and return to 90°."
            elif not self.target_reached:
                reason = (
                    "Bad rep: Half rep! Extend your arm all the way back to full lockout."
                    if (self.max_extension >= HALF_EXT_THRESHOLD_ANGLE or self.half_ext_reached)
                    else "Bad rep: Movement was too shallow! Kick forearm straight back."
                )
            elif not self.full_return_bottom:
                reason = "Bad rep: Lower your forearm all the way back to 90° between reps!"
            elif not self.ml_ok:
                reason = next((msg for k, msg in ML_ENRICH if k in self.mild_flags), "Bad rep: AI flagged elbow swing or triceps kickback breakdown.")
            elif self.extreme_flags:
                reason = next(msg for k, msg in EXTREME_SAFETY if k in self.extreme_flags)

            rep_num = self.good_reps + self.bad_reps + 1
            lost_setup = (not self.is_side_view) or (not self.torso_hinged)
            if reason is not None:
                self.bad_reps += 1
                self.current_feedback = reason
                print(
                    f"[DUMBBELL KICKBACK REP #{rep_num} -> BAD REP] Reason: {reason} | {ml_str} | "
                    f"max_elbow={self.max_extension:.1f}°, max_uarm={self.max_upper_arm:.1f}°, "
                    f"el_drop={self.max_elbow_drop:.2f}, heave={self.max_torso_heave:.1f}°",
                    flush=True,
                )
            else:
                self.good_reps += 1
                self.current_feedback = next((msg for k, msg in GOOD_REMINDERS if k in self.mild_flags), "Great Dumbbell Kickback! Clean triceps lockout and elbow isolation.")
                print(
                    f"[DUMBBELL KICKBACK REP #{rep_num} -> GOOD REP] {ml_str} | max_elbow={self.max_extension:.1f}°, "
                    f"max_uarm={self.max_upper_arm:.1f}°, el_drop={self.max_elbow_drop:.2f}, heave={self.max_torso_heave:.1f}°",
                    flush=True,
                )

            # Never lock out continuous sets on normal form/ROM faults; only lock if side view/hinge was lost or mid-air stall
            self.pre_rep_buffer.clear()
            if lost_setup or stalled:
                self.state, self.unlock_frames = "LOCKED_FAULT", 0
                self.locked_bent_anchor = elbow if (stalled and not lost_setup) else None
                self._reset_rep_tracking()
            elif (turned_bottom or (reason is not None and rebounded)) and is_side_active and is_hinged_active:
                self._start_new_kickback(elbow, upper_arm_angle, landmarks, seed_pre_rep=False)
                self.prev_elbow = elbow
            else:
                self.state, self.unlock_frames, self.locked_bent_anchor = "READY", 0, None
                self._reset_rep_tracking()

            self.post_rep_timer = POST_REP_FEEDBACK_FRAMES

        # Dynamic Form Score
        score = 100 if self.state == "READY" else int(60 + max(0.0, min(1.0, (elbow - REP_COMPLETE_ELBOW_ANGLE) / 45.0)) * 40)
        if not self.is_side_view: score -= 35
        if not self.no_curl_cheat: score -= 35
        if not self.torso_hinged: score -= 35
        if not self.full_return_bottom: score -= 25
        if not self.ml_ok: score -= 35
        score -= 25 * len(self.extreme_flags) + 8 * len(self.mild_flags - self.extreme_flags)
        if not self.target_reached and self.state == "RETURNING": score -= 30

        return self._result(self.state, max(0, score), self.current_feedback, elbow, torso_angle, self.target_reached)
