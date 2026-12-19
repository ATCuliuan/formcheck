import os
import sys
import json
import numpy as np

# ==========================================
# 0. GLOBAL CONFIGURATION (15 RAW-VIDEO EXERCISES)
# ==========================================
SEQUENCE_LENGTH = 30

UPPER_BODY_EXERCISES = (
    "standing_overhead_extension",
    "dumbbell_kickback",
    "floor_skull_crusher",
    "reverse_curl",
    "concentration_curl",
    "pullup",
    "tricep_dips",
)
PLANK_CORE_EXERCISES = (
    "renegade_row",
    "decline_pushup",
    "plank_triceps_extension",
    "good_morning",
)
FULL_BODY_EXERCISES = (
    "sit_up",
    "lying_leg_raise",
    "seated_knee_tucks",
    "squat",
)

ALL_EXERCISES = list(FULL_BODY_EXERCISES + PLANK_CORE_EXERCISES + UPPER_BODY_EXERCISES)

UPPER_BODY_MASK = (0, 12, 13, 14, 15, 16, 17, 18, 19)
PULLUP_MASK = (0, 1, 12, 13, 14, 15, 16, 17, 18, 19)
PLANK_CORE_MASK = (13, 14, 15, 17, 18, 19)
SEATED_KNEE_TUCKS_MASK = (14, 15, 18, 19)
SQUAT_MASK = (5, 6, 7, 9, 10, 11, 20, 21, 22, 23, 24)
LYING_LEG_RAISE_MASK = (3, 5, 6, 7, 9, 10, 11, 21, 22, 23, 24)
DECLINE_PUSHUP_MASK = (3, 7, 11, 15, 19, 21, 22, 23, 24)
GOOD_MORNING_MASK = (3, 5, 6, 7, 9, 10, 11, 20, 21, 22, 23, 24)
RENEGADE_ROW_MASK = (3, 7, 11, 15, 19, 21, 22, 23, 24)
PLANK_TRICEPS_MASK = (3, 7, 11, 15, 19, 21, 22, 23, 24)
TRICEP_DIPS_MASK = (7, 11, 15, 19, 21, 22, 23, 24)
SKULL_CRUSHER_MASK = (3, 7, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 24)
OVERHEAD_EXT_MASK = (3, 7, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 24)
CONCENTRATION_CURL_MASK = (3, 5, 6, 7, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 24)
REVERSE_CURL_MASK = (3, 7, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 24)

# Raw-video exercises upgraded to Z-free 2D normalization + augmentation (ALL 15/15 COMPLETE!)
SIDE_VIEW_2D_EXERCISES = (
    "dumbbell_kickback",
    "seated_knee_tucks",
    "squat",
    "sit_up",
    "lying_leg_raise",
    "decline_pushup",
    "good_morning",
    "renegade_row",
    "plank_triceps_extension",
    "tricep_dips",
    "floor_skull_crusher",
    "standing_overhead_extension",
    "reverse_curl",
)
FRONT_VIEW_2D_EXERCISES = (
    "pullup",
    "concentration_curl",
)
UPGRADED_2D_EXERCISES = SIDE_VIEW_2D_EXERCISES + FRONT_VIEW_2D_EXERCISES

MAX_CHUNK_OVERRIDES = {
    "dumbbell_kickback": 180,
    "seated_knee_tucks": 180,
    "squat": 180,
    "pullup": 180,
    "sit_up": 180,
    "lying_leg_raise": 180,
    "decline_pushup": 180,
    "good_morning": 180,
    "renegade_row": 180,
    "plank_triceps_extension": 180,
    "tricep_dips": 180,
    "floor_skull_crusher": 180,
    "standing_overhead_extension": 180,
    "concentration_curl": 180,
    "reverse_curl": 180,
}

LR_SWAP_PAIRS = (
    (4, 8), (5, 9), (6, 10), (7, 11),
    (12, 16), (13, 17), (14, 18), (15, 19),
    (21, 23), (22, 24),
)


# ==========================================
# 1. SHARED GEOMETRY, MASKING & NORMALIZATION HELPERS
# ==========================================
def sample_frames(frames_data, target_length):
    current_length = len(frames_data)
    if current_length == 0:
        return np.zeros((target_length, 25, 3), dtype=np.float32)
    indices = np.linspace(0, current_length - 1, target_length, dtype=int)
    return np.array(frames_data, dtype=np.float32)[indices]


def _ang2d(a, b, c):
    """Computes batched 2D joint angle ABC in degrees."""
    ba, bc = a - b, c - b
    denom = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-6
    return np.degrees(np.arccos(np.clip(np.sum(ba * bc, axis=-1) / denom, -1.0, 1.0)))


def _enforce_ntu_midline(seq):
    """Enforces the exact MediaPipe NTU-25 midline invariant (prevents fake joint-1 shortcuts)."""
    seq[:, 0, :2] = 0.5 * (seq[:, 12, :2] + seq[:, 16, :2])
    seq[:, 2, :2] = 0.5 * (seq[:, 4, :2] + seq[:, 8, :2])
    seq[:, 1, :2] = 0.5 * (seq[:, 0, :2] + seq[:, 2, :2])
    seq[:, 20, :2] = seq[:, 2, :2]


def _collapse_sagittal_span(seq, span_keep, include_knees=False, include_feet=False):
    """Collapses diagonal L/R separation to match a strict side-view webcam."""
    sh_mid_x = 0.5 * (seq[:, 4, 0] + seq[:, 8, 0])
    hip_mid_x = 0.5 * (seq[:, 12, 0] + seq[:, 16, 0])
    shift_l = (1.0 - span_keep) * (seq[:, 4, 0] - sh_mid_x)
    shift_r = (1.0 - span_keep) * (seq[:, 8, 0] - sh_mid_x)
    for j in (4, 5, 6, 7, 21, 22):
        seq[:, j, 0] -= shift_l
    for j in (8, 9, 10, 11, 23, 24):
        seq[:, j, 0] -= shift_r
    seq[:, 12, 0] -= (1.0 - span_keep) * (seq[:, 12, 0] - hip_mid_x)
    seq[:, 16, 0] -= (1.0 - span_keep) * (seq[:, 16, 0] - hip_mid_x)
    if include_knees:
        kn_mid_x = 0.5 * (seq[:, 13, 0] + seq[:, 17, 0])
        seq[:, 13, 0] -= (1.0 - span_keep) * (seq[:, 13, 0] - kn_mid_x)
        seq[:, 17, 0] -= (1.0 - span_keep) * (seq[:, 17, 0] - kn_mid_x)
    if include_feet:
        an_mid_x = 0.5 * (seq[:, 14, 0] + seq[:, 18, 0])
        to_mid_x = 0.5 * (seq[:, 15, 0] + seq[:, 19, 0])
        seq[:, 14, 0] -= (1.0 - span_keep) * (seq[:, 14, 0] - an_mid_x)
        seq[:, 18, 0] -= (1.0 - span_keep) * (seq[:, 18, 0] - an_mid_x)
        seq[:, 15, 0] -= (1.0 - span_keep) * (seq[:, 15, 0] - to_mid_x)
        seq[:, 19, 0] -= (1.0 - span_keep) * (seq[:, 19, 0] - to_mid_x)


def _random_subwindow_trim(seq, max_trim=0.14, prob=0.65):
    n = len(seq)
    if n >= 12 and np.random.rand() < prob:
        s_trim = int(np.random.uniform(0.0, max_trim) * n)
        e_trim = int(np.random.uniform(0.0, max_trim) * n)
        if n - s_trim - e_trim >= 8:
            sub = seq[s_trim : n - e_trim]
            return sub[np.linspace(0, len(sub) - 1, n, dtype=int)]
    return seq


def _normalize_sagittal_p90(sequence, facing_sign, masked_joints=UPPER_BODY_MASK):
    """Canonical 2D sagittal normalization using pre-mask 90th-pct torso scale (Z=0, mirror-invariant, clipped ±5.0)."""
    seq = np.array(sequence, dtype=np.float32)
    if facing_sign < 0.0:
        seq = np.copy(seq)
        for l_idx, r_idx in LR_SWAP_PAIRS:
            tmp = seq[:, l_idx, :].copy()
            seq[:, l_idx, :] = seq[:, r_idx, :]
            seq[:, r_idx, :] = tmp

    torso_lens = np.linalg.norm(seq[:, 0, :2] - seq[:, 2, :2], axis=1)
    scale = max(float(np.percentile(torso_lens, 90)), 0.05)

    masked_set = set(masked_joints)
    norm_seq = np.zeros_like(seq, dtype=np.float32)
    for i in range(len(seq)):
        frame = seq[i]
        center_xy = frame[2, :2].copy()
        for j in range(25):
            if j in masked_set:
                continue
            if np.any(frame[j] != 0.0):
                norm_seq[i, j, 0] = np.clip(facing_sign * (frame[j, 0] - center_xy[0]) / scale, -5.0, 5.0)
                norm_seq[i, j, 1] = np.clip((frame[j, 1] - center_xy[1]) / scale, -5.0, 5.0)
                norm_seq[i, j, 2] = 0.0
    return norm_seq


def jitter_2d_sequence(sequence):
    """Adds light 2D landmark jitter scaled by 2D torso length and preserves the exact NTU-25 midline invariant."""
    aug = np.copy(sequence).astype(np.float32)
    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.012 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


def generate_augmented_good_form(sequence):
    """Light 3D Gaussian jitter (used by remaining legacy 3D raw-video exercises)."""
    noise = np.random.normal(0.0, 0.01, sequence.shape).astype(np.float32)
    return np.asarray(sequence, dtype=np.float32) + noise


def apply_joint_mask(sequence, exercise):
    """Masks non-relevant joints so ST-GCN focuses on active exercise biomechanics."""
    masked_seq = np.copy(sequence).astype(np.float32)

    if exercise == "pullup":
        joints_to_mask = PULLUP_MASK
    elif exercise == "tricep_dips":
        joints_to_mask = TRICEP_DIPS_MASK
    elif exercise == "floor_skull_crusher":
        joints_to_mask = SKULL_CRUSHER_MASK
    elif exercise == "standing_overhead_extension":
        joints_to_mask = OVERHEAD_EXT_MASK
    elif exercise == "concentration_curl":
        joints_to_mask = CONCENTRATION_CURL_MASK
    elif exercise == "reverse_curl":
        joints_to_mask = REVERSE_CURL_MASK
    elif exercise in UPPER_BODY_EXERCISES:
        joints_to_mask = UPPER_BODY_MASK
    elif exercise in PLANK_CORE_EXERCISES:
        joints_to_mask = PLANK_CORE_MASK
    elif exercise == "seated_knee_tucks":
        joints_to_mask = SEATED_KNEE_TUCKS_MASK
    elif exercise == "squat":
        joints_to_mask = SQUAT_MASK
    elif exercise == "lying_leg_raise":
        joints_to_mask = LYING_LEG_RAISE_MASK
    elif exercise == "decline_pushup":
        joints_to_mask = DECLINE_PUSHUP_MASK
    elif exercise == "good_morning":
        joints_to_mask = GOOD_MORNING_MASK
    elif exercise == "renegade_row":
        joints_to_mask = RENEGADE_ROW_MASK
    elif exercise == "plank_triceps_extension":
        joints_to_mask = PLANK_TRICEPS_MASK
    else:
        joints_to_mask = ()

    for j in joints_to_mask:
        if j < masked_seq.shape[1]:
            masked_seq[:, j, :] = 0.0
    return masked_seq


def normalize_skeleton(sequence):
    """Legacy 3D shoulder-width normalization centered at SpineShoulder (NTU joint 2)."""
    norm_seq = np.copy(sequence).astype(np.float32)
    for i in range(len(norm_seq)):
        frame = norm_seq[i]
        center = np.copy(frame[2])
        shoulder_dist = float(np.linalg.norm(frame[4] - frame[8]))
        if shoulder_dist < 1e-5:
            shoulder_dist = 1.0
        nonzero = np.any(frame != 0.0, axis=1)
        norm_seq[i, nonzero] = (frame[nonzero] - center) / shoulder_dist
        norm_seq[i, ~nonzero] = 0.0
    return norm_seq


def _segment_squat_reps(arr):
    """Auto-segments unsegmented multi-rep squat YouTube clips into clean individual standing->bottom->standing reps."""
    n = len(arr)
    if n < 24:
        return [(0, n)]
    kn = 0.5 * (_ang2d(arr[:, 12, :2], arr[:, 13, :2], arr[:, 14, :2]) + _ang2d(arr[:, 16, :2], arr[:, 17, :2], arr[:, 18, :2]))
    # Light 5-frame moving average to smooth MediaPipe jitter before valley/peak detection
    k = min(5, n)
    kn_s = np.convolve(np.pad(kn, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    # Find distinct squat bottom valleys (< 130 deg, separated by >= 20 frames with standing rise > 142 deg between them)
    valleys = []
    for i in range(2, n - 2):
        if kn_s[i] <= 130.0 and kn_s[i] <= kn_s[i - 1] and kn_s[i] <= kn_s[i + 1] and kn_s[i] <= kn_s[i - 2] and kn_s[i] <= kn_s[i + 2]:
            if not valleys:
                valleys.append(i)
            else:
                prev_v = valleys[-1]
                if float(np.max(kn_s[prev_v : i + 1])) >= 142.0 and (i - prev_v) >= 18:
                    valleys.append(i)
                elif kn_s[i] < kn_s[prev_v]:
                    valleys[-1] = i

    if len(valleys) <= 1:
        return [(0, n)]

    # Split at the highest standing-knee peak between consecutive valleys
    cuts = [0]
    for a_v, b_v in zip(valleys[:-1], valleys[1:]):
        cuts.append(a_v + int(np.argmax(kn_s[a_v : b_v + 1])))
    cuts.append(n)
    reps = [(s, e) for s, e in zip(cuts[:-1], cuts[1:]) if (e - s) >= 14]
    return reps if reps else [(0, n)]


def _segment_pullup_reps(arr):
    """Auto-segments unsegmented multi-rep pull-up clips into individual dead-hang->top->dead-hang reps."""
    n = len(arr)
    if n < 24:
        return [(0, n)]
    el = 0.5 * (_ang2d(arr[:, 4, :2], arr[:, 5, :2], arr[:, 6, :2]) + _ang2d(arr[:, 8, :2], arr[:, 9, :2], arr[:, 10, :2]))
    k = min(5, n)
    el_s = np.convolve(np.pad(el, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    valleys = []
    for i in range(2, n - 2):
        if el_s[i] <= 112.0 and el_s[i] <= el_s[i - 1] and el_s[i] <= el_s[i + 1] and el_s[i] <= el_s[i - 2] and el_s[i] <= el_s[i + 2]:
            if not valleys:
                valleys.append(i)
            else:
                prev_v = valleys[-1]
                if float(np.max(el_s[prev_v : i + 1])) >= 132.0 and (i - prev_v) >= 16:
                    valleys.append(i)
                elif el_s[i] < el_s[prev_v]:
                    valleys[-1] = i

    if len(valleys) <= 1:
        return [(0, n)]

    cuts = [0]
    for a_v, b_v in zip(valleys[:-1], valleys[1:]):
        cuts.append(a_v + int(np.argmax(el_s[a_v : b_v + 1])))
    cuts.append(n)
    reps = [(s, e) for s, e in zip(cuts[:-1], cuts[1:]) if (e - s) >= 12]
    return reps if reps else [(0, n)]


def _segment_situp_reps(arr):
    """Auto-segments multi-rep sit-up clips into clean individual lying-flat->vertical->lying-flat reps."""
    n = len(arr)
    if n < 24:
        return [(0, n)]
    tilt = np.degrees(np.arctan2(np.abs(arr[:, 2, 0] - arr[:, 0, 0]), np.maximum(arr[:, 0, 1] - arr[:, 2, 1], 1e-6)))
    k = min(5, n)
    t_s = np.convolve(np.pad(tilt, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    valleys = []
    for i in range(2, n - 2):
        if t_s[i] <= 55.0 and t_s[i] <= t_s[i - 1] and t_s[i] <= t_s[i + 1] and t_s[i] <= t_s[i - 2] and t_s[i] <= t_s[i + 2]:
            if not valleys:
                valleys.append(i)
            else:
                prev_v = valleys[-1]
                if float(np.max(t_s[prev_v : i + 1])) >= 64.0 and (i - prev_v) >= 18:
                    valleys.append(i)
                elif t_s[i] < t_s[prev_v]:
                    valleys[-1] = i

    if len(valleys) <= 1:
        return [(0, n)]

    cuts = [0]
    for a_v, b_v in zip(valleys[:-1], valleys[1:]):
        cuts.append(a_v + int(np.argmax(t_s[a_v : b_v + 1])))
    cuts.append(n)
    reps = [(s, e) for s, e in zip(cuts[:-1], cuts[1:]) if (e - s) >= 14]
    return reps if reps else [(0, n)]


def _segment_leg_raise_reps(arr):
    """Auto-segments multi-rep lying leg raise clips into clean individual bottom-hover->top->bottom-hover reps."""
    n = len(arr)
    if n < 24:
        return [(0, n)]
    flex = 180.0 - 0.5 * (
        _ang2d(arr[:, 4, :2], arr[:, 12, :2], arr[:, 13, :2])
        + _ang2d(arr[:, 8, :2], arr[:, 16, :2], arr[:, 17, :2])
    )
    k = min(5, n)
    f_s = np.convolve(np.pad(flex, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    peaks = []
    for i in range(2, n - 2):
        if f_s[i] >= 52.0 and f_s[i] >= f_s[i - 1] and f_s[i] >= f_s[i + 1] and f_s[i] >= f_s[i - 2] and f_s[i] >= f_s[i + 2]:
            if not peaks:
                peaks.append(i)
            else:
                prev_p = peaks[-1]
                if float(np.min(f_s[prev_p : i + 1])) <= 38.0 and (i - prev_p) >= 18:
                    peaks.append(i)
                elif f_s[i] > f_s[prev_p]:
                    peaks[-1] = i

    if len(peaks) <= 1:
        return [(0, n)]

    cuts = [0]
    for a_p, b_p in zip(peaks[:-1], peaks[1:]):
        cuts.append(a_p + int(np.argmin(f_s[a_p : b_p + 1])))
    cuts.append(n)
    reps = [(s, e) for s, e in zip(cuts[:-1], cuts[1:]) if (e - s) >= 14]
    return reps if reps else [(0, n)]


def _segment_decline_pushup_reps(arr):
    """Auto-segments multi-rep decline push-up clips into individual top-plank->bottom->top-plank reps."""
    n = len(arr)
    if n < 24:
        return [(0, n)]
    el = 0.5 * (
        _ang2d(arr[:, 4, :2], arr[:, 5, :2], arr[:, 6, :2])
        + _ang2d(arr[:, 8, :2], arr[:, 9, :2], arr[:, 10, :2])
    )
    k = min(5, n)
    el_s = np.convolve(np.pad(el, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    valleys = []
    for i in range(2, n - 2):
        if el_s[i] <= 118.0 and el_s[i] <= el_s[i - 1] and el_s[i] <= el_s[i + 1] and el_s[i] <= el_s[i - 2] and el_s[i] <= el_s[i + 2]:
            if not valleys:
                valleys.append(i)
            else:
                prev_v = valleys[-1]
                if float(np.max(el_s[prev_v : i + 1])) >= 136.0 and (i - prev_v) >= 16:
                    valleys.append(i)
                elif el_s[i] < el_s[prev_v]:
                    valleys[-1] = i

    if len(valleys) <= 1:
        return [(0, n)]

    cuts = [0]
    for a_v, b_v in zip(valleys[:-1], valleys[1:]):
        cuts.append(a_v + int(np.argmax(el_s[a_v : b_v + 1])))
    cuts.append(n)
    reps = [(s, e) for s, e in zip(cuts[:-1], cuts[1:]) if (e - s) >= 14]
    return reps if reps else [(0, n)]


def _segment_good_morning_reps(arr):
    """Auto-segments multi-rep Good Morning clips into individual standing->hinge->standing reps."""
    n = len(arr)
    if n < 24:
        return [(0, n)]
    hp = 0.5 * (
        _ang2d(arr[:, 4, :2], arr[:, 12, :2], arr[:, 13, :2])
        + _ang2d(arr[:, 8, :2], arr[:, 16, :2], arr[:, 17, :2])
    )
    k = min(5, n)
    hp_s = np.convolve(np.pad(hp, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    valleys = []
    for i in range(2, n - 2):
        if hp_s[i] <= 132.0 and hp_s[i] <= hp_s[i - 1] and hp_s[i] <= hp_s[i + 1] and hp_s[i] <= hp_s[i - 2] and hp_s[i] <= hp_s[i + 2]:
            if not valleys:
                valleys.append(i)
            else:
                prev_v = valleys[-1]
                peak_between = float(np.max(hp_s[prev_v : i + 1]))
                if peak_between >= 134.0 and (peak_between - min(hp_s[prev_v], hp_s[i])) >= 18.0 and (i - prev_v) >= 16:
                    valleys.append(i)
                elif hp_s[i] < hp_s[prev_v]:
                    valleys[-1] = i

    if len(valleys) <= 1:
        return [(0, n)]

    cuts = [0]
    for a_v, b_v in zip(valleys[:-1], valleys[1:]):
        cuts.append(a_v + int(np.argmax(hp_s[a_v : b_v + 1])))
    cuts.append(n)
    reps = [(s, e) for s, e in zip(cuts[:-1], cuts[1:]) if (e - s) >= 14]
    return reps if reps else [(0, n)]


def _segment_renegade_row_reps(arr):
    """Auto-segments alternating multi-rep Renegade Row clips into individual plank->row->plank reps via min(el_l, el_r)."""
    n = len(arr)
    if n < 24:
        return [(0, n)]
    el_l = _ang2d(arr[:, 4, :2], arr[:, 5, :2], arr[:, 6, :2])
    el_r = _ang2d(arr[:, 8, :2], arr[:, 9, :2], arr[:, 10, :2])
    el_act = np.minimum(el_l, el_r)
    k = min(5, n)
    el_s = np.convolve(np.pad(el_act, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    valleys = []
    for i in range(2, n - 2):
        if el_s[i] <= 118.0 and el_s[i] <= el_s[i - 1] and el_s[i] <= el_s[i + 1] and el_s[i] <= el_s[i - 2] and el_s[i] <= el_s[i + 2]:
            if not valleys:
                valleys.append(i)
            else:
                prev_v = valleys[-1]
                peak_between = float(np.max(el_s[prev_v : i + 1]))
                if peak_between >= 134.0 and (peak_between - min(el_s[prev_v], el_s[i])) >= 20.0 and (i - prev_v) >= 16:
                    valleys.append(i)
                elif el_s[i] < el_s[prev_v]:
                    valleys[-1] = i

    if len(valleys) <= 1:
        return [(0, n)]

    cuts = [0]
    for a_v, b_v in zip(valleys[:-1], valleys[1:]):
        cuts.append(a_v + int(np.argmax(el_s[a_v : b_v + 1])))
    cuts.append(n)
    reps = [(s, e) for s, e in zip(cuts[:-1], cuts[1:]) if (e - s) >= 14]
    return reps if reps else [(0, n)]


def _segment_plank_triceps_reps(arr):
    """Auto-segments multi-rep Plank Triceps Extension clips into individual forearm-plank->lockout->forearm-plank reps."""
    n = len(arr)
    if n < 24:
        return [(0, n)]
    el = 0.5 * (
        _ang2d(arr[:, 4, :2], arr[:, 5, :2], arr[:, 6, :2])
        + _ang2d(arr[:, 8, :2], arr[:, 9, :2], arr[:, 10, :2])
    )
    k = min(5, n)
    el_s = np.convolve(np.pad(el, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    peaks = []
    for i in range(2, n - 2):
        if el_s[i] >= 134.0 and el_s[i] >= el_s[i - 1] and el_s[i] >= el_s[i + 1] and el_s[i] >= el_s[i - 2] and el_s[i] >= el_s[i + 2]:
            if not peaks:
                peaks.append(i)
            else:
                prev_p = peaks[-1]
                valley_between = float(np.min(el_s[prev_p : i + 1]))
                if valley_between <= 122.0 and (min(el_s[prev_p], el_s[i]) - valley_between) >= 18.0 and (i - prev_p) >= 16:
                    peaks.append(i)
                elif el_s[i] > el_s[prev_p]:
                    peaks[-1] = i

    if len(peaks) <= 1:
        return [(0, n)]

    cuts = [0]
    for a_p, b_p in zip(peaks[:-1], peaks[1:]):
        cuts.append(a_p + int(np.argmin(el_s[a_p : b_p + 1])))
    cuts.append(n)
    reps = [(s, e) for s, e in zip(cuts[:-1], cuts[1:]) if (e - s) >= 14]
    return reps if reps else [(0, n)]


def _segment_tricep_dips_reps(arr):
    """Auto-segments multi-rep Bench Triceps Dip clips into individual top->bottom->top reps via elbow valleys."""
    n = len(arr)
    if n < 24:
        return [(0, n)]
    el = 0.5 * (
        _ang2d(arr[:, 4, :2], arr[:, 5, :2], arr[:, 6, :2])
        + _ang2d(arr[:, 8, :2], arr[:, 9, :2], arr[:, 10, :2])
    )
    k = min(5, n)
    el_s = np.convolve(np.pad(el, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    valleys = []
    for i in range(2, n - 2):
        if el_s[i] <= 128.0 and el_s[i] <= el_s[i - 1] and el_s[i] <= el_s[i + 1] and el_s[i] <= el_s[i - 2] and el_s[i] <= el_s[i + 2]:
            if not valleys:
                valleys.append(i)
            else:
                prev_v = valleys[-1]
                peak_between = float(np.max(el_s[prev_v : i + 1]))
                if peak_between >= 136.0 and (peak_between - min(el_s[prev_v], el_s[i])) >= 18.0 and (i - prev_v) >= 16:
                    valleys.append(i)
                elif el_s[i] < el_s[prev_v]:
                    valleys[-1] = i

    if len(valleys) <= 1:
        return [(0, n)]

    cuts = [0]
    for a_v, b_v in zip(valleys[:-1], valleys[1:]):
        cuts.append(a_v + int(np.argmax(el_s[a_v : b_v + 1])))
    cuts.append(n)
    reps = [(s, e) for s, e in zip(cuts[:-1], cuts[1:]) if (e - s) >= 14]
    return reps if reps else [(0, n)]


def _segment_skull_crusher_reps(arr):
    """Auto-segments multi-rep Floor Skull Crusher clips into individual top-lockout->forehead->top-lockout reps via elbow valleys."""
    n = len(arr)
    if n < 24:
        return [(0, n)]
    el = 0.5 * (
        _ang2d(arr[:, 4, :2], arr[:, 5, :2], arr[:, 6, :2])
        + _ang2d(arr[:, 8, :2], arr[:, 9, :2], arr[:, 10, :2])
    )
    k = min(5, n)
    el_s = np.convolve(np.pad(el, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    valleys = []
    for i in range(2, n - 2):
        if el_s[i] <= 116.0 and el_s[i] <= el_s[i - 1] and el_s[i] <= el_s[i + 1] and el_s[i] <= el_s[i - 2] and el_s[i] <= el_s[i + 2]:
            if not valleys:
                valleys.append(i)
            else:
                prev_v = valleys[-1]
                peak_between = float(np.max(el_s[prev_v : i + 1]))
                if peak_between >= 134.0 and (peak_between - min(el_s[prev_v], el_s[i])) >= 20.0 and (i - prev_v) >= 16:
                    valleys.append(i)
                elif el_s[i] < el_s[prev_v]:
                    valleys[-1] = i

    if len(valleys) <= 1:
        return [(0, n)]

    cuts = [0]
    for a_v, b_v in zip(valleys[:-1], valleys[1:]):
        cuts.append(a_v + int(np.argmax(el_s[a_v : b_v + 1])))
    cuts.append(n)
    reps = [(s, e) for s, e in zip(cuts[:-1], cuts[1:]) if (e - s) >= 14]
    return reps if reps else [(0, n)]


def _segment_overhead_ext_reps(arr):
    """Auto-segments multi-rep Standing Overhead Extension clips into individual top-lockout->behind-head->top-lockout reps via elbow valleys."""
    n = len(arr)
    if n < 24:
        return [(0, n)]
    el = 0.5 * (
        _ang2d(arr[:, 4, :2], arr[:, 5, :2], arr[:, 6, :2])
        + _ang2d(arr[:, 8, :2], arr[:, 9, :2], arr[:, 10, :2])
    )
    k = min(5, n)
    el_s = np.convolve(np.pad(el, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    valleys = []
    for i in range(2, n - 2):
        if el_s[i] <= 118.0 and el_s[i] <= el_s[i - 1] and el_s[i] <= el_s[i + 1] and el_s[i] <= el_s[i - 2] and el_s[i] <= el_s[i + 2]:
            if not valleys:
                valleys.append(i)
            else:
                prev_v = valleys[-1]
                peak_between = float(np.max(el_s[prev_v : i + 1]))
                if peak_between >= 134.0 and (peak_between - min(el_s[prev_v], el_s[i])) >= 20.0 and (i - prev_v) >= 16:
                    valleys.append(i)
                elif el_s[i] < el_s[prev_v]:
                    valleys[-1] = i

    if len(valleys) <= 1:
        return [(0, n)]

    cuts = [0]
    for a_v, b_v in zip(valleys[:-1], valleys[1:]):
        cuts.append(a_v + int(np.argmax(el_s[a_v : b_v + 1])))
    cuts.append(n)
    reps = [(s, e) for s, e in zip(cuts[:-1], cuts[1:]) if (e - s) >= 14]
    return reps if reps else [(0, n)]


def _cc_working_is_left(arr):
    """Determines whether LEFT (True) or RIGHT (False) is the unilateral curling arm via robust 95th-5th elbow ROM."""
    el_l = _ang2d(arr[:, 4, :2], arr[:, 5, :2], arr[:, 6, :2])
    el_r = _ang2d(arr[:, 8, :2], arr[:, 9, :2], arr[:, 10, :2])
    rom_l = float(np.percentile(el_l, 95) - np.percentile(el_l, 5))
    rom_r = float(np.percentile(el_r, 95) - np.percentile(el_r, 5))
    return rom_l > rom_r


def _segment_concentration_curl_reps(arr):
    """Auto-segments multi-rep Concentration Curl clips into individual extended->peak->extended reps via working-arm valleys."""
    n = len(arr)
    if n < 24:
        return [(0, n)]
    el = (
        _ang2d(arr[:, 4, :2], arr[:, 5, :2], arr[:, 6, :2])
        if _cc_working_is_left(arr)
        else _ang2d(arr[:, 8, :2], arr[:, 9, :2], arr[:, 10, :2])
    )
    k = min(5, n)
    el_s = np.convolve(np.pad(el, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    valleys = []
    for i in range(2, n - 2):
        if el_s[i] <= 108.0 and el_s[i] <= el_s[i - 1] and el_s[i] <= el_s[i + 1] and el_s[i] <= el_s[i - 2] and el_s[i] <= el_s[i + 2]:
            if not valleys:
                valleys.append(i)
            else:
                prev_v = valleys[-1]
                peak_between = float(np.max(el_s[prev_v : i + 1]))
                if peak_between >= 126.0 and (peak_between - min(el_s[prev_v], el_s[i])) >= 22.0 and (i - prev_v) >= 16:
                    valleys.append(i)
                elif el_s[i] < el_s[prev_v]:
                    valleys[-1] = i

    if len(valleys) <= 1:
        return [(0, n)]

    cuts = [0]
    for a_v, b_v in zip(valleys[:-1], valleys[1:]):
        cuts.append(a_v + int(np.argmax(el_s[a_v : b_v + 1])))
    cuts.append(n)
    reps = [(s, e) for s, e in zip(cuts[:-1], cuts[1:]) if (e - s) >= 14]
    return reps if reps else [(0, n)]


def _segment_reverse_curl_reps(arr):
    """Auto-segments multi-rep Reverse Curl clips into individual extended->peak->extended reps via elbow valleys."""
    n = len(arr)
    if n < 24:
        return [(0, n)]
    el = 0.5 * (
        _ang2d(arr[:, 4, :2], arr[:, 5, :2], arr[:, 6, :2])
        + _ang2d(arr[:, 8, :2], arr[:, 9, :2], arr[:, 10, :2])
    )
    k = min(5, n)
    el_s = np.convolve(np.pad(el, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    valleys = []
    for i in range(2, n - 2):
        if el_s[i] <= 112.0 and el_s[i] <= el_s[i - 1] and el_s[i] <= el_s[i + 1] and el_s[i] <= el_s[i - 2] and el_s[i] <= el_s[i + 2]:
            if not valleys:
                valleys.append(i)
            else:
                prev_v = valleys[-1]
                peak_between = float(np.max(el_s[prev_v : i + 1]))
                if peak_between >= 132.0 and (peak_between - min(el_s[prev_v], el_s[i])) >= 20.0 and (i - prev_v) >= 16:
                    valleys.append(i)
                elif el_s[i] < el_s[prev_v]:
                    valleys[-1] = i

    if len(valleys) <= 1:
        return [(0, n)]

    cuts = [0]
    for a_v, b_v in zip(valleys[:-1], valleys[1:]):
        cuts.append(a_v + int(np.argmax(el_s[a_v : b_v + 1])))
    cuts.append(n)
    reps = [(s, e) for s, e in zip(cuts[:-1], cuts[1:]) if (e - s) >= 14]
    return reps if reps else [(0, n)]


# ==========================================
# 2. EXERCISE-SPECIFIC 2D NORMALIZERS & GOOD-FORM AUGMENTERS
# ==========================================

# --- Dumbbell Kickback (Side View Upper Body) ---
def kickback_facing_sign(seq):
    """Forward-facing sign for hinged kickbacks: chest/head faces +X, triceps kick back toward -X."""
    sh_dx = float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
    head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
    cue = sh_dx if abs(sh_dx) >= 0.02 else head_dx
    return 1.0 if cue >= 0.0 else -1.0


def normalize_kickback_sagittal(sequence, masked_joints=UPPER_BODY_MASK):
    seq = np.array(sequence, dtype=np.float32)
    return _normalize_sagittal_p90(seq, kickback_facing_sign(seq), masked_joints)


def augment_dumbbell_kickback_2d(sequence):
    """Pure 2D side-view augmentation for dumbbell kickback: collapses span and bridges torso hinge (32°-84°)."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.14, prob=0.55)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.32)), include_knees=False)
    _enforce_ntu_midline(aug)

    facing = kickback_facing_sign(aug)

    dx_t = facing * float(np.mean(aug[:, 2, 0] - aug[:, 0, 0]))
    dy_t = float(np.mean(aug[:, 0, 1] - aug[:, 2, 1]))
    cur_tilt = float(np.degrees(np.arctan2(max(dx_t, 1e-6), max(dy_t, 1e-6))))
    target_tilt = float(np.random.uniform(32.0, 84.0))
    pitch_deg = float(np.clip(target_tilt - cur_tilt, -22.0, 48.0))
    if abs(pitch_deg) > 0.5:
        ang = np.radians(pitch_deg) * facing
        c, s = float(np.cos(ang)), float(np.sin(ang))
        piv = aug[:, 0:1, :2].copy()
        for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24):
            rx = aug[:, j, 0] - piv[:, 0, 0]
            ry = aug[:, j, 1] - piv[:, 0, 1]
            aug[:, j, 0] = piv[:, 0, 0] + c * rx - s * ry
            aug[:, j, 1] = piv[:, 0, 1] + s * rx + c * ry

    piv_x = aug[:, 2:3, 0].copy()
    piv_y = aug[:, 2:3, 1].copy()
    aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(0.82, 1.24))
    aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.88, 1.16))

    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.012 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Seated Knee Tucks (Side View Core) ---
def normalize_seated_sagittal(sequence, masked_joints=SEATED_KNEE_TUCKS_MASK):
    """2D side-view canonical normalization for seated_knee_tucks (Z=0, 2D torso scale, 100% mirror-invariant)."""
    seq = np.array(sequence, dtype=np.float32)
    knee_x = 0.5 * (seq[:, 13, 0] + seq[:, 17, 0])
    hip_x = 0.5 * (seq[:, 12, 0] + seq[:, 16, 0])
    facing_sign = 1.0 if float(np.mean(knee_x - hip_x)) >= 0.0 else -1.0

    if facing_sign < 0.0:
        seq = np.copy(seq)
        for l_idx, r_idx in LR_SWAP_PAIRS:
            tmp = seq[:, l_idx, :].copy()
            seq[:, l_idx, :] = seq[:, r_idx, :]
            seq[:, r_idx, :] = tmp

    masked_set = set(masked_joints)
    norm_seq = np.zeros_like(seq, dtype=np.float32)
    for i in range(len(seq)):
        frame = seq[i]
        center_xy = frame[2, :2].copy()
        torso_len = float(np.linalg.norm(frame[0, :2] - frame[2, :2]))
        if torso_len < 1e-5:
            torso_len = 1.0
        for j in range(25):
            if j in masked_set:
                continue
            if np.any(frame[j] != 0.0):
                norm_seq[i, j, 0] = facing_sign * (frame[j, 0] - center_xy[0]) / torso_len
                norm_seq[i, j, 1] = (frame[j, 1] - center_xy[1]) / torso_len
                norm_seq[i, j, 2] = 0.0
    return norm_seq


def augment_seated_knee_tucks_2d(sequence):
    """Pure 2D side-view augmentation matching live seated V-hover (hands behind hips + 22°-48° clean lean)."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.16, prob=0.65)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.35)), include_knees=True)

    torso_2d = max(float(np.mean(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1))), 0.10)
    facing = 1.0 if float(np.mean(0.5 * (aug[:, 13, 0] + aug[:, 17, 0]) - aug[:, 0, 0])) >= 0.0 else -1.0
    wr_shift_x = facing * float(np.random.uniform(-0.42, 0.06)) * torso_2d
    for j in (5, 9):
        aug[:, j, 0] += 0.5 * wr_shift_x
    for j in (6, 7, 10, 11, 21, 22, 23, 24):
        aug[:, j, 0] += wr_shift_x

    cur_lean = float(np.degrees(np.arctan2(
        facing * float(np.mean(aug[:, 0, 0] - aug[:, 2, 0])),
        max(float(np.mean(aug[:, 0, 1] - aug[:, 2, 1])), 1e-6),
    )))
    target_lean = float(np.random.uniform(22.0, 48.0))
    lean_delta = float(np.clip(target_lean - cur_lean, -15.0, 22.0))
    if abs(lean_delta) > 0.5:
        ang = np.radians(-lean_delta) * facing
        c, s = float(np.cos(ang)), float(np.sin(ang))
        piv = aug[:, 0:1, :2].copy()
        old_sh_l, old_sh_r = aug[:, 4, :2].copy(), aug[:, 8, :2].copy()
        for j in (1, 2, 3, 4, 8, 20):
            rx = aug[:, j, 0] - piv[:, 0, 0]
            ry = aug[:, j, 1] - piv[:, 0, 1]
            aug[:, j, 0] = piv[:, 0, 0] + c * rx - s * ry
            aug[:, j, 1] = piv[:, 0, 1] + s * rx + c * ry
        aug[:, 5, :2] += 0.5 * (aug[:, 4, :2] - old_sh_l)
        aug[:, 9, :2] += 0.5 * (aug[:, 8, :2] - old_sh_r)

    piv_x = aug[:, 2:3, 0].copy()
    piv_y = aug[:, 2:3, 1].copy()
    aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(0.84, 1.24))
    aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.88, 1.16))

    torso_2d = max(float(np.mean(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1))), 0.10)
    aug[:, :, :2] += np.random.normal(0.0, 0.012 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Squat (Side View Full Lower Body + Torso, Arm-Masked) ---
def squat_facing_sign(seq):
    """Forward-facing sign for side-view squats: knees & toes point toward +X."""
    kn_dx = float(np.mean(0.5 * (seq[:, 13, 0] + seq[:, 17, 0]) - seq[:, 0, 0]))
    toe_dx = float(np.mean(0.5 * (seq[:, 15, 0] + seq[:, 19, 0]) - 0.5 * (seq[:, 14, 0] + seq[:, 18, 0])))
    head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
    cue = kn_dx + 0.5 * toe_dx
    if abs(cue) >= 0.015:
        return 1.0 if cue >= 0.0 else -1.0
    return 1.0 if head_dx >= 0.0 else -1.0


def normalize_squat_sagittal(sequence, masked_joints=SQUAT_MASK):
    """Canonical 2D sagittal torso normalization (90th-pct torso scale, Z=0, mirror-invariant, clipped ±5.0) matching exercises/squat.py."""
    seq = np.array(sequence, dtype=np.float32)
    return _normalize_sagittal_p90(seq, squat_facing_sign(seq), masked_joints)


def augment_squat_2d(sequence):
    """Pure 2D side-view augmentation for squats: bridges clean torso pitch (14°-46°), collapses span & keeps tight aspect bounds."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.08, prob=0.45)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.30)), include_knees=True, include_feet=True)
    _enforce_ntu_midline(aug)

    facing = squat_facing_sign(aug)
    hip_y = aug[:, 0, 1]
    lo_y, hi_y = float(np.percentile(hip_y, 10)), float(np.percentile(hip_y, 90))
    s2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    w = (
        np.clip((hip_y - lo_y) / (hi_y - lo_y), 0.0, 1.0).astype(np.float32)
        if (hi_y - lo_y) > 0.04 * s2d
        else np.sin(np.linspace(0.0, np.pi, len(aug), dtype=np.float32))
    )

    # Bridge bottom torso pitch across the full clean bodyweight squat range (14°-42°, including upright deep squats at 16°-25°)
    bot_i = int(np.argmax(hip_y))
    cur_bot_tilt = float(np.degrees(np.arctan2(
        facing * (aug[bot_i, 2, 0] - aug[bot_i, 0, 0]),
        max(aug[bot_i, 0, 1] - aug[bot_i, 2, 1], 1e-6),
    )))
    target_bot_tilt = float(np.random.uniform(14.0, 42.0))
    tilt_delta = float(np.clip(target_bot_tilt - cur_bot_tilt, -34.0, 16.0))
    if abs(tilt_delta) > 0.5:
        ang = np.radians(tilt_delta * w) * facing
        c, s_sin = np.cos(ang), np.sin(ang)
        piv = aug[:, 0, :2].copy()
        for j in (1, 2, 3, 4, 8, 20):
            rx = aug[:, j, 0] - piv[:, 0]
            ry = aug[:, j, 1] - piv[:, 1]
            aug[:, j, 0] = piv[:, 0] + c * rx - s_sin * ry
            aug[:, j, 1] = piv[:, 1] + s_sin * rx + c * ry

    # Tight aspect-ratio jitter (prevents stretching a clean 46° squat into a >55° good-morning!)
    piv_x = aug[:, 2:3, 0].copy()
    piv_y = aug[:, 2:3, 1].copy()
    aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(0.92, 1.08))
    aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.94, 1.06))

    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.010 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Pullup (Front/Back View Upper Body, Aspect-Ratio Invariant & Hip-Free) ---
def normalize_pullup_front_2d(sequence, masked_joints=PULLUP_MASK):
    """Aspect-ratio-invariant 2D front-view upper-body normalization (X/p90_sh_w, Y/p90_arm_y, Z=0, mirror-invariant, clipped ±5.0).
    Uses ONLY upper-body landmarks so cropped doorway pull-ups and 9:16 vs 4:3 vs 16:9 videos map identically!"""
    seq = np.array(sequence, dtype=np.float32)
    front_sign = 1.0 if float(np.mean(seq[:, 4, 0] - seq[:, 8, 0])) >= 0.0 else -1.0
    if front_sign < 0.0:
        seq = np.copy(seq)
        for l_idx, r_idx in LR_SWAP_PAIRS:
            tmp = seq[:, l_idx, :].copy()
            seq[:, l_idx, :] = seq[:, r_idx, :]
            seq[:, r_idx, :] = tmp

    sh_w = np.abs(seq[:, 4, 0] - seq[:, 8, 0])
    scale_x = max(float(np.percentile(sh_w, 90)), 0.05)

    arm_vert = 0.5 * (
        np.abs(seq[:, 4, 1] - seq[:, 5, 1]) + np.abs(seq[:, 5, 1] - seq[:, 6, 1])
        + np.abs(seq[:, 8, 1] - seq[:, 9, 1]) + np.abs(seq[:, 9, 1] - seq[:, 10, 1])
    )
    scale_y = max(float(np.percentile(arm_vert, 90)), 0.05)

    masked_set = set(masked_joints)
    norm_seq = np.zeros_like(seq, dtype=np.float32)
    for i in range(len(seq)):
        frame = seq[i]
        center_xy = frame[2, :2].copy()
        for j in range(25):
            if j in masked_set:
                continue
            if np.any(frame[j] != 0.0):
                norm_seq[i, j, 0] = np.clip(front_sign * (frame[j, 0] - center_xy[0]) / scale_x, -5.0, 5.0)
                norm_seq[i, j, 1] = np.clip((frame[j, 1] - center_xy[1]) / scale_y, -5.0, 5.0)
                norm_seq[i, j, 2] = 0.0
    return norm_seq


def augment_pullup_2d(sequence):
    """Pure 2D front-view augmentation for pull-ups: random horizontal L/R flip, grip-width jitter, trim, and mild 2D noise."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.10, prob=0.50)

    # Random L/R mirror across SpineShoulder X so left/right bias never leaks
    if np.random.rand() < 0.5:
        cx = aug[:, 2:3, 0].copy()
        aug[:, :, 0] = 2.0 * cx - aug[:, :, 0]
        for l_idx, r_idx in LR_SWAP_PAIRS:
            tmp = aug[:, l_idx, :].copy()
            aug[:, l_idx, :] = aug[:, r_idx, :]
            aug[:, r_idx, :] = tmp

    # Mild grip-width variation (0.85x-1.20x around shoulder center)
    cx = aug[:, 2:3, 0].copy()
    grip_scale = float(np.random.uniform(0.85, 1.20))
    for j in (6, 7, 10, 11, 21, 22, 23, 24):
        aug[:, j, 0] = cx[:, 0] + (aug[:, j, 0] - cx[:, 0]) * grip_scale
    for j in (5, 9):
        aug[:, j, 0] = cx[:, 0] + (aug[:, j, 0] - cx[:, 0]) * (0.5 + 0.5 * grip_scale)

    arm_y = max(float(np.percentile(0.5 * (
        np.abs(aug[:, 4, 1] - aug[:, 5, 1]) + np.abs(aug[:, 5, 1] - aug[:, 6, 1])
        + np.abs(aug[:, 8, 1] - aug[:, 9, 1]) + np.abs(aug[:, 9, 1] - aug[:, 10, 1])
    ), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.010 * arm_y, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Sit-Up (Side View Full Body on Mat) ---
def situp_facing_sign(seq):
    """Forward-facing sign for side-view sit-ups: knees & ankles sit toward +X, shoulders lie toward -X."""
    kn_dx = float(np.mean(0.5 * (seq[:, 13, 0] + seq[:, 17, 0]) - seq[:, 0, 0]))
    an_dx = float(np.mean(0.5 * (seq[:, 14, 0] + seq[:, 18, 0]) - seq[:, 0, 0]))
    cue = kn_dx + 0.5 * an_dx
    if abs(cue) >= 0.015:
        return 1.0 if cue >= 0.0 else -1.0
    return 1.0 if float(np.mean(seq[:, 0, 0] - seq[:, 2, 0])) >= 0.0 else -1.0


def normalize_situp_sagittal(sequence):
    """Canonical 2D sagittal torso normalization for sit_up (90th-pct torso scale, Z=0, mirror-invariant, clipped ±5.0) matching exercises/sit_up.py."""
    seq = np.array(sequence, dtype=np.float32)
    return _normalize_sagittal_p90(seq, situp_facing_sign(seq), masked_joints=())


def augment_situp_2d(sequence):
    """Pure 2D side-view augmentation for sit-ups: collapses diagonal span, bridges mild aspect ratios & adds mild 2D noise."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.08, prob=0.45)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.30)), include_knees=True, include_feet=True)

    piv_x = aug[:, 2:3, 0].copy()
    piv_y = aug[:, 2:3, 1].copy()
    aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(0.90, 1.12))
    aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.92, 1.08))

    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.010 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Lying Leg Raise (Side View Supine Full Body, Arm-Masked) ---
def leg_raise_facing_sign(seq):
    """Canonical facing sign for supine lying leg raises: hips & legs sit toward +X, shoulders toward -X."""
    hip_dx = float(np.mean(seq[:, 0, 0] - seq[:, 2, 0]))
    if abs(hip_dx) >= 0.015:
        return 1.0 if hip_dx >= 0.0 else -1.0
    kn_dx = float(np.mean(0.5 * (seq[:, 13, 0] + seq[:, 17, 0]) - seq[:, 2, 0]))
    return 1.0 if kn_dx >= 0.0 else -1.0


def normalize_leg_raise_sagittal(sequence, masked_joints=LYING_LEG_RAISE_MASK):
    """Canonical 2D sagittal torso normalization for lying_leg_raise (90th-pct torso scale, Z=0, arm-masked, mirror-invariant, clipped ±5.0)."""
    seq = np.array(sequence, dtype=np.float32)
    return _normalize_sagittal_p90(seq, leg_raise_facing_sign(seq), masked_joints)


def augment_lying_leg_raise_2d(sequence):
    """Pure 2D side-view augmentation for lying leg raises: collapses span, mild slant (±4°), tight aspect jitter & mild 2D noise."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.08, prob=0.45)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.28)), include_knees=True, include_feet=True)

    # Subtle camera-slant jitter (±4°) without overlapping over-raise or lumbar-arch faults
    rot_deg = float(np.random.uniform(-4.0, 4.0))
    if abs(rot_deg) > 0.5:
        ang = np.radians(rot_deg)
        c, s = float(np.cos(ang)), float(np.sin(ang))
        piv = aug[:, 0:1, :2].copy()
        rx = aug[:, :, 0] - piv[:, :, 0]
        ry = aug[:, :, 1] - piv[:, :, 1]
        aug[:, :, 0] = piv[:, :, 0] + c * rx - s * ry
        aug[:, :, 1] = piv[:, :, 1] + s * rx + c * ry

    piv_x = aug[:, 2:3, 0].copy()
    piv_y = aug[:, 2:3, 1].copy()
    aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(0.93, 1.08))
    aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.93, 1.07))

    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.010 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Decline Pushup (Side View Full Body, Keeps Knees/Ankles for True Body-Line & Bench Elevation) ---
def decline_pushup_facing_sign(seq):
    """Canonical facing sign for side-view decline push-ups: head/shoulders face +X, elevated feet toward -X."""
    sh_dx = float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
    if abs(sh_dx) >= 0.015:
        return 1.0 if sh_dx >= 0.0 else -1.0
    head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
    return 1.0 if head_dx >= 0.0 else -1.0


def normalize_decline_pushup_sagittal(sequence, masked_joints=DECLINE_PUSHUP_MASK):
    """Canonical 2D sagittal torso normalization for decline_pushup (90th-pct torso scale, Z=0, mirror-invariant, clipped ±5.0)."""
    seq = np.array(sequence, dtype=np.float32)
    return _normalize_sagittal_p90(seq, decline_pushup_facing_sign(seq), masked_joints)


def augment_decline_pushup_2d(sequence):
    """Pure 2D side-view augmentation for decline push-ups: collapses span, bridges bench/camera incline (±6°), tight aspect jitter & mild 2D noise."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.08, prob=0.45)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.28)), include_knees=True, include_feet=True)

    # Rigid incline/camera-pitch jitter (±6°) around mid-shoulder so low steps, chairs, and high benches all map cleanly
    rot_deg = float(np.random.uniform(-6.0, 6.0))
    if abs(rot_deg) > 0.5:
        ang = np.radians(rot_deg)
        c, s = float(np.cos(ang)), float(np.sin(ang))
        piv = aug[:, 2:3, :2].copy()
        rx = aug[:, :, 0] - piv[:, :, 0]
        ry = aug[:, :, 1] - piv[:, :, 1]
        aug[:, :, 0] = piv[:, :, 0] + c * rx - s * ry
        aug[:, :, 1] = piv[:, :, 1] + s * rx + c * ry

    piv_x = aug[:, 2:3, 0].copy()
    piv_y = aug[:, 2:3, 1].copy()
    aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(0.92, 1.09))
    aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.93, 1.07))

    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.010 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Good Morning (Side View Full Lower Body + Torso, Arm- & Head-Masked) ---
def good_morning_facing_sign(seq):
    """Canonical facing sign for side-view Good Mornings: chest hinges toward +X, toes point toward +X, hips push back toward -X."""
    sh_dx = float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
    toe_dx = float(np.mean(0.5 * (seq[:, 15, 0] + seq[:, 19, 0]) - 0.5 * (seq[:, 14, 0] + seq[:, 18, 0])))
    cue = sh_dx + 0.5 * toe_dx
    if abs(cue) >= 0.015:
        return 1.0 if cue >= 0.0 else -1.0
    return 1.0 if float(np.mean(seq[:, 3, 0] - seq[:, 2, 0])) >= 0.0 else -1.0


def normalize_good_morning_sagittal(sequence, masked_joints=GOOD_MORNING_MASK):
    """Canonical 2D sagittal torso normalization for good_morning (90th-pct torso scale, Z=0, arm+head-masked, mirror-invariant, clipped ±5.0)."""
    seq = np.array(sequence, dtype=np.float32)
    return _normalize_sagittal_p90(seq, good_morning_facing_sign(seq), masked_joints)


def augment_good_morning_2d(sequence):
    """Pure 2D side-view augmentation for Good Mornings: collapses diagonal span, tight aspect jitter & mild 2D noise."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.08, prob=0.45)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.28)), include_knees=True, include_feet=True)

    piv_x = aug[:, 2:3, 0].copy()
    piv_y = aug[:, 2:3, 1].copy()
    aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(0.93, 1.08))
    aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.93, 1.07))

    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.010 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Renegade Row (Side View Prone High Plank, Head- & Extremity-Masked, Keeps Legs & Bilateral Arms/Hips) ---
def renegade_row_facing_sign(seq):
    """Canonical facing sign for side-view Renegade Rows: shoulders/head face +X, plank feet toward -X."""
    sh_dx = float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
    if abs(sh_dx) >= 0.015:
        return 1.0 if sh_dx >= 0.0 else -1.0
    head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
    return 1.0 if head_dx >= 0.0 else -1.0


def normalize_renegade_row_sagittal(sequence, masked_joints=RENEGADE_ROW_MASK):
    """Aspect-ratio-invariant 2D sagittal normalization for renegade_row (X/p90_torso_dx, Y/p90_arm_dy, Z=0, head-masked, mirror-invariant, clipped ±5.0).
    Maps 9:16 portrait YouTube Shorts, 4:3 webcams, and 16:9 webcams to identical canonical plank geometry!"""
    seq = np.array(sequence, dtype=np.float32)
    facing_sign = renegade_row_facing_sign(seq)
    if facing_sign < 0.0:
        seq = np.copy(seq)
        for l_idx, r_idx in LR_SWAP_PAIRS:
            tmp = seq[:, l_idx, :].copy()
            seq[:, l_idx, :] = seq[:, r_idx, :]
            seq[:, r_idx, :] = tmp

    scale_x = max(float(np.percentile(np.abs(seq[:, 2, 0] - seq[:, 0, 0]), 90)), 0.05)
    floor_wr_y = np.maximum(seq[:, 6, 1], seq[:, 10, 1])
    scale_y = max(float(np.percentile(np.abs(floor_wr_y - seq[:, 2, 1]), 90)), 0.05)

    masked_set = set(masked_joints)
    norm_seq = np.zeros_like(seq, dtype=np.float32)
    for i in range(len(seq)):
        frame = seq[i]
        cx, cy = float(frame[2, 0]), float(frame[2, 1])
        for j in range(25):
            if j in masked_set:
                continue
            if np.any(frame[j] != 0.0):
                norm_seq[i, j, 0] = np.clip(facing_sign * (frame[j, 0] - cx) / scale_x, -5.0, 5.0)
                norm_seq[i, j, 1] = np.clip((frame[j, 1] - cy) / scale_y, -5.0, 5.0)
                norm_seq[i, j, 2] = 0.0
    return norm_seq


def augment_renegade_row_2d(sequence):
    """Aspect-ratio-safe 2D side-view augmentation for Renegade Rows: bridges 90° side view & 15°-20°/elevated laptop views, 50% L/R arm swap, aspect-corrected floor-slope jitter (±9°) & mild noise."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.08, prob=0.45)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.05, 0.85)), include_knees=True, include_feet=True)

    # Randomly swap L/R arm trajectories (50%) so ST-GCN approves both near-arm and far-arm alternating rows identically
    if np.random.rand() < 0.5:
        for l_j, r_j in ((5, 9), (6, 10), (7, 11), (21, 23), (22, 24)):
            tmp = aug[:, l_j, :].copy()
            aug[:, l_j, :] = aug[:, r_j, :]
            aug[:, r_j, :] = tmp

    sx = max(float(np.percentile(np.abs(aug[:, 2, 0] - aug[:, 0, 0]), 90)), 0.05)
    sy = max(float(np.percentile(np.abs(np.maximum(aug[:, 6, 1], aug[:, 10, 1]) - aug[:, 2, 1]), 90)), 0.05)

    # Bridge steady camera perspective (slight 15°-20° horizontal offset & elevated laptop pitch looking slightly down at floor):
    # constant across all 30 frames in aspect-corrected (sx, sy) units!
    if np.random.rand() < 0.75:
        px = float(np.random.uniform(-0.14, 0.14)) * sx
        py = float(np.random.uniform(-0.12, 0.12)) * sy
        for j in (4, 5, 6, 7, 21, 22):
            aug[:, j, 0] += px; aug[:, j, 1] += py
        for j in (8, 9, 10, 11, 23, 24):
            aug[:, j, 0] -= px; aug[:, j, 1] -= py
        aug[:, 12, 0] += 0.75 * px; aug[:, 12, 1] += 0.85 * py
        aug[:, 16, 0] -= 0.75 * px; aug[:, 16, 1] -= 0.85 * py

    # Match live far-leg occlusion lock (50%): near/far knees & ankles overlap cleanly
    if np.random.rand() < 0.50:
        aug[:, 13, :2] = 0.5 * (aug[:, 13, :2] + aug[:, 17, :2])
        aug[:, 17, :2] = aug[:, 13, :2]
        aug[:, 14, :2] = 0.5 * (aug[:, 14, :2] + aug[:, 18, :2])
        aug[:, 18, :2] = aug[:, 14, :2]

    # Aspect-corrected camera-pitch / floor-slope jitter (-6° to +12° bridges angled mat vs flat floor webcam an.y ~0.70..1.15!)
    rot_deg = float(np.random.uniform(-6.0, 12.0))
    if abs(rot_deg) > 0.5:
        facing = renegade_row_facing_sign(aug)
        ang = np.radians(rot_deg) * (-facing)
        c, s = float(np.cos(ang)), float(np.sin(ang))
        piv_x = aug[:, 2:3, 0].copy()
        piv_y = aug[:, 2:3, 1].copy()
        rx = (aug[:, :, 0] - piv_x) / sx
        ry = (aug[:, :, 1] - piv_y) / sy
        aug[:, :, 0] = piv_x + (c * rx - s * ry) * sx
        aug[:, :, 1] = piv_y + (s * rx + c * ry) * sy

    aug[:, :, 0] += np.random.normal(0.0, 0.012 * sx, aug[:, :, 0].shape).astype(np.float32)
    aug[:, :, 1] += np.random.normal(0.0, 0.012 * sy, aug[:, :, 1].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Plank Triceps Extension (Side View Forearm->Lockout Plank, Aspect-Ratio-Invariant, Head-Masked) ---
def plank_triceps_facing_sign(seq):
    """Canonical facing sign for side-view Plank Triceps Extensions: shoulders/head face +X, toes toward -X."""
    sh_dx = float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
    if abs(sh_dx) >= 0.015:
        return 1.0 if sh_dx >= 0.0 else -1.0
    head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
    return 1.0 if head_dx >= 0.0 else -1.0


def normalize_plank_triceps_sagittal(sequence, masked_joints=PLANK_TRICEPS_MASK):
    """Aspect-ratio-invariant 2D sagittal normalization for plank_triceps_extension (X/p90_torso_dx, Y/p90_arm_dy, Z=0, head-masked, mirror-invariant, clipped ±5.0).
    Maps 9:16 portrait YouTube Shorts, 4:3 webcams, and 16:9 webcams to identical canonical plank geometry!"""
    seq = np.array(sequence, dtype=np.float32)
    facing_sign = plank_triceps_facing_sign(seq)
    if facing_sign < 0.0:
        seq = np.copy(seq)
        for l_idx, r_idx in LR_SWAP_PAIRS:
            tmp = seq[:, l_idx, :].copy()
            seq[:, l_idx, :] = seq[:, r_idx, :]
            seq[:, r_idx, :] = tmp

    scale_x = max(float(np.percentile(np.abs(seq[:, 2, 0] - seq[:, 0, 0]), 90)), 0.05)
    floor_wr_y = np.maximum(seq[:, 6, 1], seq[:, 10, 1])
    scale_y = max(float(np.percentile(np.abs(floor_wr_y - seq[:, 2, 1]), 90)), 0.05)

    masked_set = set(masked_joints)
    norm_seq = np.zeros_like(seq, dtype=np.float32)
    for i in range(len(seq)):
        frame = seq[i]
        cx, cy = float(frame[2, 0]), float(frame[2, 1])
        for j in range(25):
            if j in masked_set:
                continue
            if np.any(frame[j] != 0.0):
                norm_seq[i, j, 0] = np.clip(facing_sign * (frame[j, 0] - cx) / scale_x, -5.0, 5.0)
                norm_seq[i, j, 1] = np.clip((frame[j, 1] - cy) / scale_y, -5.0, 5.0)
                norm_seq[i, j, 2] = 0.0
    return norm_seq


def augment_plank_triceps_2d(sequence):
    """Aspect-ratio-safe 2D side-view augmentation for Plank Triceps Extensions: eliminates anY floor-slope shortcut (bridges +0.40..+0.72), bridges natural clean plank tolerance (150°-178°), far-leg overlap & elevated/15° camera angles."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.08, prob=0.45)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.05, 0.70)), include_knees=True, include_feet=True)

    sx = max(float(np.percentile(np.abs(aug[:, 2, 0] - aug[:, 0, 0]), 90)), 0.05)
    sy = max(float(np.percentile(np.abs(np.maximum(aug[:, 6, 1], aug[:, 10, 1]) - aug[:, 2, 1]), 90)), 0.05)

    # Steady camera perspective offset (slight 15° angle / elevated laptop looking down)
    if np.random.rand() < 0.65:
        px = float(np.random.uniform(-0.10, 0.10)) * sx
        py = float(np.random.uniform(-0.08, 0.08)) * sy
        for j in (4, 5, 6, 7, 21, 22):
            aug[:, j, 0] += px; aug[:, j, 1] += py
        for j in (8, 9, 10, 11, 23, 24):
            aug[:, j, 0] -= px; aug[:, j, 1] -= py
        aug[:, 12, 0] += 0.75 * px; aug[:, 12, 1] += 0.85 * py
        aug[:, 16, 0] -= 0.75 * px; aug[:, 16, 1] -= 0.85 * py

    # Match live far-leg occlusion lock (50%): near/far knees & ankles overlap cleanly
    if np.random.rand() < 0.50:
        aug[:, 13, :2] = 0.5 * (aug[:, 13, :2] + aug[:, 17, :2])
        aug[:, 17, :2] = aug[:, 13, :2]
        aug[:, 14, :2] = 0.5 * (aug[:, 14, :2] + aug[:, 18, :2])
        aug[:, 18, :2] = aug[:, 14, :2]

    # Bridge natural clean plank tolerance (body_angle 150°-178°): mild hip variance prevents false-failing a solid 150°-155° rep
    if np.random.rand() < 0.65:
        hip_micro = float(np.random.uniform(-0.18, 0.14)) * sy
        for j in (12, 16):
            aug[:, j, 1] += hip_micro
        for j in (13, 17):
            aug[:, j, 1] += 0.50 * hip_micro

    # Bridge floor-slope / camera-height anY cleanly across REAL_BAD (+0.57) and live floor webcams (+0.55..+0.65)
    rot_deg = float(np.random.uniform(-2.0, 14.0))
    if abs(rot_deg) > 0.5:
        facing = plank_triceps_facing_sign(aug)
        ang = np.radians(rot_deg) * (-facing)
        c, s = float(np.cos(ang)), float(np.sin(ang))
        piv_x = aug[:, 2:3, 0].copy()
        piv_y = aug[:, 2:3, 1].copy()
        rx = (aug[:, :, 0] - piv_x) / sx
        ry = (aug[:, :, 1] - piv_y) / sy
        aug[:, :, 0] = piv_x + (c * rx - s * ry) * sx
        aug[:, :, 1] = piv_y + (s * rx + c * ry) * sy

    aug[:, :, 0] += np.random.normal(0.0, 0.012 * sx, aug[:, :, 0].shape).astype(np.float32)
    aug[:, :, 1] += np.random.normal(0.0, 0.012 * sy, aug[:, :, 1].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Bench Triceps Dips (Side View Full Bench Dip, Aspect-Ratio-Invariant, Keeps Nose & Straight Legs) ---
def tricep_dips_facing_sign(seq):
    """Canonical facing sign for side-view Bench Triceps Dips: knees/legs project forward toward +X, hands on bench toward -X."""
    kn_dx = float(np.mean(0.5 * (seq[:, 13, 0] + seq[:, 17, 0]) - seq[:, 0, 0]))
    if abs(kn_dx) >= 0.015:
        return 1.0 if kn_dx >= 0.0 else -1.0
    head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
    return 1.0 if head_dx >= 0.0 else -1.0


def normalize_tricep_dips_sagittal(sequence, masked_joints=TRICEP_DIPS_MASK):
    """Aspect-ratio-invariant 2D sagittal normalization for tricep_dips (X/p90_thigh_dx, Y/p90_torso_dy, Z=0, keeps Head+Legs, mirror-invariant, clipped ±5.0).
    Maps 9:16 portrait Shorts, 4:3 webcams, and 16:9 webcams to identical canonical bench-dip geometry!"""
    seq = np.array(sequence, dtype=np.float32)
    facing_sign = tricep_dips_facing_sign(seq)
    if facing_sign < 0.0:
        seq = np.copy(seq)
        for l_idx, r_idx in LR_SWAP_PAIRS:
            tmp = seq[:, l_idx, :].copy()
            seq[:, l_idx, :] = seq[:, r_idx, :]
            seq[:, r_idx, :] = tmp

    mid_kn_x = 0.5 * (seq[:, 13, 0] + seq[:, 17, 0])
    scale_x = max(float(np.percentile(np.abs(mid_kn_x - seq[:, 0, 0]), 90)), 0.04)
    scale_y = max(float(np.percentile(np.abs(seq[:, 0, 1] - seq[:, 2, 1]), 90)), 0.05)

    masked_set = set(masked_joints)
    norm_seq = np.zeros_like(seq, dtype=np.float32)
    for i in range(len(seq)):
        frame = seq[i]
        cx, cy = float(frame[2, 0]), float(frame[2, 1])
        for j in range(25):
            if j in masked_set:
                continue
            if np.any(frame[j] != 0.0):
                norm_seq[i, j, 0] = np.clip(facing_sign * (frame[j, 0] - cx) / scale_x, -5.0, 5.0)
                norm_seq[i, j, 1] = np.clip((frame[j, 1] - cy) / scale_y, -5.0, 5.0)
                norm_seq[i, j, 2] = 0.0
    return norm_seq


def augment_tricep_dips_2d(sequence):
    """Aspect-ratio-safe 2D side-view augmentation for Bench Triceps Dips: bridges 90° & 15° side views, bench height pitch, far-leg overlap & mild hip-proximity variation."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.08, prob=0.45)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.05, 0.70)), include_knees=True, include_feet=True)

    sx = max(float(np.percentile(np.abs(0.5 * (aug[:, 13, 0] + aug[:, 17, 0]) - aug[:, 0, 0]), 90)), 0.04)
    sy = max(float(np.percentile(np.abs(aug[:, 0, 1] - aug[:, 2, 1]), 90)), 0.05)

    # Steady camera perspective offset (slight 15° angle / elevated camera)
    if np.random.rand() < 0.65:
        px = float(np.random.uniform(-0.10, 0.10)) * sx
        py = float(np.random.uniform(-0.06, 0.06)) * sy
        for j in (4, 5, 6, 7, 21, 22):
            aug[:, j, 0] += px; aug[:, j, 1] += py
        for j in (8, 9, 10, 11, 23, 24):
            aug[:, j, 0] -= px; aug[:, j, 1] -= py
        aug[:, 12, 0] += 0.70 * px; aug[:, 12, 1] += 0.75 * py
        aug[:, 16, 0] -= 0.70 * px; aug[:, 16, 1] -= 0.75 * py

    # Match live far-leg occlusion lock (50%): near/far knees & ankles overlap cleanly
    if np.random.rand() < 0.50:
        aug[:, 13, :2] = 0.5 * (aug[:, 13, :2] + aug[:, 17, :2])
        aug[:, 17, :2] = aug[:, 13, :2]
        aug[:, 14, :2] = 0.5 * (aug[:, 14, :2] + aug[:, 18, :2])
        aug[:, 18, :2] = aug[:, 14, :2]

    # Mild camera/bench pitch jitter (-5° to +6°) in aspect-corrected (sx, sy) units
    rot_deg = float(np.random.uniform(-5.0, 6.0))
    if abs(rot_deg) > 0.5:
        facing = tricep_dips_facing_sign(aug)
        ang = np.radians(rot_deg) * facing
        c, s = float(np.cos(ang)), float(np.sin(ang))
        piv_x = aug[:, 2:3, 0].copy()
        piv_y = aug[:, 2:3, 1].copy()
        rx = (aug[:, :, 0] - piv_x) / sx
        ry = (aug[:, :, 1] - piv_y) / sy
        aug[:, :, 0] = piv_x + (c * rx - s * ry) * sx
        aug[:, :, 1] = piv_y + (s * rx + c * ry) * sy

    aug[:, :, 0] += np.random.normal(0.0, 0.012 * sx, aug[:, :, 0].shape).astype(np.float32)
    aug[:, :, 1] += np.random.normal(0.0, 0.012 * sy, aug[:, :, 1].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Floor Skull Crusher (Supine Side View, Aspect-Ratio-Invariant, Keeps Hips+Arms, Masks Head+Legs) ---
def skull_crusher_facing_sign(seq):
    """Canonical facing sign for supine Floor Skull Crushers: hips sit toward +X, shoulders/head toward -X."""
    hip_dx = float(np.mean(seq[:, 0, 0] - seq[:, 2, 0]))
    if abs(hip_dx) >= 0.015:
        return 1.0 if hip_dx >= 0.0 else -1.0
    head_dx = float(np.mean(seq[:, 2, 0] - seq[:, 3, 0]))
    return 1.0 if head_dx >= 0.0 else -1.0


def normalize_skull_crusher_sagittal(sequence, masked_joints=SKULL_CRUSHER_MASK):
    """Aspect-ratio-invariant 2D sagittal normalization for floor_skull_crusher (X/p90_torso_dx, Y/p90_arm_reach_dy, Z=0, head+leg-masked, mirror-invariant, clipped ±5.0).
    Maps 9:16 portrait Shorts, 4:3 webcams, and 16:9 webcams to identical canonical supine triceps-isolation geometry!"""
    seq = np.array(sequence, dtype=np.float32)
    facing_sign = skull_crusher_facing_sign(seq)
    if facing_sign < 0.0:
        seq = np.copy(seq)
        for l_idx, r_idx in LR_SWAP_PAIRS:
            tmp = seq[:, l_idx, :].copy()
            seq[:, l_idx, :] = seq[:, r_idx, :]
            seq[:, r_idx, :] = tmp

    scale_x = max(float(np.percentile(np.abs(seq[:, 0, 0] - seq[:, 2, 0]), 90)), 0.04)
    top_wr_y = np.minimum(seq[:, 6, 1], seq[:, 10, 1])
    scale_y = max(float(np.percentile(np.abs(seq[:, 2, 1] - top_wr_y), 90)), 0.04)

    masked_set = set(masked_joints)
    norm_seq = np.zeros_like(seq, dtype=np.float32)
    for i in range(len(seq)):
        frame = seq[i]
        cx, cy = float(frame[2, 0]), float(frame[2, 1])
        for j in range(25):
            if j in masked_set:
                continue
            if np.any(frame[j] != 0.0):
                norm_seq[i, j, 0] = np.clip(facing_sign * (frame[j, 0] - cx) / scale_x, -5.0, 5.0)
                norm_seq[i, j, 1] = np.clip((frame[j, 1] - cy) / scale_y, -5.0, 5.0)
                norm_seq[i, j, 2] = 0.0
    return norm_seq


def augment_floor_skull_crusher_2d(sequence):
    """Aspect-ratio-safe 2D side-view augmentation for Floor Skull Crushers: bridges 90° & 15° side views, far-arm occlusion overlap, mild static upper-arm angle (±12° locked), floor tilt (±5°) & mild noise."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.08, prob=0.45)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.05, 0.70)), include_knees=False, include_feet=False)

    sx = max(float(np.percentile(np.abs(aug[:, 0, 0] - aug[:, 2, 0]), 90)), 0.04)
    sy = max(float(np.percentile(np.abs(aug[:, 2, 1] - np.minimum(aug[:, 6, 1], aug[:, 10, 1])), 90)), 0.04)

    # Steady camera perspective offset (slight 15° angle / elevated camera)
    if np.random.rand() < 0.65:
        px = float(np.random.uniform(-0.10, 0.10)) * sx
        py = float(np.random.uniform(-0.06, 0.06)) * sy
        for j in (4, 5, 6, 7, 21, 22):
            aug[:, j, 0] += px; aug[:, j, 1] += py
        for j in (8, 9, 10, 11, 23, 24):
            aug[:, j, 0] -= px; aug[:, j, 1] -= py
        aug[:, 12, 0] += 0.70 * px; aug[:, 12, 1] += 0.60 * py
        aug[:, 16, 0] -= 0.70 * px; aug[:, 16, 1] -= 0.60 * py

    # Match live far-arm occlusion lock (50%): near/far elbows & wrists overlap cleanly
    if np.random.rand() < 0.50:
        aug[:, 5, :2] = 0.5 * (aug[:, 5, :2] + aug[:, 9, :2])
        aug[:, 9, :2] = aug[:, 5, :2]
        aug[:, 6, :2] = 0.5 * (aug[:, 6, :2] + aug[:, 10, :2])
        aug[:, 10, :2] = aug[:, 6, :2]

    # Mild static camera-floor tilt (-5° to +5°) in aspect-corrected (sx, sy) units
    rot_deg = float(np.random.uniform(-5.0, 5.0))
    if abs(rot_deg) > 0.5:
        facing = skull_crusher_facing_sign(aug)
        ang = np.radians(rot_deg) * facing
        c, s = float(np.cos(ang)), float(np.sin(ang))
        piv_x = aug[:, 2:3, 0].copy()
        piv_y = aug[:, 2:3, 1].copy()
        rx = (aug[:, :, 0] - piv_x) / sx
        ry = (aug[:, :, 1] - piv_y) / sy
        aug[:, :, 0] = piv_x + (c * rx - s * ry) * sx
        aug[:, :, 1] = piv_y + (s * rx + c * ry) * sy

    aug[:, :, 0] += np.random.normal(0.0, 0.012 * sx, aug[:, :, 0].shape).astype(np.float32)
    aug[:, :, 1] += np.random.normal(0.0, 0.012 * sy, aug[:, :, 1].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Standing Overhead Triceps Extension (Side View Waist-Up, Keeps Hips+Arms, Masks Head+Legs) ---
def overhead_ext_facing_sign(seq):
    """Canonical facing sign for side-view Standing Overhead Extensions: face/chest points toward +X, behind-head triceps stretch drops toward -X."""
    head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
    if abs(head_dx) >= 0.015:
        return 1.0 if head_dx >= 0.0 else -1.0
    el = 0.5 * (
        _ang2d(seq[:, 4, :2], seq[:, 5, :2], seq[:, 6, :2])
        + _ang2d(seq[:, 8, :2], seq[:, 9, :2], seq[:, 10, :2])
    )
    bot_i = int(np.argmin(el))
    wr_dx = float(0.5 * (seq[bot_i, 6, 0] + seq[bot_i, 10, 0]) - seq[bot_i, 2, 0])
    return -1.0 if wr_dx >= 0.0 else 1.0


def normalize_overhead_ext_sagittal(sequence, masked_joints=OVERHEAD_EXT_MASK):
    """Canonical 2D sagittal torso normalization for standing_overhead_extension (90th-pct torso scale, Z=0, head+leg-masked, mirror-invariant, clipped ±5.0)."""
    seq = np.array(sequence, dtype=np.float32)
    return _normalize_sagittal_p90(seq, overhead_ext_facing_sign(seq), masked_joints)


def augment_standing_overhead_extension_2d(sequence):
    """Pure 2D side-view augmentation for Standing Overhead Extensions: bridges 90° & 15° side views, far-arm overlap, 9:16 vs 16:9 X-aspect ratios, mild overhead angle & mild noise."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.08, prob=0.45)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.03, 0.55)), include_knees=False, include_feet=False)

    s2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)

    # Steady camera perspective offset (slight 15° angle / desk-level webcam)
    if np.random.rand() < 0.60:
        px = float(np.random.uniform(-0.08, 0.08)) * s2d
        py = float(np.random.uniform(-0.04, 0.04)) * s2d
        for j in (4, 5, 6, 7, 21, 22):
            aug[:, j, 0] += px; aug[:, j, 1] += py
        for j in (8, 9, 10, 11, 23, 24):
            aug[:, j, 0] -= px; aug[:, j, 1] -= py
        aug[:, 12, 0] += 0.65 * px; aug[:, 12, 1] += 0.50 * py
        aug[:, 16, 0] -= 0.65 * px; aug[:, 16, 1] -= 0.50 * py

    # Match live far-arm occlusion lock (50%): near/far elbows & wrists overlap cleanly
    if np.random.rand() < 0.50:
        aug[:, 5, :2] = 0.5 * (aug[:, 5, :2] + aug[:, 9, :2])
        aug[:, 9, :2] = aug[:, 5, :2]
        aug[:, 6, :2] = 0.5 * (aug[:, 6, :2] + aug[:, 10, :2])
        aug[:, 10, :2] = aug[:, 6, :2]

    # Bridge 9:16 portrait YouTube Shorts vs 4:3 / 16:9 landscape laptop webcams via X aspect-ratio scaling (0.72x-1.32x)
    piv_x = aug[:, 2:3, 0].copy()
    piv_y = aug[:, 2:3, 1].copy()
    aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(0.72, 1.32))
    aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.92, 1.08))

    s2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.010 * s2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Concentration Curl (Front View Unilateral, Working-Arm Canonicalized to RIGHT, Aspect-Ratio-Invariant) ---
def normalize_concentration_curl_front_2d(sequence, masked_joints=CONCENTRATION_CURL_MASK, active_side=None):
    """Aspect-ratio-invariant & L/R-arm-invariant 2D front-view normalization for concentration_curl.
    Always canonicalizes the working curling arm onto RIGHT (NTU 8,9,10 at -X) and scales X/p90_sh_w, Y/p90_arm_vert (Z=0, clipped ±5.0).
    Eliminates 9:16 vs 16:9 aspect-ratio shortcuts, L/R arm bias, bracing-arm noise, and knee-height shortcuts!"""
    seq = np.array(sequence, dtype=np.float32)
    work_left = _cc_working_is_left(seq) if active_side is None else (active_side == "LEFT")

    if work_left:
        seq = np.copy(seq)
        cx_arr = seq[:, 2:3, 0].copy()
        seq[:, :, 0] = 2.0 * cx_arr - seq[:, :, 0]
        for l_idx, r_idx in LR_SWAP_PAIRS:
            tmp = seq[:, l_idx, :].copy()
            seq[:, l_idx, :] = seq[:, r_idx, :]
            seq[:, r_idx, :] = tmp

    x_sign = 1.0 if float(np.mean(seq[:, 4, 0] - seq[:, 8, 0])) >= 0.0 else -1.0
    scale_x = max(float(np.percentile(np.abs(seq[:, 4, 0] - seq[:, 8, 0]), 90)), 0.04)
    arm_vert = np.abs(seq[:, 9, 1] - seq[:, 8, 1]) + np.abs(seq[:, 10, 1] - seq[:, 9, 1])
    scale_y = max(float(np.percentile(arm_vert, 90)), 0.05)

    masked_set = set(masked_joints)
    norm_seq = np.zeros_like(seq, dtype=np.float32)
    for i in range(len(seq)):
        frame = seq[i]
        cx, cy = float(frame[2, 0]), float(frame[2, 1])
        for j in range(25):
            if j in masked_set:
                continue
            if np.any(frame[j] != 0.0):
                norm_seq[i, j, 0] = np.clip(x_sign * (frame[j, 0] - cx) / scale_x, -5.0, 5.0)
                norm_seq[i, j, 1] = np.clip((frame[j, 1] - cy) / scale_y, -5.0, 5.0)
                norm_seq[i, j, 2] = 0.0
    return norm_seq


def augment_concentration_curl_2d(sequence):
    """Aspect-ratio-safe 2D front-view augmentation for Concentration Curls: bridges static seated forward-lean depth (hip_y), slight 3/4 view offset, mild pinned-elbow proportion variance & mild noise."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.08, prob=0.45)
    work_left = _cc_working_is_left(aug)
    sh_j, el_j, wr_j = (4, 5, 6) if work_left else (8, 9, 10)

    sx = max(float(np.percentile(np.abs(aug[:, 4, 0] - aug[:, 8, 0]), 90)), 0.04)
    sy = max(float(np.percentile(np.abs(aug[:, el_j, 1] - aug[:, sh_j, 1]) + np.abs(aug[:, wr_j, 1] - aug[:, el_j, 1]), 90)), 0.05)

    # Bridge static seated forward-lean depth (how foreshortened hip_y is below shoulders) & mild static torso offset
    # Constant across all 30 frames so ST-GCN never shortcuts on static lean angle, only dynamic rocking/heave!
    hip_scale = float(np.random.uniform(0.70, 1.32))
    hip_off_x = float(np.random.uniform(-0.10, 0.10)) * sx
    sh_cy = aug[:, 2, 1].copy()
    for j in (12, 16):
        aug[:, j, 1] = sh_cy + (aug[:, j, 1] - sh_cy) * hip_scale
        aug[:, j, 0] += hip_off_x

    # Mild static working-elbow anatomical pin variance (±0.03*sy vertically, ±0.05*sx horizontally)
    el_off_x = float(np.random.uniform(-0.05, 0.05)) * sx
    el_off_y = float(np.random.uniform(-0.03, 0.03)) * sy
    aug[:, el_j, 0] += el_off_x; aug[:, el_j, 1] += el_off_y
    aug[:, wr_j, 0] += el_off_x; aug[:, wr_j, 1] += el_off_y

    aug[:, :, 0] += np.random.normal(0.0, 0.010 * sx, aug[:, :, 0].shape).astype(np.float32)
    aug[:, :, 1] += np.random.normal(0.0, 0.010 * sy, aug[:, :, 1].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Reverse Curl (Side View Standing, Keeps Hips+Arms, Masks Head+Legs) ---
def reverse_curl_facing_sign(seq):
    """Canonical facing sign for side-view Reverse Curls: forearms curl forward toward +X, face points toward +X."""
    forearm_dx = float(np.mean(0.5 * (seq[:, 6, 0] + seq[:, 10, 0]) - 0.5 * (seq[:, 5, 0] + seq[:, 9, 0])))
    if abs(forearm_dx) >= 0.015:
        return 1.0 if forearm_dx >= 0.0 else -1.0
    head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
    return 1.0 if head_dx >= 0.0 else -1.0


def normalize_reverse_curl_sagittal(sequence, masked_joints=REVERSE_CURL_MASK):
    """Canonical 2D sagittal torso normalization for reverse_curl (90th-pct torso scale, Z=0, head+leg-masked, mirror-invariant, clipped ±5.0)."""
    seq = np.array(sequence, dtype=np.float32)
    return _normalize_sagittal_p90(seq, reverse_curl_facing_sign(seq), masked_joints)


def augment_reverse_curl_2d(sequence):
    """Pure 2D side-view augmentation for Reverse Curls: bridges 90° & 15° side views, far-arm occlusion overlap, 9:16 vs 16:9 X aspect ratios & mild noise."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.08, prob=0.45)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.03, 0.50)), include_knees=False, include_feet=False)

    s2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)

    # Steady camera perspective offset (slight 15° angle / desk-level webcam)
    if np.random.rand() < 0.60:
        px = float(np.random.uniform(-0.08, 0.08)) * s2d
        py = float(np.random.uniform(-0.04, 0.04)) * s2d
        for j in (4, 5, 6, 7, 21, 22):
            aug[:, j, 0] += px; aug[:, j, 1] += py
        for j in (8, 9, 10, 11, 23, 24):
            aug[:, j, 0] -= px; aug[:, j, 1] -= py
        aug[:, 12, 0] += 0.65 * px; aug[:, 12, 1] += 0.50 * py
        aug[:, 16, 0] -= 0.65 * px; aug[:, 16, 1] -= 0.50 * py

    # Match live far-arm occlusion lock (50%): near/far elbows & wrists overlap cleanly
    if np.random.rand() < 0.50:
        aug[:, 5, :2] = 0.5 * (aug[:, 5, :2] + aug[:, 9, :2])
        aug[:, 9, :2] = aug[:, 5, :2]
        aug[:, 6, :2] = 0.5 * (aug[:, 6, :2] + aug[:, 10, :2])
        aug[:, 10, :2] = aug[:, 6, :2]

    # Bridge 9:16 portrait YouTube Shorts vs 4:3 / 16:9 landscape laptop webcams via X aspect-ratio scaling (0.75x-1.28x)
    piv_x = aug[:, 2:3, 0].copy()
    piv_y = aug[:, 2:3, 1].copy()
    aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(0.75, 1.28))
    aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.92, 1.08))

    s2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.010 * s2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# ==========================================
# 3. SYNTHETIC BAD FORM GENERATORS (15 RAW-VIDEO EXERCISES)
# ==========================================
def generate_augmented_bad_squat(sequence):
    """Z-free 2D sagittal squat faults clearly separated from clean squats: good-morning (>=64°), spine round, heel lift, shallow half."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    s2d = max(float(np.percentile(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1), 90)), 0.05)
    facing = squat_facing_sign(bad)

    hip_y = bad[:, 0, 1]
    lo_y, hi_y = float(np.percentile(hip_y, 10)), float(np.percentile(hip_y, 90))
    w = (
        np.clip((hip_y - lo_y) / (hi_y - lo_y), 0.0, 1.0).astype(np.float32)
        if (hi_y - lo_y) > 0.04 * s2d
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )

    fault_type = np.random.choice(["good_morning", "spine_round", "heel_lift", "shallow_half"], p=[0.40, 0.25, 0.20, 0.15])
    if fault_type == "good_morning":
        # Rotate to a guaranteed severe bottom pitch (64°-84°), cleanly separated from upright GOOD squats (<=52°)
        bot_i = int(np.argmax(hip_y))
        cur_bot_tilt = float(np.degrees(np.arctan2(
            facing * (bad[bot_i, 2, 0] - bad[bot_i, 0, 0]),
            max(bad[bot_i, 0, 1] - bad[bot_i, 2, 1], 1e-6),
        )))
        target_bad_tilt = float(np.random.uniform(64.0, 84.0))
        deg = max(24.0, target_bad_tilt - cur_bot_tilt) * w
        ang = np.radians(deg) * facing
        c, s_sin = np.cos(ang), np.sin(ang)
        piv = bad[:, 0, :2].copy()
        for j in (1, 2, 3, 4, 8, 20):
            rx = bad[:, j, 0] - piv[:, 0]
            ry = bad[:, j, 1] - piv[:, 1]
            bad[:, j, 0] = piv[:, 0] + c * rx - s_sin * ry
            bad[:, j, 1] = piv[:, 1] + s_sin * rx + c * ry
    elif fault_type == "spine_round":
        fwd = facing * np.random.uniform(0.28, 0.48) * s2d * w
        drop = np.random.uniform(0.20, 0.34) * s2d * w
        for j in (2, 4, 8, 20):
            bad[:, j, 0] += fwd
            bad[:, j, 1] += drop
        bad[:, 3, 0] += 1.55 * fwd
        bad[:, 3, 1] += 1.65 * drop
    elif fault_type == "heel_lift":
        # Lift ankles clearly above pinned toes without exaggerating knees-over-toes (so upright deep squats with good ankle mobility aren't false-flagged!)
        lift = np.random.uniform(0.24, 0.38) * s2d * w
        kn_fwd = facing * np.random.uniform(0.10, 0.20) * s2d * w
        for j in (14, 18):
            bad[:, j, 1] -= lift
        for j in (13, 17):
            bad[:, j, 0] += kn_fwd
            bad[:, j, 1] -= 0.25 * lift
    else:
        stand_idx = int(np.argmin(hip_y))
        keep_depth = float(np.random.uniform(0.26, 0.42))
        stand_pose = bad[stand_idx, :, :2].copy()
        for j in (0, 1, 2, 3, 4, 8, 12, 13, 16, 17, 20):
            bad[:, j, :2] = stand_pose[j] + keep_depth * (bad[:, j, :2] - stand_pose[j])

    bad[:, :, :2] += np.random.normal(0.0, 0.012 * s2d, bad[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_pullup(sequence):
    """Z-free 2D front-view upper-body pull-up faults: uneven chicken-wing pull, half pull, top shoulder shrug, and lateral swing kip."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    sh_w = max(float(np.percentile(np.abs(bad[:, 4, 0] - bad[:, 8, 0]), 90)), 0.05)
    arm_y = max(float(np.percentile(0.5 * (
        np.abs(bad[:, 4, 1] - bad[:, 5, 1]) + np.abs(bad[:, 5, 1] - bad[:, 6, 1])
        + np.abs(bad[:, 8, 1] - bad[:, 9, 1]) + np.abs(bad[:, 9, 1] - bad[:, 10, 1])
    ), 90)), 0.05)

    # Pull-height weight: 0 at dead hang (wrists far above shoulders), 1 at top peak (shoulders close to wrists)
    wr_sh_gap = bad[:, 2, 1] - 0.5 * (bad[:, 6, 1] + bad[:, 10, 1])
    lo_g, hi_g = float(np.percentile(wr_sh_gap, 10)), float(np.percentile(wr_sh_gap, 90))
    w = (
        np.clip((hi_g - wr_sh_gap) / (hi_g - lo_g), 0.0, 1.0).astype(np.float32)
        if (hi_g - lo_g) > 0.04 * arm_y
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )

    fault_type = np.random.choice(["chicken_wing", "half_pull", "top_shrug", "lateral_swing"], p=[0.30, 0.25, 0.25, 0.20])
    if fault_type == "chicken_wing":
        drop_side = np.random.choice(["left", "right"])
        tilt_y = np.random.uniform(0.24, 0.42) * arm_y * w
        shift_x = np.random.uniform(0.22, 0.38) * sh_w * w
        if drop_side == "left":
            bad[:, 4, 1] += tilt_y
            bad[:, 5, 1] += 0.65 * tilt_y
            bad[:, 5, 0] += shift_x
            bad[:, 8, 1] -= 0.45 * tilt_y
            bad[:, 3, 0] -= 0.30 * shift_x
        else:
            bad[:, 8, 1] += tilt_y
            bad[:, 9, 1] += 0.65 * tilt_y
            bad[:, 9, 0] -= shift_x
            bad[:, 4, 1] -= 0.45 * tilt_y
            bad[:, 3, 0] += 0.30 * shift_x
    elif fault_type == "half_pull":
        hang_idx = int(np.argmax(wr_sh_gap))
        keep_pull = float(np.random.uniform(0.32, 0.52))
        hang_pose = bad[hang_idx, :, :2].copy()
        for j in (2, 3, 4, 5, 8, 9, 20):
            bad[:, j, :2] = hang_pose[j] + keep_pull * (bad[:, j, :2] - hang_pose[j])
    elif fault_type == "top_shrug":
        shrug = np.random.uniform(0.20, 0.34) * arm_y * w
        flare = np.random.uniform(0.22, 0.38) * sh_w * w
        bad[:, 4, 1] -= shrug
        bad[:, 8, 1] -= shrug
        bad[:, 3, 1] += 0.55 * shrug
        bad[:, 5, 0] += flare
        bad[:, 9, 0] -= flare
    else:
        sway = np.random.choice([-1.0, 1.0]) * np.random.uniform(0.45, 0.80) * sh_w * np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
        for j in (2, 3, 4, 8, 20):
            bad[:, j, 0] += sway
        for j in (5, 9):
            bad[:, j, 0] += 0.55 * sway

    bad[:, :, :2] += np.random.normal(0.0, 0.012 * arm_y, bad[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_sit_up(sequence):
    """Z-free 2D sagittal sit-up faults: arm throw/thigh grab, foot lift, shallow half-crunch, and straight-leg kick."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    s2d = max(float(np.percentile(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1), 90)), 0.05)
    facing = situp_facing_sign(bad)

    # Curl-up weight: 0 when lying flat on mat (sh_y near max), 1 at vertical top (sh_y near min)
    sh_y = bad[:, 2, 1]
    lo_y, hi_y = float(np.percentile(sh_y, 10)), float(np.percentile(sh_y, 90))
    w = (
        np.clip((hi_y - sh_y) / (hi_y - lo_y), 0.0, 1.0).astype(np.float32)
        if (hi_y - lo_y) > 0.04 * s2d
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )
    w_sust = 0.40 + 0.60 * w

    fault_type = np.random.choice(["arm_throw_grab", "foot_lift", "half_crunch", "straight_leg_kick"], p=[0.30, 0.25, 0.25, 0.20])
    if fault_type == "arm_throw_grab":
        # Arms flung forward past hips toward knees/thighs for momentum
        fwd = facing * np.random.uniform(0.68, 1.12) * s2d * w_sust
        down = np.random.uniform(0.10, 0.28) * s2d * w_sust
        for j in (5, 9):
            bad[:, j, 0] += 0.55 * fwd
            bad[:, j, 1] += 0.45 * down
        for j in (6, 7, 10, 11, 21, 22, 23, 24):
            bad[:, j, 0] += fwd
            bad[:, j, 1] += down
    elif fault_type == "foot_lift":
        # Feet/heels fly clearly off the mat during curl-up
        lift = np.random.uniform(0.32, 0.56) * s2d * w
        for j in (14, 15, 18, 19):
            bad[:, j, 1] -= lift
        for j in (13, 17):
            bad[:, j, 1] -= 0.35 * lift
    elif fault_type == "half_crunch":
        # Blend upper-body curl halfway back toward the flat lying pose so torso never reaches vertical
        flat_idx = int(np.argmax(sh_y))
        keep_curl = float(np.random.uniform(0.28, 0.46))
        flat_pose = bad[flat_idx, :, :2].copy()
        for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24):
            bad[:, j, :2] = flat_pose[j] + keep_curl * (bad[:, j, :2] - flat_pose[j])
    else:
        # Legs straighten out along floor as counterweight during curl-up
        kn_drop = np.random.uniform(0.28, 0.48) * s2d * w_sust
        an_fwd = facing * np.random.uniform(0.38, 0.65) * s2d * w_sust
        for j in (13, 17):
            bad[:, j, 1] += kn_drop
            bad[:, j, 0] += 0.35 * an_fwd
        for j in (14, 15, 18, 19):
            bad[:, j, 0] += an_fwd

    bad[:, :, :2] += np.random.normal(0.0, 0.012 * s2d, bad[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_decline_pushup(sequence):
    """Z-free 2D sagittal decline push-up faults cleanly separated from rigid decline planks: banana-back hip sag, butt pike, and shallow half push-up."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    s2d = max(float(np.percentile(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1), 90)), 0.05)

    sh_y = bad[:, 2, 1]
    lo_y, hi_y = float(np.percentile(sh_y, 10)), float(np.percentile(sh_y, 90))
    w = (
        np.clip((sh_y - lo_y) / (hi_y - lo_y), 0.0, 1.0).astype(np.float32)
        if (hi_y - lo_y) > 0.04 * s2d
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )
    w_sust = 0.60 + 0.40 * w

    fault_type = np.random.choice(["hip_sag", "hip_pike", "half_rep"], p=[0.40, 0.35, 0.25])
    if fault_type == "hip_sag":
        # Unmistakable downward banana-back hip sag (+y downward in MediaPipe -> body angle < 142°)
        sag = np.random.uniform(0.36, 0.58) * s2d * w_sust
        for j in (12, 16):
            bad[:, j, 1] += sag
        for j in (13, 17):
            bad[:, j, 1] += 0.55 * sag
    elif fault_type == "hip_pike":
        # Unmistakable upward butt pike (-y upward in MediaPipe -> body angle < 138°)
        pike = np.random.uniform(0.38, 0.60) * s2d * w_sust
        for j in (12, 16):
            bad[:, j, 1] -= pike
        for j in (13, 17):
            bad[:, j, 1] -= 0.45 * pike
    else:
        # Unmistakable shallow half push-up (elbows stay well above 108°)
        top_idx = int(np.argmin(sh_y))
        keep_depth = float(np.random.uniform(0.20, 0.36))
        top_pose = bad[top_idx, :, :2].copy()
        for j in (0, 1, 2, 3, 4, 5, 8, 9, 12, 13, 16, 17, 20):
            bad[:, j, :2] = top_pose[j] + keep_depth * (bad[:, j, :2] - top_pose[j])

    bad[:, :, :2] += np.random.normal(0.0, 0.012 * s2d, bad[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_renegade_row(sequence):
    """Aspect-ratio-invariant 2D sagittal Renegade Row faults scaled cleanly by (sx=torso_dx, sy=arm_dy): dynamic pull-time hip/chest twist, banana-back sag, butt pike, and kneeling cheat."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    sx = max(float(np.percentile(np.abs(bad[:, 2, 0] - bad[:, 0, 0]), 90)), 0.05)
    sy = max(float(np.percentile(np.abs(np.maximum(bad[:, 6, 1], bad[:, 10, 1]) - bad[:, 2, 1]), 90)), 0.05)
    facing = renegade_row_facing_sign(bad)

    el_l = _ang2d(bad[:, 4, :2], bad[:, 5, :2], bad[:, 6, :2])
    el_r = _ang2d(bad[:, 8, :2], bad[:, 9, :2], bad[:, 10, :2])
    row_left = float(el_l.min()) <= float(el_r.min())
    row_el = el_l if row_left else el_r
    lo_e, hi_e = float(np.percentile(row_el, 10)), float(np.percentile(row_el, 90))
    w = (
        np.clip((hi_e - row_el) / (hi_e - lo_e), 0.0, 1.0).astype(np.float32)
        if (hi_e - lo_e) > 12.0
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )
    w_sust = 0.55 + 0.45 * w

    fault_type = np.random.choice(["hip_twist", "hip_sag", "hip_pike", "kneeling_cheat"], p=[0.30, 0.30, 0.25, 0.15])
    if fault_type == "hip_twist":
        # Dynamic pull-time open-chest / pelvis twist (near 0 at plank, unmistakable twist spike at peak row)
        w_tw = 0.15 + 0.85 * w
        htw = np.random.uniform(0.32, 0.52) * sy * w_tw
        stw = np.random.uniform(0.28, 0.46) * sy * w_tw
        x_open = facing * np.random.uniform(0.26, 0.44) * sx * w_tw
        if row_left:
            bad[:, 12, 1] -= htw; bad[:, 16, 1] += 0.65 * htw
            bad[:, 4, 1] -= stw; bad[:, 8, 1] += 0.55 * stw
            bad[:, 4, 0] -= x_open; bad[:, 8, 0] += x_open
            bad[:, 12, 0] -= 0.7 * x_open; bad[:, 16, 0] += 0.7 * x_open
        else:
            bad[:, 16, 1] -= htw; bad[:, 12, 1] += 0.65 * htw
            bad[:, 8, 1] -= stw; bad[:, 4, 1] += 0.55 * stw
            bad[:, 8, 0] -= x_open; bad[:, 4, 0] += x_open
            bad[:, 16, 0] -= 0.7 * x_open; bad[:, 12, 0] += 0.7 * x_open
    elif fault_type == "hip_sag":
        # Unmistakable downward banana-back sag (+y scaled to arm height sy)
        sag = np.random.uniform(0.45, 0.68) * sy * w_sust
        for j in (12, 16):
            bad[:, j, 1] += sag
        for j in (13, 17):
            bad[:, j, 1] += 0.55 * sag
    elif fault_type == "hip_pike":
        # Unmistakable upward butt pike (-y scaled to arm height sy)
        pike = np.random.uniform(0.48, 0.72) * sy * w_sust
        for j in (12, 16):
            bad[:, j, 1] -= pike
        for j in (13, 17):
            bad[:, j, 1] -= 0.45 * pike
    else:
        # Unmistakable kneeling cheat (knees drop right down to floor level)
        drop = np.random.uniform(0.48, 0.72) * sy * w_sust
        for j in (13, 17):
            bad[:, j, 1] += drop
        for j in (12, 16):
            bad[:, j, 1] += 0.25 * drop

    bad[:, :, 0] += np.random.normal(0.0, 0.012 * sx, bad[:, :, 0].shape).astype(np.float32)
    bad[:, :, 1] += np.random.normal(0.0, 0.012 * sy, bad[:, :, 1].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_good_morning(sequence):
    """Z-free 2D sagittal Good Morning faults cleanly separated from clean hip hinges: squat cheat, shallow half-hinge, no standing lockout, and forward heel-lift collapse."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    s2d = max(float(np.percentile(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1), 90)), 0.05)
    facing = good_morning_facing_sign(bad)

    # Hinge weight w: 0 when standing tall (shoulders high / min Y), 1 at bottom hinge (shoulders low / max Y)
    sh_y = bad[:, 2, 1]
    lo_y, hi_y = float(np.percentile(sh_y, 10)), float(np.percentile(sh_y, 90))
    w = (
        np.clip((sh_y - lo_y) / (hi_y - lo_y), 0.0, 1.0).astype(np.float32)
        if (hi_y - lo_y) > 0.04 * s2d
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )

    fault_type = np.random.choice(["squat_cheat", "half_hinge", "no_lockout", "heel_lift_collapse"], p=[0.40, 0.25, 0.20, 0.15])
    if fault_type == "squat_cheat":
        # Squat instead of hip-hinging: knees shoot forward past ankles & hips drop down sharply (kn_min < 118°)
        kn_fwd = facing * np.random.uniform(0.34, 0.56) * s2d * w
        hip_drop = np.random.uniform(0.38, 0.62) * s2d * w
        sh_back = -facing * np.random.uniform(0.18, 0.34) * s2d * w
        for j in (13, 17):
            bad[:, j, 0] += kn_fwd
            bad[:, j, 1] += 0.20 * hip_drop
        for j in (12, 16):
            bad[:, j, 1] += hip_drop
        for j in (2, 3, 4, 8, 20):
            bad[:, j, 0] += sh_back
            bad[:, j, 1] += 0.45 * hip_drop
    elif fault_type == "half_hinge":
        # Shallow half-hinge: blend torso hinge halfway back toward upright standing pose (hip_min > 130°)
        stand_idx = int(np.argmin(sh_y))
        keep_hinge = float(np.random.uniform(0.22, 0.38))
        stand_pose = bad[stand_idx, :, :2].copy()
        for j in (0, 1, 2, 3, 4, 8, 12, 13, 16, 17, 20):
            bad[:, j, :2] = stand_pose[j] + keep_hinge * (bad[:, j, :2] - stand_pose[j])
    elif fault_type == "no_lockout":
        # Stays hunched forward without standing tall (matches real bad_2/5/8 where hip_max < 143°)
        bot_idx = int(np.argmax(sh_y))
        bot_pose = bad[bot_idx, :, :2].copy()
        keep_bot = float(np.random.uniform(0.42, 0.62))
        for j in (0, 1, 2, 3, 4, 8, 12, 16, 20):
            bad[:, j, :2] = bad[:, j, :2] + keep_bot * (bot_pose[j] - bad[:, j, :2])
    else:
        # Lose posterior-chain balance: heels lift off floor + knees drift forward
        lift = np.random.uniform(0.24, 0.40) * s2d * w
        kn_fwd = facing * np.random.uniform(0.22, 0.36) * s2d * w
        for j in (14, 18):
            bad[:, j, 1] -= lift
        for j in (13, 17):
            bad[:, j, 0] += kn_fwd
            bad[:, j, 1] -= 0.25 * lift

    bad[:, :, :2] += np.random.normal(0.0, 0.012 * s2d, bad[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_standing_overhead_extension(sequence):
    """Z-free 2D sagittal Standing Overhead Extension faults cleanly separated from strict vertical overhead isolation: forward elbow drift, lumbar back-arch lean, shoulder-press elbow drop, and shallow half-rep."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    s2d = max(float(np.percentile(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1), 90)), 0.05)
    facing = overhead_ext_facing_sign(bad)

    el = 0.5 * (
        _ang2d(bad[:, 4, :2], bad[:, 5, :2], bad[:, 6, :2])
        + _ang2d(bad[:, 8, :2], bad[:, 9, :2], bad[:, 10, :2])
    )
    lo_e, hi_e = float(np.percentile(el, 10)), float(np.percentile(el, 90))
    w = (
        np.clip((hi_e - el) / (hi_e - lo_e), 0.0, 1.0).astype(np.float32)
        if (hi_e - lo_e) > 12.0
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )
    w_sust = 0.45 + 0.55 * w

    fault_type = np.random.choice(["elbow_drift_fwd", "back_arch_lean", "elbow_drop_press", "shallow_half"], p=[0.35, 0.30, 0.20, 0.15])
    if fault_type == "elbow_drift_fwd":
        # Rotate whole arm forward (+facing*X, downward +Y) away from ears -> classic elbow-drop/forward-drift cheat!
        deg = np.random.uniform(36.0, 58.0) * w_sust
        ang = np.radians(deg) * facing
        c, s_sin = np.cos(ang), np.sin(ang)
        piv_x, piv_y = bad[:, 2, 0].copy(), bad[:, 2, 1].copy()
        for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
            rx = bad[:, j, 0] - piv_x
            ry = bad[:, j, 1] - piv_y
            bad[:, j, 0] = piv_x + c * rx - s_sin * ry
            bad[:, j, 1] = piv_y + s_sin * rx + c * ry
    elif fault_type == "back_arch_lean":
        # Lumbar hyperextension: shoulders & arms lean far backward (-facing*X) while hips thrust forward (+facing*X)!
        deg = np.random.uniform(22.0, 36.0) * w_sust
        ang = np.radians(-deg) * facing
        c, s_sin = np.cos(ang), np.sin(ang)
        piv_x, piv_y = bad[:, 0, 0].copy(), bad[:, 0, 1].copy()
        for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24):
            rx = bad[:, j, 0] - piv_x
            ry = bad[:, j, 1] - piv_y
            bad[:, j, 0] = piv_x + c * rx - s_sin * ry
            bad[:, j, 1] = piv_y + s_sin * rx + c * ry
    elif fault_type == "elbow_drop_press":
        # Elbows & wrists drop straight down toward shoulder height (+y downward -> overhead shoulder press cheat!)
        drop = np.random.uniform(0.34, 0.54) * s2d * w
        fwd = facing * np.random.uniform(0.14, 0.28) * s2d * w
        for j in (5, 9, 6, 7, 10, 11, 21, 22, 23, 24):
            bad[:, j, 0] += fwd
            bad[:, j, 1] += drop
    else:
        # Shallow half-rep (barely bends elbows behind head -> el_min > 105°)
        top_idx = int(np.argmax(el))
        keep_bend = float(np.random.uniform(0.22, 0.38))
        top_pose = bad[top_idx, :, :2].copy()
        for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
            bad[:, j, :2] = top_pose[j] + keep_bend * (bad[:, j, :2] - top_pose[j])

    bad[:, :, :2] += np.random.normal(0.0, 0.012 * s2d, bad[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_dumbbell_kickback(sequence):
    """Z-free 2D sagittal kickback faults: elbow drop, forward pendulum/curl swing, upright torso heave, and elbow hike."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    s2d = max(float(np.percentile(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1), 90)), 0.05)
    facing = kickback_facing_sign(bad)

    wr_back = -facing * (0.5 * (bad[:, 6, 0] + bad[:, 10, 0]) - bad[:, 2, 0])
    lo_b, hi_b = float(np.percentile(wr_back, 10)), float(np.percentile(wr_back, 90))
    w = (
        np.clip((wr_back - lo_b) / (hi_b - lo_b), 0.0, 1.0).astype(np.float32)
        if (hi_b - lo_b) > 0.04 * s2d
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )
    w_sust = 0.45 + 0.55 * w

    fault_type = np.random.choice(["elbow_drop", "elbow_swing_curl", "torso_heave", "elbow_hike"], p=[0.35, 0.25, 0.25, 0.15])
    if fault_type == "elbow_drop":
        drop = np.random.uniform(0.32, 0.58) * s2d * w_sust
        fwd = facing * np.random.uniform(0.10, 0.24) * s2d * w_sust
        for j in (5, 9):
            bad[:, j, 0] += fwd
            bad[:, j, 1] += drop
        for j in (6, 7, 10, 11, 21, 22, 23, 24):
            bad[:, j, 0] += 0.65 * fwd
            bad[:, j, 1] += 0.80 * drop
    elif fault_type == "elbow_swing_curl":
        el_fwd = facing * np.random.uniform(0.24, 0.46) * s2d * w
        el_drop = np.random.uniform(0.18, 0.36) * s2d * w
        wr_fwd = facing * np.random.uniform(0.45, 0.82) * s2d * w
        wr_up = np.random.uniform(0.18, 0.38) * s2d * w
        for j in (5, 9):
            bad[:, j, 0] += el_fwd
            bad[:, j, 1] += el_drop
        for j in (6, 7, 10, 11, 21, 22, 23, 24):
            bad[:, j, 0] += wr_fwd
            bad[:, j, 1] -= wr_up
    elif fault_type == "torso_heave":
        ang = np.radians(-np.random.uniform(22.0, 38.0) * w) * facing
        c, s_sin = np.cos(ang), np.sin(ang)
        piv = bad[:, 0, :2].copy()
        for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24):
            rx = bad[:, j, 0] - piv[:, 0]
            ry = bad[:, j, 1] - piv[:, 1]
            bad[:, j, 0] = piv[:, 0] + c * rx - s_sin * ry
            bad[:, j, 1] = piv[:, 1] + s_sin * rx + c * ry
    else:
        hike = np.random.uniform(0.28, 0.50) * s2d * w_sust
        for j in (5, 9):
            bad[:, j, 1] -= hike
        for j in (6, 7, 10, 11, 21, 22, 23, 24):
            bad[:, j, 1] -= 0.70 * hike

    bad[:, :, :2] += np.random.normal(0.0, 0.015 * s2d, bad[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_floor_skull_crusher(sequence):
    """Aspect-ratio-invariant 2D sagittal Floor Skull Crusher faults: floor bench press drop, forward upper-arm swing toward hips, backward pullover swing behind head, and shallow half-rep."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    sx = max(float(np.percentile(np.abs(bad[:, 0, 0] - bad[:, 2, 0]), 90)), 0.04)
    sy = max(float(np.percentile(np.abs(bad[:, 2, 1] - np.minimum(bad[:, 6, 1], bad[:, 10, 1])), 90)), 0.04)
    facing = skull_crusher_facing_sign(bad)

    el = 0.5 * (
        _ang2d(bad[:, 4, :2], bad[:, 5, :2], bad[:, 6, :2])
        + _ang2d(bad[:, 8, :2], bad[:, 9, :2], bad[:, 10, :2])
    )
    lo_e, hi_e = float(np.percentile(el, 10)), float(np.percentile(el, 90))
    w = (
        np.clip((hi_e - el) / (hi_e - lo_e), 0.0, 1.0).astype(np.float32)
        if (hi_e - lo_e) > 12.0
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )

    fault_type = np.random.choice(["floor_press_drop", "fwd_hip_swing", "bwd_pullover_swing", "shallow_half"], p=[0.30, 0.30, 0.25, 0.15])
    if fault_type == "floor_press_drop":
        # Elbows & wrists drop straight down toward shoulder/mat level (+y downward in MediaPipe -> floor bench press!)
        drop = np.random.uniform(0.36, 0.56) * sy * w
        for j in (5, 9, 6, 7, 10, 11, 21, 22, 23, 24):
            bad[:, j, 1] += drop
    elif fault_type == "fwd_hip_swing":
        # Whole arm rotates forward toward hips (+facing*X, +Y downward) as elbow folds (classic momentum swing!)
        deg = np.random.uniform(36.0, 56.0) * (0.25 + 0.75 * w)
        ang = np.radians(deg) * facing
        c, s_sin = np.cos(ang), np.sin(ang)
        piv_x, piv_y = bad[:, 2, 0].copy(), bad[:, 2, 1].copy()
        for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
            rx = (bad[:, j, 0] - piv_x) / sx
            ry = (bad[:, j, 1] - piv_y) / sy
            bad[:, j, 0] = piv_x + (c * rx - s_sin * ry) * sx
            bad[:, j, 1] = piv_y + (s_sin * rx + c * ry) * sy
    elif fault_type == "bwd_pullover_swing":
        # Whole arm swings far behind the head (-facing*X, +Y downward -> lat pullover cheat!)
        deg = np.random.uniform(38.0, 58.0) * (0.25 + 0.75 * w)
        ang = np.radians(-deg) * facing
        c, s_sin = np.cos(ang), np.sin(ang)
        piv_x, piv_y = bad[:, 2, 0].copy(), bad[:, 2, 1].copy()
        for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
            rx = (bad[:, j, 0] - piv_x) / sx
            ry = (bad[:, j, 1] - piv_y) / sy
            bad[:, j, 0] = piv_x + (c * rx - s_sin * ry) * sx
            bad[:, j, 1] = piv_y + (s_sin * rx + c * ry) * sy
    else:
        # Shallow half-rep (barely bends elbows before locking back out -> el_min > 102°)
        top_idx = int(np.argmax(el))
        keep_bend = float(np.random.uniform(0.22, 0.38))
        top_pose = bad[top_idx, :, :2].copy()
        for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
            bad[:, j, :2] = top_pose[j] + keep_bend * (bad[:, j, :2] - top_pose[j])

    bad[:, :, 0] += np.random.normal(0.0, 0.012 * sx, bad[:, :, 0].shape).astype(np.float32)
    bad[:, :, 1] += np.random.normal(0.0, 0.012 * sy, bad[:, :, 1].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_plank_triceps_extension(sequence):
    """Aspect-ratio-invariant 2D sagittal Plank Triceps Extension faults: banana-back hip sag, A-frame hip pike, kneeling cheat, and staggered one-arm walk-up."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    sx = max(float(np.percentile(np.abs(bad[:, 2, 0] - bad[:, 0, 0]), 90)), 0.05)
    sy = max(float(np.percentile(np.abs(np.maximum(bad[:, 6, 1], bad[:, 10, 1]) - bad[:, 2, 1]), 90)), 0.05)
    facing = plank_triceps_facing_sign(bad)

    el = 0.5 * (
        _ang2d(bad[:, 4, :2], bad[:, 5, :2], bad[:, 6, :2])
        + _ang2d(bad[:, 8, :2], bad[:, 9, :2], bad[:, 10, :2])
    )
    lo_e, hi_e = float(np.percentile(el, 10)), float(np.percentile(el, 90))
    w = (
        np.clip((el - lo_e) / (hi_e - lo_e), 0.0, 1.0).astype(np.float32)
        if (hi_e - lo_e) > 12.0
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )
    w_sust = 0.55 + 0.45 * w

    fault_type = np.random.choice(["hip_sag", "hip_pike", "kneeling_cheat", "staggered_press"], p=[0.35, 0.30, 0.20, 0.15])
    if fault_type == "hip_sag":
        # Unmistakable downward banana-back hip sag (+y in MediaPipe, cleanly separated below 140°)
        sag = np.random.uniform(0.50, 0.78) * sy * w_sust
        for j in (12, 16):
            bad[:, j, 1] += sag
        for j in (13, 17):
            bad[:, j, 1] += 0.55 * sag
    elif fault_type == "hip_pike":
        # Unmistakable upward A-frame butt pike (-y in MediaPipe, cleanly separated below 138°)
        pike = np.random.uniform(0.52, 0.80) * sy * w_sust
        for j in (12, 16):
            bad[:, j, 1] -= pike
        for j in (13, 17):
            bad[:, j, 1] -= 0.45 * pike
    elif fault_type == "kneeling_cheat":
        # Knees dropped onto the floor (clear knee flexion < 125°)
        drop = np.random.uniform(0.48, 0.72) * sy * w_sust
        for j in (13, 17):
            bad[:, j, 1] += drop
        for j in (12, 16):
            bad[:, j, 1] += 0.25 * drop
    else:
        # Staggered one-arm-at-a-time walk-up: one elbow stays low/back while the other presses up
        lag_side = np.random.choice(["left", "right"])
        lag_y = np.random.uniform(0.32, 0.52) * sy * w
        lag_x = -facing * np.random.uniform(0.24, 0.40) * sx * w
        if lag_side == "left":
            bad[:, 5, 1] += lag_y; bad[:, 5, 0] += lag_x
            bad[:, 4, 1] += 0.45 * lag_y
        else:
            bad[:, 9, 1] += lag_y; bad[:, 9, 0] += lag_x
            bad[:, 8, 1] += 0.45 * lag_y

    bad[:, :, 0] += np.random.normal(0.0, 0.012 * sx, bad[:, :, 0].shape).astype(np.float32)
    bad[:, :, 1] += np.random.normal(0.0, 0.012 * sy, bad[:, :, 1].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_seated_knee_tucks(sequence):
    """Z-free 2D seated knee tuck faults clearly separated from clean chest tucks."""
    bad = np.copy(sequence).astype(np.float32)
    s2d = max(float(np.mean(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1))), 0.10)
    w = np.sin(np.linspace(0.0, np.pi, len(bad), dtype=np.float32))
    w_sust = 0.75 + 0.25 * w
    knee_x = 0.5 * (bad[:, 13, 0] + bad[:, 17, 0])
    hip_x = 0.5 * (bad[:, 12, 0] + bad[:, 16, 0])
    facing = 1.0 if float(np.mean(knee_x - hip_x)) >= 0.0 else -1.0

    fault_type = np.random.choice(["back_collapse", "high_legs", "leg_split", "hands_off"], p=[0.35, 0.25, 0.20, 0.20])
    if fault_type == "back_collapse":
        deg = np.random.uniform(34.0, 52.0) * w_sust
        ang = np.radians(-deg) * facing
        c, s = np.cos(ang), np.sin(ang)
        piv = bad[:, 0, :2].copy()
        for j in (1, 2, 3, 4, 8, 20):
            rx = bad[:, j, 0] - piv[:, 0]
            ry = bad[:, j, 1] - piv[:, 1]
            bad[:, j, 0] = piv[:, 0] + c * rx - s * ry
            bad[:, j, 1] = piv[:, 1] + s * rx + c * ry
    elif fault_type == "high_legs":
        lift = np.random.uniform(0.55, 0.90) * s2d * w_sust
        for j in (13, 17):
            bad[:, j, 1] -= lift
    elif fault_type == "leg_split":
        split = np.random.uniform(0.40, 0.72) * s2d * w
        sign = np.random.choice([-1.0, 1.0])
        bad[:, 13, 1] += sign * split
        bad[:, 17, 1] -= sign * split
    else:
        fwd = facing * np.random.uniform(0.65, 1.15) * s2d * w_sust
        up = np.random.uniform(0.35, 0.85) * s2d * w_sust
        for j in (5, 9):
            bad[:, j, 0] += 0.5 * fwd
            bad[:, j, 1] -= 0.4 * up
        for j in (6, 7, 10, 11, 21, 22, 23, 24):
            bad[:, j, 0] += fwd
            bad[:, j, 1] -= up

    bad[:, :, :2] += np.random.normal(0.0, 0.015 * s2d, bad[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_tricep_dips(sequence):
    """Aspect-ratio-invariant 2D sagittal Bench Triceps Dip faults: bent knees, forward hip drift + torso hunch, true upward shoulder shrug (-y toward nose), and shallow half dip."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    sx = max(float(np.percentile(np.abs(0.5 * (bad[:, 13, 0] + bad[:, 17, 0]) - bad[:, 0, 0]), 90)), 0.04)
    sy = max(float(np.percentile(np.abs(bad[:, 0, 1] - bad[:, 2, 1]), 90)), 0.05)
    facing = tricep_dips_facing_sign(bad)

    el = 0.5 * (
        _ang2d(bad[:, 4, :2], bad[:, 5, :2], bad[:, 6, :2])
        + _ang2d(bad[:, 8, :2], bad[:, 9, :2], bad[:, 10, :2])
    )
    lo_e, hi_e = float(np.percentile(el, 10)), float(np.percentile(el, 90))
    w = (
        np.clip((hi_e - el) / (hi_e - lo_e), 0.0, 1.0).astype(np.float32)
        if (hi_e - lo_e) > 12.0
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )
    w_sust = 0.60 + 0.40 * w

    fault_type = np.random.choice(["bent_knees", "hip_drift_lean", "shoulder_shrug", "shallow_half"], p=[0.30, 0.30, 0.25, 0.15])
    if fault_type == "bent_knees":
        # Pull ankles back under knees (matches REQUIRE_STRAIGHT_LEGS=True and train_bad_5..11!)
        an_back = -facing * np.random.uniform(0.65, 1.15) * sx * w_sust
        kn_up = -np.random.uniform(0.10, 0.28) * sy * w_sust
        for j in (14, 15, 18, 19):
            bad[:, j, 0] += an_back
        for j in (13, 17):
            bad[:, j, 1] += kn_up
    elif fault_type == "hip_drift_lean":
        # Hips drift far forward away from planted hands on bench + torso hunches forward
        wr_back = -facing * np.random.uniform(0.55, 0.95) * sx * w_sust
        el_back = -facing * np.random.uniform(0.35, 0.65) * sx * w_sust
        sh_fwd = facing * np.random.uniform(0.28, 0.52) * sx * w_sust
        sh_drop = np.random.uniform(0.10, 0.22) * sy * w_sust
        for j in (6, 7, 10, 11, 21, 22, 23, 24):
            bad[:, j, 0] += wr_back
        for j in (5, 9):
            bad[:, j, 0] += el_back
        for j in (2, 3, 4, 8, 20):
            bad[:, j, 0] += sh_fwd
            bad[:, j, 1] += sh_drop
    elif fault_type == "shoulder_shrug":
        # True shoulder shrug in MediaPipe: shoulders rise UP (-y) toward ears/nose at bottom while head sinks (+y)!
        shrug = np.random.uniform(0.22, 0.38) * sy * (0.35 + 0.65 * w)
        for j in (4, 8):
            bad[:, j, 1] -= shrug
        bad[:, 3, 1] += 0.35 * shrug
    else:
        # Shallow half-dip (stays well above 118° elbow)
        top_idx = int(np.argmax(el))
        keep_dip = float(np.random.uniform(0.22, 0.38))
        top_pose = bad[top_idx, :, :2].copy()
        for j in (0, 1, 2, 3, 4, 5, 8, 9, 12, 13, 16, 17, 20):
            bad[:, j, :2] = top_pose[j] + keep_dip * (bad[:, j, :2] - top_pose[j])

    bad[:, :, 0] += np.random.normal(0.0, 0.012 * sx, bad[:, :, 0].shape).astype(np.float32)
    bad[:, :, 1] += np.random.normal(0.0, 0.012 * sy, bad[:, :, 1].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_lying_leg_raise(sequence):
    """Z-free 2D sagittal lying leg raise faults cleanly separated from straight 90° raises: bent knees, half raise, over-raise rollover, and leg split."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    s2d = max(float(np.percentile(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1), 90)), 0.05)
    facing = leg_raise_facing_sign(bad)

    an_y = 0.5 * (bad[:, 14, 1] + bad[:, 18, 1])
    lo_y, hi_y = float(np.percentile(an_y, 10)), float(np.percentile(an_y, 90))
    w = (
        np.clip((hi_y - an_y) / (hi_y - lo_y), 0.0, 1.0).astype(np.float32)
        if (hi_y - lo_y) > 0.04 * s2d
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )
    w_sust = 0.50 + 0.50 * w

    fault_type = np.random.choice(["bent_knees", "half_raise", "over_raise_swing", "leg_split"], p=[0.35, 0.25, 0.25, 0.15])
    if fault_type == "bent_knees":
        # Bend knees sharply into a knee-tuck cheat (clear knee angle drop < 110°)
        kn_back = -facing * np.random.uniform(0.32, 0.52) * s2d * w_sust
        an_drop = np.random.uniform(0.55, 0.88) * s2d * w_sust
        an_back = -facing * np.random.uniform(0.22, 0.40) * s2d * w_sust
        for j in (13, 17):
            bad[:, j, 0] += kn_back
        for j in (14, 15, 18, 19):
            bad[:, j, 0] += an_back
            bad[:, j, 1] += an_drop
    elif fault_type == "half_raise":
        # Shallow half-raise (stays well below 60° vertical)
        bot_idx = int(np.argmax(an_y))
        keep_lift = float(np.random.uniform(0.24, 0.42))
        bot_pose = bad[bot_idx, :, :2].copy()
        for j in (13, 14, 15, 17, 18, 19):
            bad[:, j, :2] = bot_pose[j] + keep_lift * (bad[:, j, :2] - bot_pose[j])
    elif fault_type == "over_raise_swing":
        # Severe over-raise momentum swing past vertical toward head (> 130°) + pelvis rollover off mat
        deg = np.random.uniform(38.0, 58.0) * w
        ang = np.radians(-deg) * facing
        c, s_sin = np.cos(ang), np.sin(ang)
        piv = bad[:, 0, :2].copy()
        for j in (13, 14, 15, 17, 18, 19):
            rx = bad[:, j, 0] - piv[:, 0]
            ry = bad[:, j, 1] - piv[:, 1]
            bad[:, j, 0] = piv[:, 0] + c * rx - s_sin * ry
            bad[:, j, 1] = piv[:, 1] + s_sin * rx + c * ry
        hip_roll = np.random.uniform(0.24, 0.40) * s2d * w
        for j in (12, 16, 13, 14, 15, 17, 18, 19):
            bad[:, j, 1] -= hip_roll
    else:
        # Clear scissor / uneven leg split during the raise
        split = np.random.uniform(0.48, 0.78) * s2d * w
        sign = np.random.choice([-1.0, 1.0])
        bad[:, 13, 1] += 0.55 * sign * split
        bad[:, 17, 1] -= 0.55 * sign * split
        for j in (14, 15):
            bad[:, j, 1] += sign * split
        for j in (18, 19):
            bad[:, j, 1] -= sign * split

    bad[:, :, :2] += np.random.normal(0.0, 0.012 * s2d, bad[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_reverse_curl(sequence):
    """Z-free 2D sagittal Reverse Curl faults cleanly separated from pinned-elbow curls: forward front-delt elbow swing, torso lean-back heave + hip thrust, backward elbow drag (rowing cheat), and shallow half-curl."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    s2d = max(float(np.percentile(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1), 90)), 0.05)
    facing = reverse_curl_facing_sign(bad)

    el = 0.5 * (
        _ang2d(bad[:, 4, :2], bad[:, 5, :2], bad[:, 6, :2])
        + _ang2d(bad[:, 8, :2], bad[:, 9, :2], bad[:, 10, :2])
    )
    lo_e, hi_e = float(np.percentile(el, 10)), float(np.percentile(el, 90))
    w = (
        np.clip((hi_e - el) / (hi_e - lo_e), 0.0, 1.0).astype(np.float32)
        if (hi_e - lo_e) > 12.0
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )

    fault_type = np.random.choice(["elbow_swing_fwd", "torso_lean_back", "elbow_drag_back", "shallow_half"], p=[0.35, 0.30, 0.20, 0.15])
    if fault_type == "elbow_swing_fwd":
        # Whole arm rotates far forward & upward (+facing*X, -Y) around shoulder -> classic front-delt elbow swing!
        deg = np.random.uniform(36.0, 56.0) * w
        ang = np.radians(-deg) * facing
        c, s_sin = np.cos(ang), np.sin(ang)
        piv_x, piv_y = bad[:, 2, 0].copy(), bad[:, 2, 1].copy()
        for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
            rx = bad[:, j, 0] - piv_x
            ry = bad[:, j, 1] - piv_y
            bad[:, j, 0] = piv_x + c * rx - s_sin * ry
            bad[:, j, 1] = piv_y + s_sin * rx + c * ry
    elif fault_type == "torso_lean_back":
        # Body momentum heave: shoulders lean backward (-facing*X) around hips + hips thrust forward (+facing*X)!
        deg = np.random.uniform(20.0, 34.0) * w
        ang = np.radians(-deg) * facing
        c, s_sin = np.cos(ang), np.sin(ang)
        piv_x, piv_y = bad[:, 0, 0].copy(), bad[:, 0, 1].copy()
        for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24):
            rx = bad[:, j, 0] - piv_x
            ry = bad[:, j, 1] - piv_y
            bad[:, j, 0] = piv_x + c * rx - s_sin * ry
            bad[:, j, 1] = piv_y + s_sin * rx + c * ry
        hip_fwd = facing * np.random.uniform(0.16, 0.28) * s2d * w
        for j in (12, 16):
            bad[:, j, 0] += hip_fwd
    elif fault_type == "elbow_drag_back":
        # Backward elbow drag behind ribs (-facing*X, -Y upward -> rowing cheat!)
        deg = np.random.uniform(32.0, 48.0) * w
        ang = np.radians(deg) * facing
        c, s_sin = np.cos(ang), np.sin(ang)
        piv_x, piv_y = bad[:, 2, 0].copy(), bad[:, 2, 1].copy()
        for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
            rx = bad[:, j, 0] - piv_x
            ry = bad[:, j, 1] - piv_y
            bad[:, j, 0] = piv_x + c * rx - s_sin * ry
            bad[:, j, 1] = piv_y + s_sin * rx + c * ry
    else:
        # Shallow half-curl (barely lifts forearms before dropping -> el_min > 100°)
        bot_idx = int(np.argmax(el))
        keep_curl = float(np.random.uniform(0.22, 0.38))
        bot_pose = bad[bot_idx, :, :2].copy()
        for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
            bad[:, j, :2] = bot_pose[j] + keep_curl * (bad[:, j, :2] - bot_pose[j])

    bad[:, :, :2] += np.random.normal(0.0, 0.012 * s2d, bad[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


def generate_augmented_bad_concentration_curl(sequence):
    """Aspect-ratio-invariant 2D front-view Concentration Curl faults on the active working arm: elbow lift/unpin off thigh, torso rock + shoulder heave, outward lateral curl drift, and shallow half-curl."""
    bad = np.copy(sequence).astype(np.float32)
    n = len(bad)
    work_left = _cc_working_is_left(bad)
    sh_j, el_j, wr_j = (4, 5, 6) if work_left else (8, 9, 10)
    opp_sh_j = 8 if work_left else 4

    sx = max(float(np.percentile(np.abs(bad[:, 4, 0] - bad[:, 8, 0]), 90)), 0.04)
    sy = max(float(np.percentile(np.abs(bad[:, el_j, 1] - bad[:, sh_j, 1]) + np.abs(bad[:, wr_j, 1] - bad[:, el_j, 1]), 90)), 0.05)
    # Outward direction away from body midline (+1 or -1 in raw X)
    out_dir = 1.0 if float(np.mean(bad[:, sh_j, 0] - bad[:, opp_sh_j, 0])) >= 0.0 else -1.0

    el = _ang2d(bad[:, sh_j, :2], bad[:, el_j, :2], bad[:, wr_j, :2])
    lo_e, hi_e = float(np.percentile(el, 10)), float(np.percentile(el, 90))
    w = (
        np.clip((hi_e - el) / (hi_e - lo_e), 0.0, 1.0).astype(np.float32)
        if (hi_e - lo_e) > 12.0
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )

    fault_type = np.random.choice(["elbow_lift_unpin", "torso_rock_heave", "outward_curl_drift", "shallow_half"], p=[0.35, 0.30, 0.20, 0.15])
    if fault_type == "elbow_lift_unpin":
        # Working elbow lifts unmistakably off inner thigh (-y upward -> el_lift >= 0.36) & drifts outward during curl!
        lift = np.random.uniform(0.36, 0.56) * sy * w
        out_s = out_dir * np.random.uniform(0.18, 0.34) * sx * w
        bad[:, el_j, 1] -= lift
        bad[:, el_j, 0] += out_s
        bad[:, wr_j, 1] -= 0.85 * lift
        bad[:, wr_j, 0] += out_s
    elif fault_type == "torso_rock_heave":
        # Unmistakable dynamic torso sway away from working arm (sway >= 0.42) + working-shoulder heave (-y)!
        rock_x = -out_dir * np.random.uniform(0.42, 0.66) * sx * w
        heave_y = np.random.uniform(0.22, 0.36) * sy * w
        for j in (4, 8):
            bad[:, j, 0] += rock_x
        bad[:, sh_j, 1] -= heave_y
        bad[:, opp_sh_j, 1] += 0.55 * heave_y
        bad[:, el_j, 0] += 0.45 * rock_x
        bad[:, el_j, 1] -= 0.60 * heave_y
        bad[:, wr_j, 0] += 0.45 * rock_x
        bad[:, wr_j, 1] -= 0.60 * heave_y
    elif fault_type == "outward_curl_drift":
        # Forearm & wrist swing wide outward away from chest/shoulder (wrXo >= +0.85)!
        drift_x = out_dir * np.random.uniform(0.58, 0.92) * sx * (0.35 + 0.65 * w)
        bad[:, wr_j, 0] += drift_x
        bad[:, el_j, 0] += 0.25 * drift_x
    else:
        # Unmistakable shallow half-curl (el_min >= 100°, cleanly separated from GOOD <= 82°)
        bot_idx = int(np.argmax(el))
        keep_curl = float(np.random.uniform(0.20, 0.36))
        bot_pose = bad[bot_idx, :, :2].copy()
        for j in (el_j, wr_j):
            bad[:, j, :2] = bot_pose[j] + keep_curl * (bad[:, j, :2] - bot_pose[j])

    bad[:, :, 0] += np.random.normal(0.0, 0.012 * sx, bad[:, :, 0].shape).astype(np.float32)
    bad[:, :, 1] += np.random.normal(0.0, 0.012 * sy, bad[:, :, 1].shape).astype(np.float32)
    _enforce_ntu_midline(bad)
    return bad


GOOD_2D_AUGMENTERS = {
    "dumbbell_kickback": augment_dumbbell_kickback_2d,
    "seated_knee_tucks": augment_seated_knee_tucks_2d,
    "squat": augment_squat_2d,
    "pullup": augment_pullup_2d,
    "sit_up": augment_situp_2d,
    "lying_leg_raise": augment_lying_leg_raise_2d,
    "decline_pushup": augment_decline_pushup_2d,
    "good_morning": augment_good_morning_2d,
    "renegade_row": augment_renegade_row_2d,
    "plank_triceps_extension": augment_plank_triceps_2d,
    "tricep_dips": augment_tricep_dips_2d,
    "floor_skull_crusher": augment_floor_skull_crusher_2d,
    "standing_overhead_extension": augment_standing_overhead_extension_2d,
    "concentration_curl": augment_concentration_curl_2d,
    "reverse_curl": augment_reverse_curl_2d,
}

SYNTHETIC_BAD_GENERATORS = {
    "pullup": generate_augmented_bad_pullup,
    "sit_up": generate_augmented_bad_sit_up,
    "decline_pushup": generate_augmented_bad_decline_pushup,
    "renegade_row": generate_augmented_bad_renegade_row,
    "good_morning": generate_augmented_bad_good_morning,
    "standing_overhead_extension": generate_augmented_bad_standing_overhead_extension,
    "dumbbell_kickback": generate_augmented_bad_dumbbell_kickback,
    "floor_skull_crusher": generate_augmented_bad_floor_skull_crusher,
    "plank_triceps_extension": generate_augmented_bad_plank_triceps_extension,
    "seated_knee_tucks": generate_augmented_bad_seated_knee_tucks,
    "lying_leg_raise": generate_augmented_bad_lying_leg_raise,
    "reverse_curl": generate_augmented_bad_reverse_curl,
    "concentration_curl": generate_augmented_bad_concentration_curl,
    "tricep_dips": generate_augmented_bad_tricep_dips,
    "squat": generate_augmented_bad_squat,
}

EXERCISE_NORMALIZERS = {
    "dumbbell_kickback": normalize_kickback_sagittal,
    "seated_knee_tucks": normalize_seated_sagittal,
    "squat": normalize_squat_sagittal,
    "pullup": normalize_pullup_front_2d,
    "sit_up": normalize_situp_sagittal,
    "lying_leg_raise": normalize_leg_raise_sagittal,
    "decline_pushup": normalize_decline_pushup_sagittal,
    "good_morning": normalize_good_morning_sagittal,
    "renegade_row": normalize_renegade_row_sagittal,
    "plank_triceps_extension": normalize_plank_triceps_sagittal,
    "tricep_dips": normalize_tricep_dips_sagittal,
    "floor_skull_crusher": normalize_skull_crusher_sagittal,
    "standing_overhead_extension": normalize_overhead_ext_sagittal,
    "concentration_curl": normalize_concentration_curl_front_2d,
    "reverse_curl": normalize_reverse_curl_sagittal,
}


# ==========================================
# 4. EXTRACTION, AUGMENTATION & NORMALIZATION PIPELINE
# ==========================================
def _load_rep_chunks(folder, exercise):
    chunks_out = []
    if not os.path.exists(folder):
        return chunks_out

    for subject in sorted(os.listdir(folder)):
        subject_dir = os.path.join(folder, subject)
        if not os.path.isdir(subject_dir):
            continue

        joints_path = os.path.join(subject_dir, "joints3d_25", f"{exercise}.json")
        ann_path = os.path.join(subject_dir, "rep_ann.json")
        if not (os.path.exists(joints_path) and os.path.exists(ann_path)):
            continue

        with open(joints_path, "r") as f:
            motion_data = json.load(f).get("joints3d_25", [])
        with open(ann_path, "r") as f:
            rep_boundaries = json.load(f).get(exercise, [])

        if len(motion_data) < 4 or not rep_boundaries:
            continue

        arr_chk = None
        if exercise in SIDE_VIEW_2D_EXERCISES:
            arr_chk = np.array(motion_data, dtype=np.float32)
            tl_chk = np.maximum(np.hypot(arr_chk[:, 2, 0] - arr_chk[:, 0, 0], arr_chk[:, 2, 1] - arr_chk[:, 0, 1]), 0.20)
            if float(np.mean(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]) / tl_chk)) > 0.65:
                continue
            if exercise == "seated_knee_tucks" and folder == "train_bad":
                n_chk = normalize_seated_sagittal(sample_frames(motion_data, SEQUENCE_LENGTH))
                lean_chk = float(np.degrees(np.arctan2(float(np.mean(n_chk[:, 0, 0])), max(float(np.mean(n_chk[:, 0, 1])), 1e-6))))
                wr_x_chk = float(np.mean(0.5 * (n_chk[:, 6, 0] + n_chk[:, 10, 0])))
                wr_y_chk = float(np.mean(0.5 * (n_chk[:, 6, 1] + n_chk[:, 10, 1])))
                spl_chk = float(np.max(np.abs(n_chk[:, 13, 1] - n_chk[:, 17, 1])))
                if not (lean_chk > 55.0 or wr_x_chk > 0.50 or wr_y_chk < 0.55 or spl_chk > 0.28):
                    continue
            elif exercise == "dumbbell_kickback" and folder == "train_bad":
                ua_l = _ang2d(arr_chk[:, 12, :2], arr_chk[:, 4, :2], arr_chk[:, 5, :2])
                ua_r = _ang2d(arr_chk[:, 16, :2], arr_chk[:, 8, :2], arr_chk[:, 9, :2])
                el_l = _ang2d(arr_chk[:, 4, :2], arr_chk[:, 5, :2], arr_chk[:, 6, :2])
                el_r = _ang2d(arr_chk[:, 8, :2], arr_chk[:, 9, :2], arr_chk[:, 10, :2])
                tilt = np.degrees(np.arctan2(np.abs(arr_chk[:, 2, 0] - arr_chk[:, 0, 0]), np.maximum(np.abs(arr_chk[:, 0, 1] - arr_chk[:, 2, 1]), 1e-6)))
                hike_l = (np.minimum(arr_chk[:, 4, 1], arr_chk[:, 12, 1]) - arr_chk[:, 5, 1]) / tl_chk
                hike_r = (np.minimum(arr_chk[:, 8, 1], arr_chk[:, 16, 1]) - arr_chk[:, 9, 1]) / tl_chk
                ua_mx = float(np.maximum(ua_l, ua_r).max())
                el_mn = float(np.minimum(el_l, el_r).min())
                el_mx = float(np.maximum(el_l, el_r).max())
                tilt_rng = float(tilt.max() - tilt.min())
                hike_mx = float(np.maximum(hike_l, hike_r).max())
                if ua_mx < 48.0 and el_mn > 52.0 and el_mx > 148.0 and tilt_rng < 18.0 and hike_mx < 0.14:
                    continue

        rep_pairs = (
            rep_boundaries
            if isinstance(rep_boundaries[0], list)
            else [[rep_boundaries[i], rep_boundaries[i + 1]] for i in range(len(rep_boundaries) - 1)]
        )

        # Auto-segment front-view Concentration Curl clips into individual extended->peak->extended reps (capped at 10/clip!)
        if exercise == "concentration_curl":
            arr_cc = np.array(motion_data, dtype=np.float32)
            th_cc = np.maximum(np.abs(arr_cc[:, 0, 1] - arr_cc[:, 2, 1]), 0.10)
            sp_cc = float(np.mean(np.abs(arr_cc[:, 4, 0] - arr_cc[:, 8, 0]) / th_cc))
            if sp_cc < 0.35:
                continue  # Front / slight 3/4 view only
            seg_pairs = []
            for pair in rep_pairs:
                st = max(0, int(pair[0]))
                en = min(len(motion_data), int(pair[1]))
                if (en - st) >= 95:
                    for rs, re in _segment_concentration_curl_reps(arr_cc[st:en]):
                        seg_pairs.append((st + rs, st + re))
                elif (en - st) >= 12:
                    seg_pairs.append((st, en))
            subj_chunks = []
            for st, en in seg_pairs:
                sub = arr_cc[st:en]
                w_left = _cc_working_is_left(sub)
                sh_j, el_j, wr_j = (4, 5, 6) if w_left else (8, 9, 10)
                opp_sh_j = 8 if w_left else 4
                el = _ang2d(sub[:, sh_j, :2], sub[:, el_j, :2], sub[:, wr_j, :2])
                sx_s = max(float(np.percentile(np.abs(sub[:, 4, 0] - sub[:, 8, 0]), 90)), 0.04)
                sy_s = max(float(np.percentile(np.abs(sub[:, el_j, 1] - sub[:, sh_j, 1]) + np.abs(sub[:, wr_j, 1] - sub[:, el_j, 1]), 90)), 0.05)
                el_yn = (sub[:, el_j, 1] - sub[:, sh_j, 1]) / sy_s
                el_lift = float(el_yn.max() - el_yn.min())
                el_ymin = float(el_yn.min())
                ua_tilt = np.degrees(np.arctan2((sub[:, sh_j, 0] - sub[:, el_j, 0]) / sx_s, np.maximum(el_yn, 0.08)))
                ua_rng = float(np.ptp(ua_tilt))
                sway = float(np.ptp((sub[:, 2, 0] - sub[:, 0, 0]) / sx_s))
                sh_tilt = float(np.ptp((sub[:, 4, 1] - sub[:, 8, 1]) / sy_s))
                out_dir = 1.0 if float(np.mean(sub[:, sh_j, 0] - sub[:, opp_sh_j, 0])) >= 0.0 else -1.0
                wr_out = float(np.max(((sub[:, wr_j, 0] - sub[:, sh_j, 0]) * out_dir) / sx_s))
                el_min, el_max = float(el.min()), float(el.max())
                if (en - st) < 20 or el_min > 120.0 or (el_max - el_min) < 22.0:
                    continue  # Skip tiny start fragments & idle extended-hold slices
                if folder == "train":
                    # Clean Good-Form boundary across all 8 valid train clips (recovers ~22 clean reps while 100% purging corrupt clips 8 & 9!)
                    if el_min > 82.0 or el_max < 132.0 or el_ymin < 0.28 or el_lift > 0.24 or ua_rng > 46.0 or sway > 0.28 or sh_tilt > 0.20 or wr_out > 0.54:
                        continue
                elif folder == "train_bad":
                    # Keep ONLY bad segments with an unmistakable 2D fault inside the 10 active ST-GCN joints
                    # (purges label-conflicting clean-looking bad_1/2/3/5/7 that caused 41% holdout recall; keeps bad_4 + bad_6!)
                    has_fault = (
                        (el_ymin < 0.25) or (el_lift >= 0.30) or (ua_rng >= 50.0)
                        or (sway >= 0.32) or (sh_tilt >= 0.28) or (wr_out >= 0.60)
                        or (el_min > 92.0) or (el_max < 124.0)
                    )
                    if not has_fault:
                        continue
                sampled = sample_frames(motion_data[st:en], SEQUENCE_LENGTH)
                if any(np.max(np.abs(sampled - prev)) < 1e-4 for prev in subj_chunks):
                    continue
                subj_chunks.append(sampled)
            if len(subj_chunks) > 10:
                keep_idx = np.linspace(0, len(subj_chunks) - 1, 10, dtype=int)
                subj_chunks = [subj_chunks[i] for i in keep_idx]
            for item in subj_chunks:
                if not any(np.max(np.abs(item - prev)) < 1e-4 for prev in chunks_out):
                    chunks_out.append(item)
            continue

        # Auto-segment front/back-view pull-up clips into individual hang->top->hang reps and filter side-view / broken clips
        if exercise == "pullup":
            arr_pu = np.array(motion_data, dtype=np.float32)
            tl_pu = np.maximum(np.hypot(arr_pu[:, 2, 0] - arr_pu[:, 0, 0], arr_pu[:, 2, 1] - arr_pu[:, 0, 1]), 0.15)
            sp_pu = float(np.mean(np.abs(arr_pu[:, 4, 0] - arr_pu[:, 8, 0]) / tl_pu))
            if sp_pu < 0.22:
                continue  # Drop strict side-view clips (e.g., g05_c03/c04, g14, g21, g25, pullup_bad_2)
            seg_pairs = []
            for pair in rep_pairs:
                st = max(0, int(pair[0]))
                en = min(len(motion_data), int(pair[1]))
                if (en - st) >= 95:
                    for rs, re in _segment_pullup_reps(arr_pu[st:en]):
                        seg_pairs.append((st + rs, st + re))
                elif (en - st) >= 10:
                    seg_pairs.append((st, en))
            for st, en in seg_pairs:
                sub = arr_pu[st:en]
                tl_s = np.maximum(np.hypot(sub[:, 2, 0] - sub[:, 0, 0], sub[:, 2, 1] - sub[:, 0, 1]), 0.15)
                sh_w_s = np.maximum(np.abs(sub[:, 4, 0] - sub[:, 8, 0]), 0.06)
                el_l = _ang2d(sub[:, 4, :2], sub[:, 5, :2], sub[:, 6, :2])
                el_r = _ang2d(sub[:, 8, :2], sub[:, 9, :2], sub[:, 10, :2])
                el_avg = 0.5 * (el_l + el_r)
                bar_y = 0.5 * (sub[:, 6, 1] + sub[:, 10, 1])
                ng_min = float(np.min((sub[:, 3, 1] - bar_y) / tl_s))
                el_min, el_max = float(el_avg.min()), float(el_avg.max())
                asym_p90 = float(np.percentile(np.abs(el_l - el_r), 90))
                tilt_p90 = float(np.percentile(np.abs(sub[:, 4, 1] - sub[:, 8, 1]) / tl_s, 90))
                sway_p90 = float(np.percentile(np.abs(sub[:, 2, 0] - sub[:, 0, 0]) / sh_w_s, 90))
                if el_min > 125.0:
                    continue  # Skip idle dead-hang slices
                if folder == "train":
                    # Clean Good-Form pull-up boundary: full pull (el_min<=82° & ng_min<=0.06), hang stretch (el_max>=145°), balanced & stable
                    if el_min > 82.0 or el_max < 145.0 or ng_min > 0.06 or asym_p90 > 35.0 or sway_p90 > 0.42 or tilt_p90 > 0.14:
                        continue
                elif folder == "train_bad":
                    # Keep only bad clips with a visible upper-body fault in unmasked joints
                    if el_min <= 82.0 and el_max >= 145.0 and ng_min <= 0.02 and asym_p90 < 24.0 and tilt_p90 < 0.12 and sway_p90 < 0.35:
                        continue
                chunks_out.append(sample_frames(motion_data[st:en], SEQUENCE_LENGTH))
            continue

        # Auto-segment side-view sit-up clips into individual flat->vertical->flat reps and drop non-sit-up/noisy Penn clips
        if exercise == "sit_up" and arr_chk is not None:
            tl_su = np.maximum(np.hypot(arr_chk[:, 2, 0] - arr_chk[:, 0, 0], arr_chk[:, 2, 1] - arr_chk[:, 0, 1]), 0.15)
            sp_su = float(np.mean(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]) / tl_su))
            if sp_su > 0.46:
                continue  # Strict side view only
            seg_pairs = []
            for pair in rep_pairs:
                st = max(0, int(pair[0]))
                en = min(len(motion_data), int(pair[1]))
                if (en - st) >= 95:
                    for rs, re in _segment_situp_reps(arr_chk[st:en]):
                        seg_pairs.append((st + rs, st + re))
                elif (en - st) >= 12:
                    seg_pairs.append((st, en))
            for st, en in seg_pairs:
                sub = arr_chk[st:en]
                tl_s = np.maximum(np.hypot(sub[:, 2, 0] - sub[:, 0, 0], sub[:, 2, 1] - sub[:, 0, 1]), 0.15)
                tilt = np.degrees(np.arctan2(np.abs(sub[:, 2, 0] - sub[:, 0, 0]), np.maximum(sub[:, 0, 1] - sub[:, 2, 1], 1e-6)))
                hp = 0.5 * (_ang2d(sub[:, 4, :2], sub[:, 12, :2], sub[:, 13, :2]) + _ang2d(sub[:, 8, :2], sub[:, 16, :2], sub[:, 17, :2]))
                kn = 0.5 * (_ang2d(sub[:, 12, :2], sub[:, 13, :2], sub[:, 14, :2]) + _ang2d(sub[:, 16, :2], sub[:, 17, :2], sub[:, 18, :2]))
                an_y = 0.5 * (sub[:, 14, 1] + sub[:, 18, 1])
                foot_lift = float(np.max((np.percentile(an_y, 90) - an_y) / tl_s))
                wr_d_l = np.minimum(np.hypot(sub[:, 6, 0] - sub[:, 3, 0], sub[:, 6, 1] - sub[:, 3, 1]), np.hypot(sub[:, 6, 0] - sub[:, 4, 0], sub[:, 6, 1] - sub[:, 4, 1])) / tl_s
                wr_d_r = np.minimum(np.hypot(sub[:, 10, 0] - sub[:, 3, 0], sub[:, 10, 1] - sub[:, 3, 1]), np.hypot(sub[:, 10, 0] - sub[:, 8, 0], sub[:, 10, 1] - sub[:, 8, 1])) / tl_s
                wr_mean = float(np.mean(np.minimum(wr_d_l, wr_d_r)))
                wr_p90 = float(np.percentile(np.minimum(wr_d_l, wr_d_r), 90))
                t_min, t_max = float(tilt.min()), float(tilt.max())
                hp_min, kn_min, kn_max = float(hp.min()), float(kn.min()), float(kn.max())
                # Skip standing/static/non-sit-up clips (must lie flat >=62° and curl >=22°)
                if t_max < 62.0 or (t_max - t_min) < 22.0:
                    continue
                if folder == "train":
                    # Clean Good-Form sit-up boundary: flat start (>=68°), vertical top (<=32° & hp<=78°), bent knees (25°-128°), grounded feet (<=0.24), hands at ears/chest (<=0.65)
                    if t_max < 68.0 or t_min > 32.0 or hp_min > 78.0 or kn_min < 25.0 or kn_max > 128.0 or foot_lift > 0.24 or wr_mean > 0.65:
                        continue
                elif folder == "train_bad":
                    # Keep only bad segments with a visible 2D sagittal sit-up fault
                    if t_min <= 34.0 and hp_min <= 80.0 and foot_lift <= 0.26 and wr_p90 <= 0.72 and kn_max <= 130.0:
                        continue
                chunks_out.append(sample_frames(motion_data[st:en], SEQUENCE_LENGTH))
            continue

        # Auto-segment side-view lying leg raise clips into clean bottom->top->bottom reps, drop outliers & deduplicate exact twin clips
        if exercise == "lying_leg_raise" and arr_chk is not None:
            tl_lr = np.maximum(np.hypot(arr_chk[:, 2, 0] - arr_chk[:, 0, 0], arr_chk[:, 2, 1] - arr_chk[:, 0, 1]), 0.15)
            sp_lr = float(np.mean(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]) / tl_lr))
            if sp_lr > 0.44:
                continue  # Strict side view only (drops diagonal lying_leg_raise_10 & lying_leg_raise_2)
            seg_pairs = []
            for pair in rep_pairs:
                st = max(0, int(pair[0]))
                en = min(len(motion_data), int(pair[1]))
                if (en - st) >= 95:
                    for rs, re in _segment_leg_raise_reps(arr_chk[st:en]):
                        seg_pairs.append((st + rs, st + re))
                elif (en - st) >= 12:
                    seg_pairs.append((st, en))
            for st, en in seg_pairs:
                sub = arr_chk[st:en]
                tl_s = np.maximum(np.hypot(sub[:, 2, 0] - sub[:, 0, 0], sub[:, 2, 1] - sub[:, 0, 1]), 0.15)
                flex = 180.0 - 0.5 * (
                    _ang2d(sub[:, 4, :2], sub[:, 12, :2], sub[:, 13, :2])
                    + _ang2d(sub[:, 8, :2], sub[:, 16, :2], sub[:, 17, :2])
                )
                kn = 0.5 * (
                    _ang2d(sub[:, 12, :2], sub[:, 13, :2], sub[:, 14, :2])
                    + _ang2d(sub[:, 16, :2], sub[:, 17, :2], sub[:, 18, :2])
                )
                f_min, f_max = float(flex.min()), float(flex.max())
                kn_min = float(kn.min())
                rel_hip = (sub[:, 0, 1] - sub[:, 2, 1]) / tl_s
                arch_rng = float(np.percentile(rel_hip, 90) - np.percentile(rel_hip, 10))
                leg_split = float(np.max(np.abs(sub[:, 14, 1] - sub[:, 18, 1]) / tl_s))
                if f_max < 44.0 or (f_max - f_min) < 25.0:
                    continue
                if folder == "train":
                    # Clean Good-Form boundary: full raise (72°-120°), low bottom (<=38°), straight knees (>=128°), steady legs
                    if f_max < 72.0 or f_max > 120.0 or f_min > 38.0 or kn_min < 128.0 or leg_split > 0.30:
                        continue
                elif folder == "train_bad":
                    # Drop clean flat-head leg raises (e.g., bad_1/3/4); keep only unmistakable leg/core faults (over-raise >125°, shallow <65°, bent knee <122°, severe arch >=0.28, or leg split >=0.28)
                    if 65.0 <= f_max <= 125.0 and kn_min >= 122.0 and arch_rng < 0.28 and leg_split < 0.28:
                        continue
                sampled = sample_frames(motion_data[st:en], SEQUENCE_LENGTH)
                # Deduplicate exact duplicate YouTube clips (e.g., lying_leg_raise_7 == lying_leg_raise_16)
                if any(np.max(np.abs(sampled - prev)) < 1e-4 for prev in chunks_out):
                    continue
                chunks_out.append(sampled)
            continue

        # Auto-segment side-view decline push-up clips into individual top-plank->bottom->top-plank reps & enforce clean boundary
        if exercise == "decline_pushup" and arr_chk is not None:
            tl_dp = np.maximum(np.hypot(arr_chk[:, 2, 0] - arr_chk[:, 0, 0], arr_chk[:, 2, 1] - arr_chk[:, 0, 1]), 0.15)
            sp_dp = float(np.mean(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]) / tl_dp))
            if sp_dp > 0.50:
                continue  # Strict side view only (drops front-view decline_pushup_bad_7)
            seg_pairs = []
            for pair in rep_pairs:
                st = max(0, int(pair[0]))
                en = min(len(motion_data), int(pair[1]))
                if (en - st) >= 95:
                    for rs, re in _segment_decline_pushup_reps(arr_chk[st:en]):
                        seg_pairs.append((st + rs, st + re))
                elif (en - st) >= 12:
                    seg_pairs.append((st, en))
            for st, en in seg_pairs:
                sub = arr_chk[st:en]
                tl_s = np.maximum(np.hypot(sub[:, 2, 0] - sub[:, 0, 0], sub[:, 2, 1] - sub[:, 0, 1]), 0.15)
                el = 0.5 * (
                    _ang2d(sub[:, 4, :2], sub[:, 5, :2], sub[:, 6, :2])
                    + _ang2d(sub[:, 8, :2], sub[:, 9, :2], sub[:, 10, :2])
                )
                ba = 0.5 * (
                    _ang2d(sub[:, 4, :2], sub[:, 12, :2], sub[:, 14, :2])
                    + _ang2d(sub[:, 8, :2], sub[:, 16, :2], sub[:, 18, :2])
                )
                wr_y = 0.5 * (sub[:, 6, 1] + sub[:, 10, 1])
                an_y = 0.5 * (sub[:, 14, 1] + sub[:, 18, 1])
                bench_elev = float(np.mean((wr_y - an_y) / tl_s))
                sh_elev = float(np.mean((sub[:, 2, 1] - an_y) / tl_s))
                el_min, el_max = float(el.min()), float(el.max())
                ba_min = float(ba.min())
                if el_min > 130.0 or (el_max - el_min) < 20.0:
                    continue  # Skip idle plank-only slices
                if folder == "train":
                    # Clean Good-Form boundary: full depth (<=96°), lockout (>=145°), straight body (>=150°), feet elevated on bench
                    if el_min > 96.0 or el_max < 145.0 or ba_min < 150.0 or bench_elev < 0.28 or sh_elev < 0.10:
                        continue
                elif folder == "train_bad":
                    # Drop clean straight-body floor push-ups (bad_3/4) & clean bad_2 (kinematics catches floor feet deterministically!);
                    # keep ONLY unmistakable plank/ROM faults (sag/pike <146°, shallow >106°, or no lockout <135°)
                    if ba_min >= 146.0 and el_min <= 106.0 and el_max >= 135.0:
                        continue
                sampled = sample_frames(motion_data[st:en], SEQUENCE_LENGTH)
                if any(np.max(np.abs(sampled - prev)) < 1e-4 for prev in chunks_out):
                    continue
                chunks_out.append(sampled)
            continue

        # Auto-segment side-view Reverse Curl clips into individual extended->peak->extended reps, purge front-view & duplicate clip 9==13!
        if exercise == "reverse_curl" and arr_chk is not None:
            tl_rc = np.maximum(np.hypot(arr_chk[:, 2, 0] - arr_chk[:, 0, 0], arr_chk[:, 2, 1] - arr_chk[:, 0, 1]), 0.10)
            sp_rc = float(np.mean(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]) / tl_rc))
            if sp_rc > 0.46:
                continue  # Strict side view only (drops front/diagonal train clips 2/4/7/11/12/14 & front-view train_bad clips 2..7!)
            seg_pairs = []
            for pair in rep_pairs:
                st = max(0, int(pair[0]))
                en = min(len(motion_data), int(pair[1]))
                if (en - st) >= 95:
                    for rs, re in _segment_reverse_curl_reps(arr_chk[st:en]):
                        seg_pairs.append((st + rs, st + re))
                elif (en - st) >= 12:
                    seg_pairs.append((st, en))
            subj_chunks = []
            for st, en in seg_pairs:
                sub = arr_chk[st:en]
                tl_s = np.maximum(np.hypot(sub[:, 2, 0] - sub[:, 0, 0], sub[:, 2, 1] - sub[:, 0, 1]), 0.10)
                el = 0.5 * (
                    _ang2d(sub[:, 4, :2], sub[:, 5, :2], sub[:, 6, :2])
                    + _ang2d(sub[:, 8, :2], sub[:, 9, :2], sub[:, 10, :2])
                )
                ua = 0.5 * (
                    _ang2d(sub[:, 12, :2], sub[:, 4, :2], sub[:, 5, :2])
                    + _ang2d(sub[:, 16, :2], sub[:, 8, :2], sub[:, 9, :2])
                )
                tilt = np.degrees(np.arctan2(np.abs(sub[:, 2, 0] - sub[:, 0, 0]), np.maximum(sub[:, 0, 1] - sub[:, 2, 1], 1e-6)))
                sway = float(np.ptp((sub[:, 2, 0] - sub[:, 0, 0]) / tl_s))
                el_min, el_max = float(el.min()), float(el.max())
                ua_max, tlt_max = float(ua.max()), float(tilt.max())
                if (en - st) < 18 or el_min > 120.0 or (el_max - el_min) < 22.0:
                    continue  # Skip tiny fragments & idle hanging slices
                if folder == "train":
                    # Clean Good-Form standing reverse-curl boundary: full pronated curl (<=82°), full bottom extension (>=140°),
                    # elbows pinned at sides (ua_max<=26°), upright torso (tlt<=14°, sway<=0.24)
                    if el_min > 82.0 or el_max < 140.0 or ua_max > 26.0 or tlt_max > 14.0 or sway > 0.24:
                        continue
                elif folder == "train_bad":
                    # Keep only side-view bad segments with a visible upper-body/torso fault (elbow swing, torso lean/heave, half curl, or no bottom stretch)
                    if ua_max <= 26.0 and tlt_max <= 14.0 and sway <= 0.24 and el_min <= 82.0 and el_max >= 136.0:
                        continue
                sampled = sample_frames(motion_data[st:en], SEQUENCE_LENGTH)
                if any(np.max(np.abs(sampled - prev)) < 1e-4 for prev in subj_chunks):
                    continue
                subj_chunks.append(sampled)
            if len(subj_chunks) > 10:
                keep_idx = np.linspace(0, len(subj_chunks) - 1, 10, dtype=int)
                subj_chunks = [subj_chunks[i] for i in keep_idx]
            for item in subj_chunks:
                # Automatically deduplicates exact twin clips (reverse_curl_9 == reverse_curl_13)!
                if not any(np.max(np.abs(item - prev)) < 1e-4 for prev in chunks_out):
                    chunks_out.append(item)
            continue

        # Auto-segment side-view Standing Overhead Extension clips into individual top->behind-head->top reps (capped at 10/clip for subject balance!)
        if exercise == "standing_overhead_extension" and arr_chk is not None:
            tl_oe = np.maximum(np.hypot(arr_chk[:, 2, 0] - arr_chk[:, 0, 0], arr_chk[:, 2, 1] - arr_chk[:, 0, 1]), 0.10)
            sp_oe = float(np.mean(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]) / tl_oe))
            if sp_oe > 0.46:
                continue  # Strict side view only (drops front/diagonal train clips 1/9/10 & front-view train_bad clips -> eliminates camera-view shortcut!)
            seg_pairs = []
            for pair in rep_pairs:
                st = max(0, int(pair[0]))
                en = min(len(motion_data), int(pair[1]))
                if (en - st) >= 95:
                    for rs, re in _segment_overhead_ext_reps(arr_chk[st:en]):
                        seg_pairs.append((st + rs, st + re))
                elif (en - st) >= 12:
                    seg_pairs.append((st, en))
            subj_chunks = []
            for st, en in seg_pairs:
                sub = arr_chk[st:en]
                tl_s = np.maximum(np.hypot(sub[:, 2, 0] - sub[:, 0, 0], sub[:, 2, 1] - sub[:, 0, 1]), 0.10)
                el = 0.5 * (
                    _ang2d(sub[:, 4, :2], sub[:, 5, :2], sub[:, 6, :2])
                    + _ang2d(sub[:, 8, :2], sub[:, 9, :2], sub[:, 10, :2])
                )
                ua = 0.5 * (
                    _ang2d(sub[:, 12, :2], sub[:, 4, :2], sub[:, 5, :2])
                    + _ang2d(sub[:, 16, :2], sub[:, 8, :2], sub[:, 9, :2])
                )
                tilt = np.degrees(np.arctan2(np.abs(sub[:, 2, 0] - sub[:, 0, 0]), np.maximum(sub[:, 0, 1] - sub[:, 2, 1], 1e-6)))
                el_abv = float(np.percentile((sub[:, 2, 1] - 0.5 * (sub[:, 5, 1] + sub[:, 9, 1])) / tl_s, 10))
                el_min, el_max = float(el.min()), float(el.max())
                ua_min, ua_max = float(ua.min()), float(ua.max())
                ua_rng = ua_max - ua_min
                tlt_max = float(tilt.max())
                if el_min > 128.0 or (el_max - el_min) < 20.0:
                    continue  # Skip idle overhead hold slices
                if folder == "train":
                    # Clean Good-Form standing overhead boundary: deep stretch (<=92°), full lockout (>=146°),
                    # elbows locked high beside ears (ua_min>=134°, ua_rng<=28°, el_abv>=0.22), upright torso (tlt<=14°)
                    if el_min > 92.0 or el_max < 146.0 or ua_min < 134.0 or ua_rng > 28.0 or el_abv < 0.22 or tlt_max > 14.0:
                        continue
                elif folder == "train_bad":
                    # Keep only side-view bad segments with a visible upper-body/torso fault (elbow drift/swing, back arch, press drop, shallow, or no lockout)
                    if el_min <= 88.0 and el_max >= 146.0 and ua_min >= 136.0 and ua_rng <= 26.0 and el_abv >= 0.24 and tlt_max <= 14.0:
                        continue
                sampled = sample_frames(motion_data[st:en], SEQUENCE_LENGTH)
                if any(np.max(np.abs(sampled - prev)) < 1e-4 for prev in subj_chunks):
                    continue
                subj_chunks.append(sampled)
            # Evenly cap per-subject reps at 10 so one 2,459-frame clip cannot dominate the dataset
            if len(subj_chunks) > 10:
                keep_idx = np.linspace(0, len(subj_chunks) - 1, 10, dtype=int)
                subj_chunks = [subj_chunks[i] for i in keep_idx]
            for item in subj_chunks:
                if not any(np.max(np.abs(item - prev)) < 1e-4 for prev in chunks_out):
                    chunks_out.append(item)
            continue

        # Auto-segment side-view Floor Skull Crusher clips into individual top->forehead->top reps & purge cross-label duplicates
        if exercise == "floor_skull_crusher" and arr_chk is not None:
            tl_sc = np.maximum(np.hypot(arr_chk[:, 2, 0] - arr_chk[:, 0, 0], arr_chk[:, 2, 1] - arr_chk[:, 0, 1]), 0.12)
            sp_sc = float(np.mean(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]) / tl_sc))
            if sp_sc > 0.46:
                continue  # Strict side view only (drops diagonal train clip 2=0.50 & front-view bad_7=0.83)
            seg_pairs = []
            for pair in rep_pairs:
                st = max(0, int(pair[0]))
                en = min(len(motion_data), int(pair[1]))
                if (en - st) >= 95:
                    for rs, re in _segment_skull_crusher_reps(arr_chk[st:en]):
                        seg_pairs.append((st + rs, st + re))
                elif (en - st) >= 12:
                    seg_pairs.append((st, en))
            for st, en in seg_pairs:
                sub = arr_chk[st:en]
                tl_s = np.maximum(np.hypot(sub[:, 2, 0] - sub[:, 0, 0], sub[:, 2, 1] - sub[:, 0, 1]), 0.12)
                el = 0.5 * (
                    _ang2d(sub[:, 4, :2], sub[:, 5, :2], sub[:, 6, :2])
                    + _ang2d(sub[:, 8, :2], sub[:, 9, :2], sub[:, 10, :2])
                )
                ua = 0.5 * (
                    _ang2d(sub[:, 12, :2], sub[:, 4, :2], sub[:, 5, :2])
                    + _ang2d(sub[:, 16, :2], sub[:, 8, :2], sub[:, 9, :2])
                )
                el_abv = float(np.percentile((sub[:, 2, 1] - 0.5 * (sub[:, 5, 1] + sub[:, 9, 1])) / tl_s, 10))
                el_min, el_max = float(el.min()), float(el.max())
                ua_min, ua_max = float(ua.min()), float(ua.max())
                ua_rng = ua_max - ua_min
                if el_min > 130.0 or (el_max - el_min) < 18.0:
                    continue  # Skip idle overhead hold slices
                if folder == "train":
                    # Clean Good-Form boundary: full stretch (<=86°), full lockout (>=146° -> drops cross-label dup clip 1 == bad_3!),
                    # stable upper arm (ua in [60°, 128°], swing <=28°), elbows elevated above shoulders (el_abv >= 0.14)
                    if el_min > 86.0 or el_max < 146.0 or ua_min < 60.0 or ua_max > 128.0 or ua_rng > 28.0 or el_abv < 0.14:
                        continue
                elif folder == "train_bad":
                    # Keep only bad segments with a visible 2D sagittal skull-crusher fault (floor press, drift/swing, shallow, or no lockout)
                    if el_min <= 84.0 and el_max >= 146.0 and ua_min >= 64.0 and ua_max <= 124.0 and ua_rng <= 26.0 and el_abv >= 0.16:
                        continue
                sampled = sample_frames(motion_data[st:en], SEQUENCE_LENGTH)
                if any(np.max(np.abs(sampled - prev)) < 1e-4 for prev in chunks_out):
                    continue
                chunks_out.append(sampled)
            continue

        # Auto-segment side-view Bench Triceps Dip clips into individual top->bottom->top reps & enforce clean straight-leg boundary
        if exercise == "tricep_dips" and arr_chk is not None:
            tl_td = np.maximum(np.hypot(arr_chk[:, 2, 0] - arr_chk[:, 0, 0], arr_chk[:, 2, 1] - arr_chk[:, 0, 1]), 0.12)
            sp_td = float(np.mean(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]) / tl_td))
            if sp_td > 0.50:
                continue  # Strict side view only (drops front-view tricep_dips_bad_3 with sp=0.88)
            seg_pairs = []
            for pair in rep_pairs:
                st = max(0, int(pair[0]))
                en = min(len(motion_data), int(pair[1]))
                if (en - st) >= 95:
                    for rs, re in _segment_tricep_dips_reps(arr_chk[st:en]):
                        seg_pairs.append((st + rs, st + re))
                elif (en - st) >= 12:
                    seg_pairs.append((st, en))
            for st, en in seg_pairs:
                sub = arr_chk[st:en]
                el = 0.5 * (
                    _ang2d(sub[:, 4, :2], sub[:, 5, :2], sub[:, 6, :2])
                    + _ang2d(sub[:, 8, :2], sub[:, 9, :2], sub[:, 10, :2])
                )
                hp = 0.5 * (
                    _ang2d(sub[:, 4, :2], sub[:, 12, :2], sub[:, 13, :2])
                    + _ang2d(sub[:, 8, :2], sub[:, 16, :2], sub[:, 17, :2])
                )
                kn = 0.5 * (
                    _ang2d(sub[:, 12, :2], sub[:, 13, :2], sub[:, 14, :2])
                    + _ang2d(sub[:, 16, :2], sub[:, 17, :2], sub[:, 18, :2])
                )
                sx_s = max(float(np.percentile(np.abs(0.5 * (sub[:, 13, 0] + sub[:, 17, 0]) - sub[:, 0, 0]), 90)), 0.04)
                sy_s = max(float(np.percentile(np.abs(sub[:, 0, 1] - sub[:, 2, 1]), 90)), 0.05)
                wr_x = 0.5 * (sub[:, 6, 0] + sub[:, 10, 0])
                drf_n = float(np.percentile(np.abs(sub[:, 0, 0] - wr_x) / sx_s, 90))
                nk_p10 = float(np.percentile((sub[:, 2, 1] - sub[:, 3, 1]) / sy_s, 10))
                el_min, el_max = float(el.min()), float(el.max())
                hp_min, kn_min = float(hp.min()), float(kn.min())
                if el_min > 134.0 or (el_max - el_min) < 18.0:
                    continue  # Skip idle top-hold slices
                if folder == "train":
                    # Clean straight-leg Bench Dip boundary: full depth (50°-108°), lockout (>=142°), bench hip flex (55°-136° -> drops parallel-bar dip_7!), straight legs (>=138°), close hips (<=0.98)
                    if el_min < 50.0 or el_min > 108.0 or el_max < 142.0 or hp_min < 55.0 or hp_min > 136.0 or kn_min < 138.0 or drf_n > 0.98 or nk_p10 < -0.02:
                        continue
                elif folder == "train_bad":
                    # Keep only bad segments with a visible 2D sagittal bench-dip fault (bent knees, drift, shrug, shallow, deep collapse, or no lockout)
                    if kn_min >= 136.0 and drf_n <= 0.96 and 50.0 <= el_min <= 108.0 and el_max >= 140.0 and nk_p10 >= 0.04:
                        continue
                sampled = sample_frames(motion_data[st:en], SEQUENCE_LENGTH)
                if any(np.max(np.abs(sampled - prev)) < 1e-4 for prev in chunks_out):
                    continue
                chunks_out.append(sampled)
            continue

        # Auto-segment side-view Plank Triceps Extension clips into individual forearm->lockout->forearm reps & enforce clean boundary
        if exercise == "plank_triceps_extension" and arr_chk is not None:
            tl_pt = np.maximum(np.hypot(arr_chk[:, 2, 0] - arr_chk[:, 0, 0], arr_chk[:, 2, 1] - arr_chk[:, 0, 1]), 0.15)
            sp_pt = float(np.mean(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]) / tl_pt))
            if sp_pt > 0.44:
                continue  # Strict side view only (drops diagonal plank_triceps_extension_14=0.63 & _15=0.69)
            seg_pairs = []
            for pair in rep_pairs:
                st = max(0, int(pair[0]))
                en = min(len(motion_data), int(pair[1]))
                if (en - st) >= 95:
                    for rs, re in _segment_plank_triceps_reps(arr_chk[st:en]):
                        seg_pairs.append((st + rs, st + re))
                elif (en - st) >= 12:
                    seg_pairs.append((st, en))
            for st, en in seg_pairs:
                sub = arr_chk[st:en]
                el_l = _ang2d(sub[:, 4, :2], sub[:, 5, :2], sub[:, 6, :2])
                el_r = _ang2d(sub[:, 8, :2], sub[:, 9, :2], sub[:, 10, :2])
                el = 0.5 * (el_l + el_r)
                ba = 0.5 * (
                    _ang2d(sub[:, 4, :2], sub[:, 12, :2], sub[:, 14, :2])
                    + _ang2d(sub[:, 8, :2], sub[:, 16, :2], sub[:, 18, :2])
                )
                kn = 0.5 * (
                    _ang2d(sub[:, 12, :2], sub[:, 13, :2], sub[:, 14, :2])
                    + _ang2d(sub[:, 16, :2], sub[:, 17, :2], sub[:, 18, :2])
                )
                el_min, el_max = float(el.min()), float(el.max())
                asym_p90 = float(np.percentile(np.abs(el_l - el_r), 90))
                ba_min, kn_min = float(ba.min()), float(kn.min())
                if el_max < 126.0 or (el_max - el_min) < 20.0:
                    continue  # Skip static forearm-only slices
                if folder == "train":
                    # Clean Good-Form boundary: forearm start (<=118°), full lockout (>=144°), straight plank (>=146°), knees off floor (>=140°), synchronous press (asym<=48°)
                    if el_min > 118.0 or el_max < 144.0 or ba_min < 146.0 or kn_min < 140.0 or asym_p90 > 48.0:
                        continue
                elif folder == "train_bad":
                    # Keep only bad segments with a visible 2D sagittal fault (sag/pike <144°, kneeling <138°, staggered press >44°, shallow <140°, or incomplete return >120°)
                    if ba_min >= 144.0 and kn_min >= 138.0 and asym_p90 <= 44.0 and el_max >= 140.0 and el_min <= 120.0:
                        continue
                sampled = sample_frames(motion_data[st:en], SEQUENCE_LENGTH)
                if any(np.max(np.abs(sampled - prev)) < 1e-4 for prev in chunks_out):
                    continue
                chunks_out.append(sampled)
            continue

        # Auto-segment side-view Renegade Row clips into individual alternating plank->row->plank reps & enforce clean boundary
        if exercise == "renegade_row" and arr_chk is not None:
            tl_rr = np.maximum(np.hypot(arr_chk[:, 2, 0] - arr_chk[:, 0, 0], arr_chk[:, 2, 1] - arr_chk[:, 0, 1]), 0.15)
            sp_rr = float(np.mean(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]) / tl_rr))
            # Drop diagonal/front clips (drops train row_1=0.63, row_7=0.47 & train_bad bad_3=0.54; keeps bad_4=0.41 twist!)
            if (folder == "train" and sp_rr > 0.35) or (folder == "train_bad" and sp_rr > 0.45):
                continue
            seg_pairs = []
            for pair in rep_pairs:
                st = max(0, int(pair[0]))
                en = min(len(motion_data), int(pair[1]))
                if (en - st) >= 95:
                    for rs, re in _segment_renegade_row_reps(arr_chk[st:en]):
                        seg_pairs.append((st + rs, st + re))
                elif (en - st) >= 12:
                    seg_pairs.append((st, en))
            for st, en in seg_pairs:
                sub = arr_chk[st:en]
                tl_s = np.maximum(np.hypot(sub[:, 2, 0] - sub[:, 0, 0], sub[:, 2, 1] - sub[:, 0, 1]), 0.15)
                el_l = _ang2d(sub[:, 4, :2], sub[:, 5, :2], sub[:, 6, :2])
                el_r = _ang2d(sub[:, 8, :2], sub[:, 9, :2], sub[:, 10, :2])
                row_el = el_l if float(el_l.min()) <= float(el_r.min()) else el_r
                sup_el = el_r if float(el_l.min()) <= float(el_r.min()) else el_l
                ba = 0.5 * (
                    _ang2d(sub[:, 4, :2], sub[:, 12, :2], sub[:, 14, :2])
                    + _ang2d(sub[:, 8, :2], sub[:, 16, :2], sub[:, 18, :2])
                )
                kn = 0.5 * (
                    _ang2d(sub[:, 12, :2], sub[:, 13, :2], sub[:, 14, :2])
                    + _ang2d(sub[:, 16, :2], sub[:, 17, :2], sub[:, 18, :2])
                )
                htw_p90 = float(np.percentile(np.abs(sub[:, 12, 1] - sub[:, 16, 1]) / tl_s, 90))
                el_min, el_max = float(row_el.min()), float(row_el.max())
                sup_min = float(sup_el.min())
                ba_min, kn_min = float(ba.min()), float(kn.min())
                if el_min > 125.0 or (el_max - el_min) < 20.0:
                    continue  # Skip idle plank-only slices (drops bad_6!)
                if folder == "train":
                    # Clean Good-Form boundary: full row (<=104°), lockout (>=142°), straight plank (>=144°), knees off floor (>=140°), squared hips (<=0.26)
                    if el_min > 104.0 or el_max < 142.0 or ba_min < 144.0 or kn_min < 140.0 or htw_p90 > 0.26:
                        continue
                elif folder == "train_bad":
                    # Keep only bad segments with a visible 2D sagittal fault (twist, sag/pike, kneeling, support collapse, or shallow row)
                    if ba_min >= 146.0 and kn_min >= 138.0 and htw_p90 < 0.28 and sup_min >= 132.0 and el_min <= 104.0 and el_max >= 140.0:
                        continue
                sampled = sample_frames(motion_data[st:en], SEQUENCE_LENGTH)
                if any(np.max(np.abs(sampled - prev)) < 1e-4 for prev in chunks_out):
                    continue
                chunks_out.append(sampled)
            continue

        # Auto-segment side-view Good Morning clips into individual standing->hinge->standing reps & enforce clean boundary
        if exercise == "good_morning" and arr_chk is not None:
            tl_gm = np.maximum(np.hypot(arr_chk[:, 2, 0] - arr_chk[:, 0, 0], arr_chk[:, 2, 1] - arr_chk[:, 0, 1]), 0.15)
            sp_gm = float(np.mean(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]) / tl_gm))
            if sp_gm > 0.48:
                continue  # Strict side view only (drops diagonal good_morning_bad_4)
            seg_pairs = []
            for pair in rep_pairs:
                st = max(0, int(pair[0]))
                en = min(len(motion_data), int(pair[1]))
                if (en - st) >= 95:
                    for rs, re in _segment_good_morning_reps(arr_chk[st:en]):
                        seg_pairs.append((st + rs, st + re))
                elif (en - st) >= 12:
                    seg_pairs.append((st, en))
            for st, en in seg_pairs:
                sub = arr_chk[st:en]
                hp = 0.5 * (
                    _ang2d(sub[:, 4, :2], sub[:, 12, :2], sub[:, 13, :2])
                    + _ang2d(sub[:, 8, :2], sub[:, 16, :2], sub[:, 17, :2])
                )
                kn = 0.5 * (
                    _ang2d(sub[:, 12, :2], sub[:, 13, :2], sub[:, 14, :2])
                    + _ang2d(sub[:, 16, :2], sub[:, 17, :2], sub[:, 18, :2])
                )
                tilt = np.degrees(np.arctan2(np.abs(sub[:, 2, 0] - sub[:, 0, 0]), np.maximum(sub[:, 0, 1] - sub[:, 2, 1], 1e-6)))
                hp_min, hp_max = float(hp.min()), float(hp.max())
                kn_min, tilt_max = float(kn.min()), float(tilt.max())
                if hp_min > 142.0 or (hp_max - hp_min) < 22.0:
                    continue  # Skip idle standing-only slices
                if folder == "train":
                    # Clean Good-Form boundary: true hip hinge (68°<=hp_min<=116°, tilt>=52°), full lockout (hp_max>=154°), no squatting (kn_min>=134°)
                    # Automatically purges cross-label squat duplicate good_morning_11 (kn=98.8°) and crouching good_morning_9 (kn=101.8°)!
                    if hp_min < 68.0 or hp_min > 116.0 or hp_max < 154.0 or tilt_max < 52.0 or kn_min < 134.0:
                        continue
                elif folder == "train_bad":
                    # Keep only bad segments with an unmistakable 2D sagittal Good Morning fault (squat cheat, shallow, no lockout, or over-collapse)
                    if 66.0 <= hp_min <= 122.0 and hp_max >= 150.0 and kn_min >= 132.0:
                        continue
                sampled = sample_frames(motion_data[st:en], SEQUENCE_LENGTH)
                if any(np.max(np.abs(sampled - prev)) < 1e-4 for prev in chunks_out):
                    continue
                chunks_out.append(sampled)
            continue

        # Auto-segment multi-rep unsegmented YouTube squat clips into clean individual standing->bottom->standing reps
        if exercise == "squat" and arr_chk is not None:
            seg_pairs = []
            for pair in rep_pairs:
                st = max(0, int(pair[0]))
                en = min(len(motion_data), int(pair[1]))
                if (en - st) >= 120:
                    for rs, re in _segment_squat_reps(arr_chk[st:en]):
                        seg_pairs.append((st + rs, st + re))
                elif (en - st) >= 4:
                    seg_pairs.append((st, en))
            for st, en in seg_pairs:
                sub_arr = arr_chk[st:en]
                tl_s = np.maximum(np.hypot(sub_arr[:, 2, 0] - sub_arr[:, 0, 0], sub_arr[:, 2, 1] - sub_arr[:, 0, 1]), 0.15)
                kn = 0.5 * (_ang2d(sub_arr[:, 12, :2], sub_arr[:, 13, :2], sub_arr[:, 14, :2]) + _ang2d(sub_arr[:, 16, :2], sub_arr[:, 17, :2], sub_arr[:, 18, :2]))
                tilt = np.degrees(np.arctan2(np.abs(sub_arr[:, 2, 0] - sub_arr[:, 0, 0]), np.maximum(np.abs(sub_arr[:, 0, 1] - sub_arr[:, 2, 1]), 1e-6)))
                an_y = 0.5 * (sub_arr[:, 14, 1] + sub_arr[:, 18, 1])
                heel_lift = float(np.max((np.percentile(an_y, 90) - an_y) / tl_s))
                kn_min, kn_max, tilt_max = float(kn.min()), float(kn.max()), float(tilt.max())
                # Skip idle standing-only slices with no real knee flexion
                if kn_min > 138.0:
                    continue
                if folder == "train":
                    # Enforce clean Good-Form boundary: parallel depth (<=104°), standing lockout (>=150°), non-collapsing lean (<=55°), grounded heels (<=0.20)
                    if kn_min > 104.0 or kn_max < 150.0 or tilt_max > 55.0 or heel_lift > 0.20:
                        continue
                elif folder == "train_bad":
                    # Keep only clips with an unmistakable 2D sagittal squat fault (steep forward lean >=60°, shallow >=108°, bottom butt-wink collapse <22°, or heel pop >=0.17)
                    if tilt_max < 60.0 and kn_min < 108.0 and kn_min > 22.0 and heel_lift < 0.17:
                        continue
                chunks_out.append(sample_frames(motion_data[st:en], SEQUENCE_LENGTH))
            continue

        max_chunk = MAX_CHUNK_OVERRIDES.get(exercise, 90)
        for pair in rep_pairs:
            start_f = max(0, int(pair[0]))
            end_f = min(len(motion_data), int(pair[1]))
            total_frames = end_f - start_f
            if total_frames < 4:
                continue

            if total_frames > max_chunk:
                for j in range(start_f, end_f - max_chunk + 1, max_chunk // 2):
                    chunks_out.append(sample_frames(motion_data[j : j + max_chunk], SEQUENCE_LENGTH))
            else:
                chunks_out.append(sample_frames(motion_data[start_f:end_f], SEQUENCE_LENGTH))

    return chunks_out


def extract_and_augment(exercise):
    if exercise not in ALL_EXERCISES:
        print(f"[{exercise.upper()}] Skipped: not in the 15 active raw-video exercises.")
        return

    good_folder = "train"
    bad_folder = "train_bad"

    dataset_x = []
    dataset_y = []

    # 1. Load real bad form first
    bad_reps_raw = _load_rep_chunks(bad_folder, exercise)
    real_bad_count = 0
    for sampled_bad in bad_reps_raw:
        if exercise in UPGRADED_2D_EXERCISES:
            variants = (
                sampled_bad,
                jitter_2d_sequence(sampled_bad),
                jitter_2d_sequence(_random_subwindow_trim(sampled_bad, max_trim=0.12, prob=1.0)),
                jitter_2d_sequence(_random_subwindow_trim(sampled_bad, max_trim=0.12, prob=1.0)),
            )
            for item in variants:
                dataset_x.append(item)
                dataset_y.append(0)
                real_bad_count += 1
        else:
            dataset_x.append(sampled_bad)
            dataset_y.append(0)
            real_bad_count += 1
            for _ in range(2):
                dataset_x.append(generate_augmented_good_form(sampled_bad))
                dataset_y.append(0)
                real_bad_count += 1

    # 2. Load good form & calculate total volume
    if not os.path.exists(good_folder):
        print(f"[{exercise.upper()}] Error: '{good_folder}' directory not found in the current path.")
        return

    good_reps_raw = _load_rep_chunks(good_folder, exercise)
    if not good_reps_raw:
        print(f"[{exercise.upper()}] Warning: No Good Form reps found in '{good_folder}'.")
        return

    good_reps_list = []
    aug_fn = GOOD_2D_AUGMENTERS.get(exercise)
    good_mult = 20 if exercise == "renegade_row" else (16 if exercise in ("squat", "lying_leg_raise") else (12 if exercise in ("decline_pushup", "concentration_curl") else (10 if exercise in ("plank_triceps_extension", "tricep_dips", "floor_skull_crusher", "standing_overhead_extension", "reverse_curl") else (4 if exercise == "pullup" else (6 if exercise in ("sit_up", "good_morning") else 8)))))
    for sampled_good in good_reps_raw:
        if aug_fn is not None:
            for _ in range(good_mult):
                item = aug_fn(sampled_good)
                dataset_x.append(item)
                dataset_y.append(1)
                good_reps_list.append(item)
        else:
            dataset_x.append(sampled_good)
            dataset_y.append(1)
            good_reps_list.append(sampled_good)
            for _ in range(2):
                aug = generate_augmented_good_form(sampled_good)
                dataset_x.append(aug)
                dataset_y.append(1)
                good_reps_list.append(sampled_good)

    total_good_count = len(good_reps_list)

    # 3. Balance classes 50/50 (uses real bad reps first, fills any deficit with synthetic bad reps)
    deficit = total_good_count - real_bad_count
    if deficit > 0:
        print(f"[{exercise.upper()}] Real Bad={real_bad_count}, Good={total_good_count} -> Adding {deficit} synthetic bad reps...")
        bad_gen = SYNTHETIC_BAD_GENERATORS[exercise]
        for i in range(deficit):
            base_good = good_reps_list[i % len(good_reps_list)]
            dataset_x.append(bad_gen(base_good))
            dataset_y.append(0)
    elif deficit < 0:
        good_deficit = abs(deficit)
        print(f"[{exercise.upper()}] Upsampling Good Form by {good_deficit} for 50/50 balance...")
        upsample_fn = jitter_2d_sequence if exercise in UPGRADED_2D_EXERCISES else generate_augmented_good_form
        for i in range(good_deficit):
            base_good = good_reps_list[i % len(good_reps_list)]
            dataset_x.append(upsample_fn(base_good))
            dataset_y.append(1)
            total_good_count += 1
    else:
        print(f"[{exercise.upper()}] Dataset naturally balanced with real videos. No synthetic data needed!")

    # 4. Apply NTU-25 mask, normalize, and save
    os.makedirs("dataset", exist_ok=True)
    out_x = f"dataset/train_{exercise}_X.npy"
    out_y = f"dataset/train_{exercise}_y.npy"

    norm_fn = EXERCISE_NORMALIZERS.get(exercise, lambda seq: normalize_skeleton(apply_joint_mask(seq, exercise)))
    processed_x = [norm_fn(seq) for seq in dataset_x]
    np.save(out_x, np.array(processed_x, dtype=np.float32))
    np.save(out_y, np.array(dataset_y, dtype=np.int64))

    final_bad = len(dataset_y) - total_good_count
    print(f"Saved {out_x}: {total_good_count} Good | {final_bad} Bad (Real Bad: {real_bad_count}, Total: {len(dataset_y)})")


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ALL_EXERCISES
    for ex in targets:
        extract_and_augment(ex)
