import os
import sys
import json
import numpy as np

# ==========================================
# 0. GLOBAL CONFIGURATION (12 FIT3D EXERCISES)
# ==========================================
SEQUENCE_LENGTH = 30

UPPER_BODY_EXERCISES = (
    "dumbbell_overhead_shoulder_press",
    "dumbbell_hammer_curls",
    "band_pull_apart",
    "dumbbell_biceps_curls",
    "overhead_trap_raises",
    "side_lateral_raise",
)
PLANK_CORE_EXERCISES = (
    "pushup",
    "barbell_row",
)
FULL_BODY_EXERCISES = (
    "deadlift",
    "burpees",
    "mule_kick",
    "dumbbell_reverse_lunge",
)

ALL_EXERCISES = list(FULL_BODY_EXERCISES + PLANK_CORE_EXERCISES + UPPER_BODY_EXERCISES)

UPPER_BODY_MASK = (0, 12, 13, 14, 15, 16, 17, 18, 19)
PLANK_CORE_MASK = (13, 14, 15, 17, 18, 19)
FULL_BODY_MASK = (15, 19)

# Side-view exercises using Z-free 2D sagittal normalization + augmentation
SIDE_VIEW_2D_EXERCISES = (
    "barbell_row",
    "pushup",
    "dumbbell_biceps_curls",
    "dumbbell_hammer_curls",
    "deadlift",
    "dumbbell_reverse_lunge",
    "burpees",
    "mule_kick",
    "overhead_trap_raises",
)

# Front-view upper-body exercises using aspect-invariant Z-free 2D normalization + augmentation
FRONT_VIEW_2D_EXERCISES = (
    "dumbbell_overhead_shoulder_press",
    "side_lateral_raise",
    "band_pull_apart",
)

MAX_CHUNK_OVERRIDES = {
    "barbell_row": 220,
    "pushup": 220,
    "dumbbell_biceps_curls": 220,
    "dumbbell_hammer_curls": 220,
    "burpees": 380,
    "deadlift": 260,
    "dumbbell_reverse_lunge": 260,
    "mule_kick": 180,
    "dumbbell_overhead_shoulder_press": 180,
    "side_lateral_raise": 260,
    "band_pull_apart": 240,
    "overhead_trap_raises": 240,
}

LR_SWAP_PAIRS = (
    (4, 8), (5, 9), (6, 10), (7, 11),
    (12, 16), (13, 17), (14, 18), (15, 19),
    (21, 23), (22, 24),
)


# ==========================================
# 1. SHARED GEOMETRY & NORMALIZATION HELPERS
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


def mirror_sequence_x(sequence):
    """Horizontally mirrors a raw MediaPipe NTU-25 sequence and swaps L/R joints."""
    mirrored = np.copy(sequence).astype(np.float32)
    mirrored[:, :, 0] = 1.0 - mirrored[:, :, 0]
    for l_idx, r_idx in LR_SWAP_PAIRS:
        tmp = mirrored[:, l_idx, :].copy()
        mirrored[:, l_idx, :] = mirrored[:, r_idx, :]
        mirrored[:, r_idx, :] = tmp
    return mirrored


def _enforce_ntu_midline(seq):
    """Enforces the exact MediaPipe NTU-25 midline invariant (prevents fake joint-1 shortcuts)."""
    seq[:, 0, :2] = 0.5 * (seq[:, 12, :2] + seq[:, 16, :2])
    seq[:, 2, :2] = 0.5 * (seq[:, 4, :2] + seq[:, 8, :2])
    seq[:, 1, :2] = 0.5 * (seq[:, 0, :2] + seq[:, 2, :2])
    seq[:, 20, :2] = seq[:, 2, :2]


def _collapse_sagittal_span(seq, span_keep, include_legs=False):
    """Collapses diagonal 45° Fit3D L/R separation to match a strict side-view webcam."""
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
    if include_legs:
        for l_j, r_j in ((13, 17), (14, 18)):
            mid_x = 0.5 * (seq[:, l_j, 0] + seq[:, r_j, 0])
            seq[:, l_j, 0] -= (1.0 - span_keep) * (seq[:, l_j, 0] - mid_x)
            seq[:, r_j, 0] -= (1.0 - span_keep) * (seq[:, r_j, 0] - mid_x)


def _random_subwindow_trim(seq, max_trim=0.14, prob=0.65):
    n = len(seq)
    if n >= 12 and np.random.rand() < prob:
        s_trim = int(np.random.uniform(0.0, max_trim) * n)
        e_trim = int(np.random.uniform(0.0, max_trim) * n)
        if n - s_trim - e_trim >= 8:
            sub = seq[s_trim : n - e_trim]
            return sub[np.linspace(0, len(sub) - 1, n, dtype=int)]
    return seq


def _normalize_sagittal_p90(sequence, facing_sign, masked_joints=FULL_BODY_MASK):
    """Canonical 2D sagittal normalization using 90th-pct torso scale (Z=0, mirror-invariant, clipped ±5.0)."""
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


def apply_joint_mask(sequence, exercise):
    masked_seq = np.copy(sequence)
    if exercise in UPPER_BODY_EXERCISES:
        joints_to_mask = UPPER_BODY_MASK
    elif exercise in PLANK_CORE_EXERCISES:
        joints_to_mask = PLANK_CORE_MASK
    elif exercise in FULL_BODY_EXERCISES:
        joints_to_mask = FULL_BODY_MASK
    else:
        joints_to_mask = ()

    for j in joints_to_mask:
        if j < masked_seq.shape[1]:
            masked_seq[:, j, :] = 0.0
    return masked_seq


# ==========================================
# 2. EXERCISE-SPECIFIC 2D NORMALIZERS & AUGMENTATIONS
# ==========================================

# --- Barbell Row & Pushup ---
def normalize_barbell_row_sagittal(sequence):
    """2D side-view canonical normalization: [forward, down, 0] scaled by per-frame 2D torso length."""
    seq = np.array(sequence, dtype=np.float32)
    diff_sh = float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
    facing_sign = 1.0 if diff_sh >= 0.0 else -1.0

    if facing_sign < 0.0:
        seq = np.copy(seq)
        for l_idx, r_idx in LR_SWAP_PAIRS:
            tmp = seq[:, l_idx, :].copy()
            seq[:, l_idx, :] = seq[:, r_idx, :]
            seq[:, r_idx, :] = tmp

    norm_seq = np.zeros_like(seq, dtype=np.float32)
    for i in range(len(seq)):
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


def augment_barbell_row_2d(sequence, target_torso_range=(22.0, 68.0)):
    """Pure 2D side-view augmentation: collapses diagonal shoulder span, pitches hinge, jitters trigger window."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.18, prob=0.65)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.45)), include_legs=False)
    _enforce_ntu_midline(aug)

    dx_t = float(np.mean(aug[:, 2, 0] - aug[:, 0, 0]))
    dy_t = float(np.mean(aug[:, 0, 1] - aug[:, 2, 1]))
    cur_torso = float(np.degrees(np.arctan2(max(dy_t, 1e-6), max(abs(dx_t), 1e-6))))
    target_torso = float(np.random.uniform(target_torso_range[0], target_torso_range[1]))
    hinge_delta_deg = float(np.clip(cur_torso - target_torso, -15.0, 50.0))

    if abs(hinge_delta_deg) > 1.0:
        facing = 1.0 if dx_t >= 0.0 else -1.0
        ang = np.radians(hinge_delta_deg) * facing
        c, s = float(np.cos(ang)), float(np.sin(ang))
        hip = aug[:, 0:1, :].copy()
        old_sh_l = aug[:, 4, :2].copy()
        old_sh_r = aug[:, 8, :2].copy()
        for j in (1, 2, 3, 4, 8, 20):
            dx = aug[:, j, 0] - hip[:, 0, 0]
            dy = aug[:, j, 1] - hip[:, 0, 1]
            aug[:, j, 0] = hip[:, 0, 0] + c * dx - s * dy
            aug[:, j, 1] = hip[:, 0, 1] + s * dx + c * dy
        d_sh_l = aug[:, 4, :2] - old_sh_l
        d_sh_r = aug[:, 8, :2] - old_sh_r
        for j in (5, 6, 7, 21, 22):
            aug[:, j, :2] += d_sh_l
        for j in (9, 10, 11, 23, 24):
            aug[:, j, :2] += d_sh_r

    center_y = aug[:, 2:3, 1].copy()
    aspect_y = float(np.random.uniform(0.85, 1.30))
    aug[:, :, 1] = center_y + (aug[:, :, 1] - center_y) * aspect_y
    torso_2d = max(float(np.mean(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1))), 0.10)
    aug[:, :, :2] += np.random.normal(0.0, 0.015 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


def augment_pushup_2d(sequence):
    """Pure 2D side-view augmentation for Fit3D pushups matching live 16:9 side-view depth, reach, and head gaze."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.18, prob=0.65)

    wr_y_rel = 0.5 * (aug[:, 6, 1] + aug[:, 10, 1]) - aug[:, 2, 1]
    arm_reach = float(np.percentile(wr_y_rel, 95))
    torso_2d = float(np.mean(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1)))
    if arm_reach > 1e-4 and torso_2d > 1e-4:
        target_arm_ratio = float(np.random.uniform(0.85, 1.18))
        scale_x = float(np.clip((arm_reach / torso_2d) / target_arm_ratio, 0.70, 5.00))
        piv_x = aug[:, 2:3, 0].copy()
        aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * scale_x

    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.35)), include_legs=False)
    _enforce_ntu_midline(aug)

    dx_t = float(np.mean(aug[:, 2, 0] - aug[:, 0, 0]))
    dy_t = float(np.mean(aug[:, 0, 1] - aug[:, 2, 1]))
    cur_ang_deg = float(np.degrees(np.arctan2(dy_t, max(abs(dx_t), 1e-6))))
    target_ang_deg = float(np.random.uniform(8.0, 22.0))
    facing = 1.0 if dx_t >= 0.0 else -1.0
    rot_deg = float(np.clip(target_ang_deg - cur_ang_deg, -28.0, 28.0))
    if abs(rot_deg) > 0.5:
        ang = np.radians(-rot_deg) * facing
        c, s = float(np.cos(ang)), float(np.sin(ang))
        piv = aug[:, 2:3, :2].copy()
        rel_x = aug[:, :, 0] - piv[:, :, 0]
        rel_y = aug[:, :, 1] - piv[:, :, 1]
        aug[:, :, 0] = piv[:, :, 0] + c * rel_x - s * rel_y
        aug[:, :, 1] = piv[:, :, 1] + s * rel_x + c * rel_y

    torso_2d = max(float(np.mean(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1))), 0.10)
    w_depth = np.sin(np.linspace(0.0, np.pi, len(aug), dtype=np.float32))
    extra_flat_deg = float(np.random.uniform(0.0, 10.0)) * w_depth
    ang_f = np.radians(extra_flat_deg) * facing
    cf, sf = np.cos(ang_f), np.sin(ang_f)
    piv = aug[:, 2, :2].copy()
    for j in (12, 16):
        rx = aug[:, j, 0] - piv[:, 0]
        ry = aug[:, j, 1] - piv[:, 1]
        aug[:, j, 0] = piv[:, 0] + cf * rx - sf * ry
        aug[:, j, 1] = piv[:, 1] + sf * rx + cf * ry
    depth_shift = float(np.random.uniform(0.0, 0.18)) * torso_2d * w_depth
    for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
        aug[:, j, 1] -= depth_shift
    aug[:, 3, 1] += float(np.random.uniform(-0.04, 0.16)) * torso_2d

    aug[:, :, :2] += np.random.normal(0.0, 0.012 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Standing Curls (Biceps & Hammer) ---
def normalize_standing_sagittal(sequence, masked_joints=UPPER_BODY_MASK):
    """2D side-view canonical normalization for standing upper-body curls (pre-mask 2D torso scale, Z=0)."""
    seq = np.array(sequence, dtype=np.float32)
    forearm_dx = float(np.mean(0.5 * (seq[:, 6, 0] + seq[:, 10, 0]) - 0.5 * (seq[:, 5, 0] + seq[:, 9, 0])))
    head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
    facing_sign = (1.0 if forearm_dx >= 0.0 else -1.0) if abs(forearm_dx) >= 0.015 else (1.0 if head_dx >= 0.0 else -1.0)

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


def augment_standing_curl_2d(sequence):
    """Pure 2D side-view augmentation for standing Fit3D curls."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.18, prob=0.65)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.40)), include_legs=False)

    piv_x = aug[:, 2:3, 0].copy()
    piv_y = aug[:, 2:3, 1].copy()
    aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(0.72, 1.32))
    aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.90, 1.15))

    torso_2d = max(float(np.mean(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1))), 0.10)
    aug[:, :, :2] += np.random.normal(0.0, 0.012 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Deadlift ---
def deadlift_facing_sign(seq):
    """Forward-facing sign for deadlifts using knees-over-hips + wrists-over-ankles (never flips on top slant)."""
    kn_dx = float(np.mean(0.5 * (seq[:, 13, 0] + seq[:, 17, 0]) - seq[:, 0, 0]))
    wr_an_dx = float(np.mean(0.5 * (seq[:, 6, 0] + seq[:, 10, 0]) - 0.5 * (seq[:, 14, 0] + seq[:, 18, 0])))
    sh_dx = float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
    cue = kn_dx + 0.5 * wr_an_dx
    if abs(cue) >= 0.015:
        return 1.0 if cue >= 0.0 else -1.0
    return 1.0 if sh_dx >= 0.0 else -1.0


def normalize_deadlift_sagittal(sequence, masked_joints=FULL_BODY_MASK):
    seq = np.array(sequence, dtype=np.float32)
    return _normalize_sagittal_p90(seq, deadlift_facing_sign(seq), masked_joints)


def augment_deadlift_2d(sequence):
    """Pure 2D side-view augmentation for Fit3D deadlifts."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.14, prob=0.65)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.38)), include_legs=True)

    piv_x = aug[:, 2:3, 0].copy()
    piv_y = aug[:, 2:3, 1].copy()
    aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(0.82, 1.28))
    aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.88, 1.18))

    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.012 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Dumbbell Reverse Lunge ---
def lunge_facing_sign(seq):
    """Forward-facing sign for reverse lunges using knee-over-ankle + nose-over-neck (160/160 Fit3D agreement)."""
    kn_an_dx = float(np.mean(0.5 * (seq[:, 13, 0] + seq[:, 17, 0]) - 0.5 * (seq[:, 14, 0] + seq[:, 18, 0])))
    head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
    cue = kn_an_dx + head_dx
    if abs(cue) >= 0.01:
        return 1.0 if cue >= 0.0 else -1.0
    return 1.0 if head_dx >= 0.0 else -1.0


def normalize_lunge_sagittal(sequence, masked_joints=FULL_BODY_MASK):
    seq = np.array(sequence, dtype=np.float32)
    return _normalize_sagittal_p90(seq, lunge_facing_sign(seq), masked_joints)


def augment_lunge_2d(sequence):
    """2D side-view augmentation for Fit3D reverse lunges: bridges leg/torso ratio, upright torso pitch, stride & span."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.22, prob=0.75)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.35)), include_legs=False)

    # Independent leg-to-torso & stride scaling around hips
    leg_scale_y = float(np.random.uniform(0.62, 1.05))
    leg_scale_x = float(np.random.uniform(0.95, 1.65))
    hip_xy = 0.5 * (aug[:, 12, :2] + aug[:, 16, :2])
    for j in (13, 14, 15, 17, 18, 19):
        aug[:, j, 0] = hip_xy[:, 0] + (aug[:, j, 0] - hip_xy[:, 0]) * leg_scale_x
        aug[:, j, 1] = hip_xy[:, 1] + (aug[:, j, 1] - hip_xy[:, 1]) * leg_scale_y

    # Natural upright torso pitch variation (-10° to +8°)
    facing = lunge_facing_sign(aug)
    pitch_deg = float(np.random.uniform(-10.0, 8.0))
    if abs(pitch_deg) > 0.5:
        ang = np.radians(pitch_deg) * facing
        c, s_sin = float(np.cos(ang)), float(np.sin(ang))
        piv = hip_xy.copy()
        for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24):
            rx = aug[:, j, 0] - piv[:, 0]
            ry = aug[:, j, 1] - piv[:, 1]
            aug[:, j, 0] = piv[:, 0] + c * rx - s_sin * ry
            aug[:, j, 1] = piv[:, 1] + s_sin * rx + c * ry

    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    arm_dx = facing * float(np.random.uniform(-0.04, 0.14)) * torso_2d
    arm_dy = float(np.random.uniform(-0.05, 0.14)) * torso_2d
    for j in (5, 9):
        aug[:, j, 0] += 0.5 * arm_dx
        aug[:, j, 1] += 0.5 * arm_dy
    for j in (6, 7, 10, 11, 21, 22, 23, 24):
        aug[:, j, 0] += arm_dx
        aug[:, j, 1] += arm_dy

    aug[:, :, :2] += np.random.normal(0.0, 0.012 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Burpees ---
def burpees_facing_sign(seq):
    """Forward-facing sign for burpees using horizontal-plank shoulder-over-hip + nose-over-neck (172/172 agreement)."""
    sh = seq[:, 2, :2]
    an = 0.5 * (seq[:, 14, :2] + seq[:, 18, :2])
    vd = np.abs(an[:, 1] - sh[:, 1])
    hs = np.abs(an[:, 0] - sh[:, 0])
    horiz = hs > (vd * 0.75)
    plank_dx = float(np.mean(seq[horiz, 2, 0] - seq[horiz, 0, 0])) if np.any(horiz) else float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
    head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
    cue = plank_dx if abs(plank_dx) >= 0.02 else head_dx
    return 1.0 if cue >= 0.0 else -1.0


def normalize_burpees_sagittal(sequence, masked_joints=FULL_BODY_MASK):
    seq = np.array(sequence, dtype=np.float32)
    return _normalize_sagittal_p90(seq, burpees_facing_sign(seq), masked_joints)


def augment_burpees_2d(sequence):
    """2D side-view augmentation for Fit3D burpees: trims padding, flattens overhead plank to level webcam & bridges indoor low-hop."""
    aug = np.copy(sequence).astype(np.float32)
    n = len(aug)

    if n >= 12 and np.random.rand() < 0.75:
        sh = aug[:, 2, :2]
        an = 0.5 * (aug[:, 14, :2] + aug[:, 18, :2])
        vd = np.abs(an[:, 1] - sh[:, 1])
        sh_h = max(float(np.percentile(vd, 95)), 1e-5)
        active = np.where((vd / sh_h) < 0.85)[0]
        if len(active) >= 6:
            s_act = max(0, int(active[0]) - int(np.random.uniform(1, 5)))
            e_act = min(n, int(active[-1]) + int(np.random.uniform(1, 5)))
            if e_act - s_act >= 8:
                sub = aug[s_act:e_act]
                aug = sub[np.linspace(0, len(sub) - 1, n, dtype=int)]

    piv_x = aug[:, 2:3, 0].copy()
    piv_y = aug[:, 2:3, 1].copy()
    aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(1.05, 2.35))
    aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.84, 1.24))

    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.28)), include_legs=True)

    leg_scale = float(np.random.uniform(0.78, 1.15))
    hip_xy = 0.5 * (aug[:, 12, :2] + aug[:, 16, :2])
    for j in (13, 14, 15, 17, 18, 19):
        aug[:, j, :2] = hip_xy + (aug[:, j, :2] - hip_xy) * leg_scale

    facing = burpees_facing_sign(aug)
    sh = aug[:, 2, :2]
    an = 0.5 * (aug[:, 14, :2] + aug[:, 18, :2])
    vd = np.abs(an[:, 1] - sh[:, 1])
    hs = np.abs(an[:, 0] - sh[:, 0])
    w_plank = np.clip((hs / np.maximum(vd, 1e-4) - 0.65) / 0.60, 0.0, 1.0).astype(np.float32)
    horiz_idx = w_plank > 0.3
    if np.any(horiz_idx):
        dx_p = float(np.mean(facing * (aug[horiz_idx, 2, 0] - aug[horiz_idx, 0, 0])))
        dy_p = float(np.mean(aug[horiz_idx, 0, 1] - aug[horiz_idx, 2, 1]))
        cur_ang = float(np.degrees(np.arctan2(dy_p, max(dx_p, 1e-5))))
        target_ang = float(np.random.uniform(0.0, 18.0))
        rot_deg = float(np.clip(target_ang - cur_ang, -26.0, 14.0))
        if abs(rot_deg) > 0.5:
            ang = np.radians(-rot_deg * w_plank) * facing
            c, s_sin = np.cos(ang)[:, None], np.sin(ang)[:, None]
            piv = aug[:, 2:3, :2].copy()
            rx = aug[:, :, 0] - piv[:, :, 0]
            ry = aug[:, :, 1] - piv[:, :, 1]
            aug[:, :, 0] = piv[:, :, 0] + c * rx - s_sin * ry
            aug[:, :, 1] = piv[:, :, 1] + s_sin * rx + c * ry

    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    if np.random.rand() < 0.25:
        sh = aug[:, 2, :2]
        an = 0.5 * (aug[:, 14, :2] + aug[:, 18, :2])
        vd = np.abs(an[:, 1] - sh[:, 1])
        hs = np.abs(an[:, 0] - sh[:, 0])
        standing_tail = (np.arange(n) >= int(0.78 * n)) & (vd > hs)
        if np.any(standing_tail):
            idx_t = np.where(standing_tail)[0]
            ramp = np.linspace(0.25, 1.0, len(idx_t), dtype=np.float32)
            reach_el = np.random.uniform(0.30, 0.65) * torso_2d * ramp
            reach_wr = np.random.uniform(0.60, 1.25) * torso_2d * ramp
            fwd = facing * np.random.uniform(-0.08, 0.14) * torso_2d * ramp
            for j in (5, 9):
                aug[idx_t, j, 1] = aug[idx_t, 2, 1] - reach_el
                aug[idx_t, j, 0] = aug[idx_t, 2, 0] + 0.5 * fwd
            for j in (6, 7, 10, 11, 21, 22, 23, 24):
                aug[idx_t, j, 1] = aug[idx_t, 2, 1] - reach_wr
                aug[idx_t, j, 0] = aug[idx_t, 2, 0] + fwd

    aug[:, :, :2] += np.random.normal(0.0, 0.012 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Mule Kick ---
def mule_kick_facing_sign(seq):
    """Forward-facing sign for mule kicks using tabletop shoulder-over-hip + head-over-neck (158/160 agreement)."""
    an_y = 0.5 * (seq[:, 14, 1] + seq[:, 18, 1])
    low_mask = an_y >= np.median(an_y)
    sh_dx = float(np.mean(seq[low_mask, 2, 0] - seq[low_mask, 0, 0])) if np.any(low_mask) else float(np.mean(seq[:, 2, 0] - seq[:, 0, 0]))
    head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
    cue = sh_dx if abs(sh_dx) >= 0.02 else head_dx
    return 1.0 if cue >= 0.0 else -1.0


def normalize_mule_kick_sagittal(sequence, masked_joints=FULL_BODY_MASK):
    seq = np.array(sequence, dtype=np.float32)
    return _normalize_sagittal_p90(seq, mule_kick_facing_sign(seq), masked_joints)


def augment_mule_kick_2d(sequence):
    """2D side-view augmentation for Fit3D mule kicks: bridges Fit3D handstands to level-torso 16:9 webcam kicks."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.12, prob=0.55)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.28)), include_legs=True)

    facing = mule_kick_facing_sign(aug)
    torso_0 = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)

    # 1. Bridge Fit3D vertical handstand kicks -> level-torso side-view mule kicks (70% prob)
    if np.random.rand() < 0.70:
        rot_down_deg = float(np.random.uniform(24.0, 56.0))
        ang = np.radians(-rot_down_deg) * facing
        c, s_sin = float(np.cos(ang)), float(np.sin(ang))
        piv = aug[:, 2:3, :2].copy()
        for j in (0, 1, 12, 13, 14, 15, 16, 17, 18, 19):
            rx = aug[:, j, 0] - piv[:, 0, 0]
            ry = aug[:, j, 1] - piv[:, 0, 1]
            aug[:, j, 0] = piv[:, 0, 0] + c * rx - s_sin * ry
            aug[:, j, 1] = piv[:, 0, 1] + s_sin * rx + c * ry
        base_f = 0.5 * (aug[0] + aug[-1])
        amp = float(np.random.uniform(0.58, 1.00))
        for j in (0, 12, 13, 14, 15, 16, 17, 18, 19):
            aug[:, j, :2] = base_f[j, :2] + (aug[:, j, :2] - base_f[j, :2]) * amp
        leg_back = -facing * float(np.random.uniform(0.15, 0.75)) * torso_0
        for j in (13, 17):
            aug[:, j, 0] += 0.45 * leg_back
        for j in (14, 15, 18, 19):
            aug[:, j, 0] += leg_back
    else:
        rot_deg = float(np.random.uniform(-6.0, 10.0))
        if abs(rot_deg) > 0.5:
            ang = np.radians(rot_deg) * facing
            c, s_sin = float(np.cos(ang)), float(np.sin(ang))
            piv = aug[:, 2:3, :2].copy()
            rx = aug[:, :, 0] - piv[:, :, 0]
            ry = aug[:, :, 1] - piv[:, :, 1]
            aug[:, :, 0] = piv[:, :, 0] + c * rx - s_sin * ry
            aug[:, :, 1] = piv[:, :, 1] + s_sin * rx + c * ry

    # 2. Bridge 1:1 Fit3D vs 16:9 / 4:3 landscape webcam aspect ratio (stretches wr_y & an_y_max from ~0.97 to ~1.45)
    piv_x = aug[:, 2:3, 0].copy()
    piv_y = aug[:, 2:3, 1].copy()
    aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(0.88, 1.25))
    aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.95, 1.60))

    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.012 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Overhead Trap Raises (Side View Upper Body) ---
def trap_raise_facing_sign(seq):
    """Forward-facing sign for overhead trap raises using forward wrist reach in lower/mid arc + head fallback."""
    wr_y = 0.5 * (seq[:, 6, 1] + seq[:, 10, 1])
    low_mask = wr_y >= np.median(wr_y)
    wr_dx = (
        float(np.mean(0.5 * (seq[low_mask, 6, 0] + seq[low_mask, 10, 0]) - seq[low_mask, 2, 0]))
        if np.any(low_mask)
        else float(np.mean(0.5 * (seq[:, 6, 0] + seq[:, 10, 0]) - seq[:, 2, 0]))
    )
    head_dx = float(np.mean(seq[:, 3, 0] - seq[:, 2, 0]))
    cue = wr_dx if abs(wr_dx) >= 0.02 else head_dx
    return 1.0 if cue >= 0.0 else -1.0


def normalize_trap_raise_sagittal(sequence, masked_joints=UPPER_BODY_MASK):
    seq = np.array(sequence, dtype=np.float32)
    return _normalize_sagittal_p90(seq, trap_raise_facing_sign(seq), masked_joints)


def augment_trap_raise_2d(sequence):
    """2D side-view augmentation for Fit3D overhead trap raises: bridges foreshortened Fit3D arc (wr_x~0.26) to strict side-view straight-arm overhead arc."""
    aug = _random_subwindow_trim(np.copy(sequence).astype(np.float32), max_trim=0.16, prob=0.55)
    n = len(aug)
    _collapse_sagittal_span(aug, float(np.random.uniform(0.02, 0.32)), include_legs=False)
    facing = trap_raise_facing_sign(aug)
    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)

    # 1. Bridge Fit3D bent/foreshortened start (el_ang=92°, wr_x=+0.26) -> straight-arm side-view front-to-overhead arc (80% prob)
    if np.random.rand() < 0.80:
        wr_y = 0.5 * (aug[:, 6, 1] + aug[:, 10, 1])
        bot_y, top_y = float(np.percentile(wr_y, 92)), float(np.percentile(wr_y, 5))
        phase = (
            np.clip((bot_y - wr_y) / (bot_y - top_y), 0.0, 1.0).astype(np.float32)
            if (bot_y - top_y) > 0.05
            else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
        )

        start_deg = float(np.random.uniform(18.0, 62.0))
        peak_deg = float(np.random.uniform(146.0, 178.0))
        soft_bend_deg = float(np.random.uniform(0.0, 22.0))
        u_len = float(np.random.uniform(0.46, 0.58)) * torso_2d
        f_len = float(np.random.uniform(0.44, 0.56)) * torso_2d
        aspect_x = float(np.random.uniform(0.54, 1.08))

        ang_u = np.radians(start_deg + (peak_deg - start_deg) * phase)
        ang_f = ang_u + np.radians(soft_bend_deg * (0.4 + 0.6 * (1.0 - phase)))
        du_x = facing * u_len * np.sin(ang_u) * aspect_x
        du_y = u_len * np.cos(ang_u)
        df_x = facing * f_len * np.sin(ang_f) * aspect_x
        df_y = f_len * np.cos(ang_f)

        for sh_j, el_j, wr_j, h_js in ((4, 5, 6, (7, 21, 22)), (8, 9, 10, (11, 23, 24))):
            aug[:, el_j, 0] = aug[:, sh_j, 0] + du_x
            aug[:, el_j, 1] = aug[:, sh_j, 1] + du_y
            aug[:, wr_j, 0] = aug[:, el_j, 0] + df_x
            aug[:, wr_j, 1] = aug[:, el_j, 1] + df_y
            for hj in h_js:
                aug[:, hj, 0] = aug[:, wr_j, 0] + 0.14 * df_x
                aug[:, hj, 1] = aug[:, wr_j, 1] + 0.14 * df_y
    else:
        piv_x = aug[:, 2:3, 0].copy()
        piv_y = aug[:, 2:3, 1].copy()
        aug[:, :, 0] = piv_x + (aug[:, :, 0] - piv_x) * float(np.random.uniform(1.00, 2.40))
        aug[:, :, 1] = piv_y + (aug[:, :, 1] - piv_y) * float(np.random.uniform(0.90, 1.15))

    # Mild natural upright spine pitch (-4° to +5°)
    pitch_deg = float(np.random.uniform(-4.0, 5.0))
    if abs(pitch_deg) > 0.5:
        ang = np.radians(pitch_deg) * facing
        c, s_sin = float(np.cos(ang)), float(np.sin(ang))
        piv = aug[:, 0:1, :2].copy()
        for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24):
            rx = aug[:, j, 0] - piv[:, 0, 0]
            ry = aug[:, j, 1] - piv[:, 0, 1]
            aug[:, j, 0] = piv[:, 0, 0] + c * rx - s_sin * ry
            aug[:, j, 1] = piv[:, 0, 1] + s_sin * rx + c * ry

    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.012 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# --- Front-View Upper Body (Overhead Shoulder Press, Side Lateral Raise & Band Pull Apart) ---
def normalize_front_upper_2d(sequence, masked_joints=UPPER_BODY_MASK):
    """Aspect-invariant Z-free 2D front-view upper-body normalization: X/p90(shoulder_width), Y/p90(torso_height), Z=0."""
    seq = np.array(sequence, dtype=np.float32)
    sh_spans = np.abs(seq[:, 4, 0] - seq[:, 8, 0])
    torso_hs = np.abs(seq[:, 0, 1] - seq[:, 2, 1])
    scale_x = max(float(np.percentile(sh_spans, 90)), 0.05)
    scale_y = max(float(np.percentile(torso_hs, 90)), 0.05)

    masked_set = set(masked_joints)
    norm_seq = np.zeros_like(seq, dtype=np.float32)
    for i in range(len(seq)):
        frame = seq[i]
        center_xy = frame[2, :2].copy()
        for j in range(25):
            if j in masked_set:
                continue
            if np.any(frame[j] != 0.0):
                norm_seq[i, j, 0] = np.clip((frame[j, 0] - center_xy[0]) / scale_x, -5.0, 5.0)
                norm_seq[i, j, 1] = np.clip((frame[j, 1] - center_xy[1]) / scale_y, -5.0, 5.0)
                norm_seq[i, j, 2] = 0.0
    return norm_seq


def augment_ohp_2d(sequence):
    """2D front-view augmentation for Fit3D OHP: bridges Fit3D deep low rack (+0.29/-0.06) to goalpost webcam rack (+0.11/-0.32)."""
    aug = np.copy(sequence).astype(np.float32)
    n = len(aug)
    if np.random.rand() < 0.50:
        aug = mirror_sequence_x(aug)
    aug = _random_subwindow_trim(aug, max_trim=0.14, prob=0.50)

    torso_y = max(float(np.percentile(np.abs(aug[:, 0, 1] - aug[:, 2, 1]), 90)), 0.05)
    sh_x = max(float(np.percentile(np.abs(aug[:, 4, 0] - aug[:, 8, 0]), 90)), 0.05)

    wr_y = 0.5 * (aug[:, 6, 1] + aug[:, 10, 1])
    bot_y, top_y = float(np.percentile(wr_y, 90)), float(np.percentile(wr_y, 10))
    w_top = (
        np.clip((bot_y - wr_y) / (bot_y - top_y), 0.0, 1.0).astype(np.float32)
        if (bot_y - top_y) > 0.04
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )
    w_bot = 1.0 - w_top

    if np.random.rand() < 0.75:
        el_lift = float(np.random.uniform(0.05, 0.25)) * torso_y * w_bot
        wr_lift = float(np.random.uniform(0.08, 0.34)) * torso_y * w_bot
        for j in (5, 9):
            aug[:, j, 1] -= el_lift
        for j in (6, 7, 10, 11, 21, 22, 23, 24):
            aug[:, j, 1] -= wr_lift

    top_reach = float(np.random.uniform(-0.08, 0.16)) * torso_y * w_top
    for j in (5, 9):
        aug[:, j, 1] -= 0.5 * top_reach
    for j in (6, 7, 10, 11, 21, 22, 23, 24):
        aug[:, j, 1] -= top_reach

    arm_w_scale = float(np.random.uniform(0.84, 1.15))
    for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
        aug[:, j, 0] = aug[:, 2, 0] + (aug[:, j, 0] - aug[:, 2, 0]) * arm_w_scale

    aug[:, :, 0] += np.random.normal(0.0, 0.015 * sh_x, aug[:, :, 0].shape).astype(np.float32)
    aug[:, :, 1] += np.random.normal(0.0, 0.012 * torso_y, aug[:, :, 1].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


def augment_lateral_raise_2d(sequence):
    """2D front-view augmentation for Fit3D side lateral raises: mirrors, trims start/end, bridges 72°-108° raise height & arm width."""
    aug = np.copy(sequence).astype(np.float32)
    if np.random.rand() < 0.50:
        aug = mirror_sequence_x(aug)
    aug = _random_subwindow_trim(aug, max_trim=0.14, prob=0.55)

    torso_y = max(float(np.percentile(np.abs(aug[:, 0, 1] - aug[:, 2, 1]), 90)), 0.05)
    sh_x = max(float(np.percentile(np.abs(aug[:, 4, 0] - aug[:, 8, 0]), 90)), 0.05)

    # Bridge Fit3D high-peak raises (~100°-108°) down to clean shoulder-level raises (~72°-105°)
    if np.random.rand() < 0.65:
        base_f = 0.5 * (aug[0] + aug[-1])
        amp_y = float(np.random.uniform(0.72, 1.05))
        for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
            aug[:, j, 1] = base_f[j, 1] + (aug[:, j, 1] - base_f[j, 1]) * amp_y

    # Natural arm-span width variation (bridges soft elbow bend & diagonal arm foreshortening)
    arm_w_scale = float(np.random.uniform(0.84, 1.20))
    for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
        aug[:, j, 0] = aug[:, 2, 0] + (aug[:, j, 0] - aug[:, 2, 0]) * arm_w_scale

    aug[:, :, 0] += np.random.normal(0.0, 0.015 * sh_x, aug[:, :, 0].shape).astype(np.float32)
    aug[:, :, 1] += np.random.normal(0.0, 0.012 * torso_y, aug[:, :, 1].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


def augment_band_pull_apart_2d(sequence):
    """2D front-view augmentation for Fit3D band pull-apart: bridges wide Fit3D 45° start (2.55->3.55) to narrow front webcam (0.45..1.25 -> 1.85..3.75)."""
    aug = np.copy(sequence).astype(np.float32)
    n = len(aug)
    if np.random.rand() < 0.50:
        aug = mirror_sequence_x(aug)
    aug = _random_subwindow_trim(aug, max_trim=0.14, prob=0.50)

    torso_y = max(float(np.percentile(np.abs(aug[:, 0, 1] - aug[:, 2, 1]), 90)), 0.05)
    sh_x = max(float(np.percentile(np.abs(aug[:, 4, 0] - aug[:, 8, 0]), 90)), 0.05)

    wr_sp = np.abs(aug[:, 6, 0] - aug[:, 10, 0])
    lo_sp, hi_sp = float(np.percentile(wr_sp, 10)), float(np.percentile(wr_sp, 90))
    w_out = (
        np.clip((wr_sp - lo_sp) / (hi_sp - lo_sp), 0.0, 1.0).astype(np.float32)
        if (hi_sp - lo_sp) > 0.05 * sh_x
        else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
    )

    # 1. Bridge Fit3D wide start -> narrow front-view webcam start (0.40-1.25x) and full pull peak (1.85-3.75x)
    cx = aug[:, 2, 0]
    if np.random.rand() < 0.80:
        start_scale = float(np.random.uniform(0.18, 0.52))
        peak_scale = float(np.random.uniform(0.52, 1.05))
        scale_t = start_scale + (peak_scale - start_scale) * w_out
        for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
            aug[:, j, 0] = cx + (aug[:, j, 0] - cx) * scale_t
    else:
        arm_w = float(np.random.uniform(0.65, 1.08))
        for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
            aug[:, j, 0] = cx + (aug[:, j, 0] - cx) * arm_w

    # 2. Natural horizontal chest-to-shoulder plane variation (-0.12 to +0.20 * torso_y)
    dy = float(np.random.uniform(-0.12, 0.20)) * torso_y
    for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
        aug[:, j, 1] += dy

    aug[:, :, 0] += np.random.normal(0.0, 0.015 * sh_x, aug[:, :, 0].shape).astype(np.float32)
    aug[:, :, 1] += np.random.normal(0.0, 0.012 * torso_y, aug[:, :, 1].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


# ==========================================
# 3. 2D JITTER & SYNTHETIC BAD FORM (NTU-25, MediaPipe +Y=Down)
# ==========================================
def jitter_2d_sequence(sequence):
    """Adds light 2D landmark jitter scaled by 2D torso length and preserves the exact NTU-25 midline invariant."""
    aug = np.copy(sequence).astype(np.float32)
    torso_2d = max(float(np.percentile(np.linalg.norm(aug[:, 2, :2] - aug[:, 0, :2], axis=1), 90)), 0.05)
    aug[:, :, :2] += np.random.normal(0.0, 0.012 * torso_2d, aug[:, :, :2].shape).astype(np.float32)
    _enforce_ntu_midline(aug)
    return aug


def generate_synthetic_bad_form(sequence, exercise):
    bad = np.copy(sequence).astype(np.float32)

    if exercise == "pushup":
        s2d = max(float(np.mean(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1))), 0.10)
        dx_t = float(np.mean(bad[:, 2, 0] - bad[:, 0, 0]))
        facing = 1.0 if dx_t >= 0.0 else -1.0
        fault = np.random.choice(["sag", "pike"], p=[0.55, 0.45])
        w = 0.85 + 0.15 * np.sin(np.linspace(0.0, np.pi, len(bad), dtype=np.float32))
        deg = np.random.uniform(25.0, 44.0) * w if fault == "sag" else -np.random.uniform(28.0, 50.0) * w
        ang = np.radians(-deg) * facing
        c, s_sin = np.cos(ang), np.sin(ang)
        piv = bad[:, 2, :2].copy()
        for j in (12, 16):
            rx = bad[:, j, 0] - piv[:, 0]
            ry = bad[:, j, 1] - piv[:, 1]
            bad[:, j, 0] = piv[:, 0] + c * rx - s_sin * ry
            bad[:, j, 1] = piv[:, 1] + s_sin * rx + c * ry

        bad[:, :, :2] += np.random.normal(0.0, 0.015 * s2d, bad[:, :, :2].shape).astype(np.float32)
        _enforce_ntu_midline(bad)
        return bad

    elif exercise in ("dumbbell_biceps_curls", "dumbbell_hammer_curls"):
        s2d = max(float(np.mean(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1))), 0.10)
        w = np.sin(np.linspace(0.0, np.pi, len(bad), dtype=np.float32))
        forearm_dx = float(np.mean(0.5 * (bad[:, 6, 0] + bad[:, 10, 0]) - 0.5 * (bad[:, 5, 0] + bad[:, 9, 0])))
        head_dx = float(np.mean(bad[:, 3, 0] - bad[:, 2, 0]))
        facing = (1.0 if forearm_dx >= 0.0 else -1.0) if abs(forearm_dx) >= 0.015 else (1.0 if head_dx >= 0.0 else -1.0)
        fault = np.random.choice(["elbow_swing", "torso_lean_back", "elbow_drag_back"], p=[0.45, 0.35, 0.20])
        if fault == "elbow_swing":
            dx = facing * np.random.uniform(0.28, 0.55) * s2d * w
            dy = np.random.uniform(0.16, 0.36) * s2d * w
            for j in (5, 9, 6, 10, 7, 11, 21, 22, 23, 24):
                bad[:, j, 0] += dx
                bad[:, j, 1] -= dy
        elif fault == "torso_lean_back":
            lean = -facing * np.random.uniform(0.25, 0.50) * s2d * w
            for j in (3, 4, 8):
                bad[:, j, 0] += lean
            for j in (5, 9):
                bad[:, j, 0] -= lean * 0.35
        else:
            drag = -facing * np.random.uniform(0.22, 0.42) * s2d * w
            lift = np.random.uniform(0.12, 0.26) * s2d * w
            for j in (5, 9):
                bad[:, j, 0] += drag
                bad[:, j, 1] -= lift
            for j in (6, 10, 7, 11, 21, 22, 23, 24):
                bad[:, j, 0] += drag * 0.5
                bad[:, j, 1] -= lift * 0.5

        bad[:, :, :2] += np.random.normal(0.0, 0.015 * s2d, bad[:, :, :2].shape).astype(np.float32)
        _enforce_ntu_midline(bad)
        return bad

    elif exercise == "dumbbell_overhead_shoulder_press":
        n = len(bad)
        sy = max(float(np.percentile(np.abs(bad[:, 0, 1] - bad[:, 2, 1]), 90)), 0.05)
        sx = max(float(np.percentile(np.abs(bad[:, 4, 0] - bad[:, 8, 0]), 90)), 0.05)

        wr_y = 0.5 * (bad[:, 6, 1] + bad[:, 10, 1])
        bot_y, top_y = float(np.percentile(wr_y, 90)), float(np.percentile(wr_y, 10))
        w = (
            np.clip((bot_y - wr_y) / (bot_y - top_y), 0.0, 1.0).astype(np.float32)
            if (bot_y - top_y) > 0.04
            else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
        )

        fault = np.random.choice(["uneven_press", "elbow_wing_flare", "lateral_torso_lean", "half_press_shrug"], p=[0.30, 0.25, 0.25, 0.20])
        if fault == "uneven_press":
            base_f = 0.5 * (bad[0] + bad[-1])
            lag_joints = (5, 6, 7, 21, 22) if np.random.rand() < 0.5 else (9, 10, 11, 23, 24)
            lag_frac = float(np.random.uniform(0.60, 0.90))
            for j in lag_joints:
                bad[:, j, :2] = bad[:, j, :2] + lag_frac * (base_f[j, :2] - bad[:, j, :2]) * w[:, None]
            side_sign = 1.0 if lag_joints[0] == 5 else -1.0
            tilt = np.random.uniform(0.10, 0.20) * sy * w
            bad[:, 4, 1] += side_sign * tilt
            bad[:, 8, 1] -= side_sign * tilt
        elif fault == "elbow_wing_flare":
            l_dir = float(np.sign(np.mean(bad[:, 4, 0] - bad[:, 8, 0]))) or 1.0
            flare_x = np.random.uniform(0.55, 0.95) * sx * (0.35 + 0.65 * w)
            drop_y = np.random.uniform(0.25, 0.45) * sy * (0.35 + 0.65 * w)
            bad[:, 5, 0] += l_dir * flare_x
            bad[:, 9, 0] -= l_dir * flare_x
            bad[:, 5, 1] += drop_y
            bad[:, 9, 1] += drop_y
            for j in (6, 7, 21, 22):
                bad[:, j, 0] -= l_dir * 0.30 * flare_x
                bad[:, j, 1] += 0.45 * drop_y
            for j in (10, 11, 23, 24):
                bad[:, j, 0] += l_dir * 0.30 * flare_x
                bad[:, j, 1] += 0.45 * drop_y
        elif fault == "lateral_torso_lean":
            side = float(np.random.choice([-1.0, 1.0]))
            lean_x = side * np.random.uniform(0.45, 0.78) * sx * w
            tilt_y = side * np.random.uniform(0.14, 0.26) * sy * w
            for j in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24):
                bad[:, j, 0] += lean_x
            bad[:, 3, 0] += 0.35 * lean_x
            for j in (4, 5, 6, 7, 21, 22):
                bad[:, j, 1] += tilt_y
            for j in (8, 9, 10, 11, 23, 24):
                bad[:, j, 1] -= tilt_y
        else:
            base_f = 0.5 * (bad[0] + bad[-1])
            keep_frac = float(np.random.uniform(0.20, 0.42))
            for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
                bad[:, j, :2] = base_f[j, :2] + (bad[:, j, :2] - base_f[j, :2]) * keep_frac
            shrug = np.random.uniform(0.20, 0.35) * sy * w
            for j in (4, 8):
                bad[:, j, 1] -= shrug
            bad[:, 3, 1] += 0.14 * sy * w

        bad[:, :, 0] += np.random.normal(0.0, 0.015 * sx, bad[:, :, 0].shape).astype(np.float32)
        bad[:, :, 1] += np.random.normal(0.0, 0.012 * sy, bad[:, :, 1].shape).astype(np.float32)
        _enforce_ntu_midline(bad)
        return bad

    elif exercise == "overhead_trap_raises":
        n = len(bad)
        s2d = max(float(np.percentile(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1), 90)), 0.05)
        facing = trap_raise_facing_sign(bad)

        wr_y = 0.5 * (bad[:, 6, 1] + bad[:, 10, 1])
        bot_y, top_y = float(np.percentile(wr_y, 90)), float(np.percentile(wr_y, 10))
        w = (
            np.clip((bot_y - wr_y) / (bot_y - top_y), 0.0, 1.0).astype(np.float32)
            if (bot_y - top_y) > 0.05
            else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
        )

        fault = np.random.choice(["bent_elbow_curl", "backward_torso_heave", "shallow_half_raise", "shrug_forward_drift"], p=[0.30, 0.30, 0.20, 0.20])
        if fault == "bent_elbow_curl":
            el_drop = np.random.uniform(0.30, 0.55) * s2d * w
            el_fwd = facing * np.random.uniform(0.15, 0.35) * s2d * w
            wr_back = -facing * np.random.uniform(0.32, 0.58) * s2d * w
            wr_drop = np.random.uniform(0.22, 0.45) * s2d * w
            for j in (5, 9):
                bad[:, j, 0] += el_fwd
                bad[:, j, 1] += el_drop
            for j in (6, 7, 10, 11, 21, 22, 23, 24):
                bad[:, j, 0] += wr_back
                bad[:, j, 1] += wr_drop
        elif fault == "backward_torso_heave":
            ang = np.radians(-np.random.uniform(20.0, 34.0) * w) * facing
            c, s_sin = np.cos(ang), np.sin(ang)
            piv = bad[:, 0, :2].copy()
            for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24):
                rx = bad[:, j, 0] - piv[:, 0]
                ry = bad[:, j, 1] - piv[:, 1]
                bad[:, j, 0] = piv[:, 0] + c * rx - s_sin * ry
                bad[:, j, 1] = piv[:, 1] + s_sin * rx + c * ry
        elif fault == "shallow_half_raise":
            base_f = 0.5 * (bad[0] + bad[-1])
            keep_frac = float(np.random.uniform(0.25, 0.50))
            for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
                bad[:, j, :2] = base_f[j, :2] + (bad[:, j, :2] - base_f[j, :2]) * keep_frac
            shrug = np.random.uniform(0.16, 0.30) * s2d * w
            for j in (4, 8):
                bad[:, j, 1] -= shrug
            bad[:, 3, 1] += 0.10 * s2d * w
        else:
            shrug = np.random.uniform(0.20, 0.35) * s2d * w
            fwd_poke = facing * np.random.uniform(0.22, 0.42) * s2d * w
            arm_fwd = facing * np.random.uniform(0.35, 0.62) * s2d * w
            arm_drop = np.random.uniform(0.24, 0.45) * s2d * w
            for j in (4, 8):
                bad[:, j, 1] -= shrug
            bad[:, 3, 0] += fwd_poke
            bad[:, 3, 1] += 0.14 * s2d * w
            for j in (5, 9):
                bad[:, j, 0] += 0.55 * arm_fwd
                bad[:, j, 1] += 0.55 * arm_drop
            for j in (6, 7, 10, 11, 21, 22, 23, 24):
                bad[:, j, 0] += arm_fwd
                bad[:, j, 1] += arm_drop

        bad[:, :, :2] += np.random.normal(0.0, 0.015 * s2d, bad[:, :, :2].shape).astype(np.float32)
        _enforce_ntu_midline(bad)
        return bad

    elif exercise == "side_lateral_raise":
        n = len(bad)
        sy = max(float(np.percentile(np.abs(bad[:, 0, 1] - bad[:, 2, 1]), 90)), 0.05)
        sx = max(float(np.percentile(np.abs(bad[:, 4, 0] - bad[:, 8, 0]), 90)), 0.05)

        wr_y = 0.5 * (bad[:, 6, 1] + bad[:, 10, 1])
        bot_y, top_y = float(np.percentile(wr_y, 90)), float(np.percentile(wr_y, 10))
        w = (
            np.clip((bot_y - wr_y) / (bot_y - top_y), 0.0, 1.0).astype(np.float32)
            if (bot_y - top_y) > 0.04
            else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
        )

        fault = np.random.choice(["short_lever_curl", "uneven_single_arm", "torso_sway_shrug", "over_raise_overhead"], p=[0.30, 0.25, 0.25, 0.20])
        if fault == "short_lever_curl":
            pull = np.random.uniform(0.50, 0.80) * w[:, None]
            for wr_j, sh_j, el_j, hand_js in ((6, 4, 5, (7, 21, 22)), (10, 8, 9, (11, 23, 24))):
                shift = pull * (bad[:, sh_j, :2] - bad[:, wr_j, :2])
                bad[:, wr_j, :2] += shift
                bad[:, wr_j, 1] -= np.random.uniform(0.06, 0.18) * sy * w
                for hj in hand_js:
                    bad[:, hj, :2] += shift
                    bad[:, hj, 1] -= 0.10 * sy * w
                bad[:, el_j, 1] += np.random.uniform(0.18, 0.36) * sy * w
        elif fault == "uneven_single_arm":
            base_f = 0.5 * (bad[0] + bad[-1])
            lag_joints = (5, 6, 7, 21, 22) if np.random.rand() < 0.5 else (9, 10, 11, 23, 24)
            lag_frac = float(np.random.uniform(0.62, 0.92))
            for j in lag_joints:
                bad[:, j, :2] = bad[:, j, :2] + lag_frac * (base_f[j, :2] - bad[:, j, :2]) * w[:, None]
            side_sign = 1.0 if lag_joints[0] == 5 else -1.0
            tilt = np.random.uniform(0.08, 0.18) * sy * w
            bad[:, 4, 1] += side_sign * tilt
            bad[:, 8, 1] -= side_sign * tilt
        elif fault == "torso_sway_shrug":
            side = float(np.random.choice([-1.0, 1.0]))
            sway_x = side * np.random.uniform(0.45, 0.80) * sx * w
            tilt_y = side * np.random.uniform(0.12, 0.24) * sy * w
            shrug_y = np.random.uniform(0.16, 0.30) * sy * w
            for j in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24):
                bad[:, j, 0] += sway_x
            bad[:, 3, 0] += 0.30 * sway_x
            bad[:, 3, 1] += 0.10 * sy * w
            for j in (4, 8):
                bad[:, j, 1] -= shrug_y
            for j in (4, 5, 6, 7, 21, 22):
                bad[:, j, 1] += tilt_y
            for j in (8, 9, 10, 11, 23, 24):
                bad[:, j, 1] -= tilt_y
        else:
            el_up = np.random.uniform(0.35, 0.62) * sy * w
            wr_up = np.random.uniform(0.68, 1.05) * sy * w
            pull_in = np.random.uniform(0.28, 0.52) * w
            for j in (5, 9):
                bad[:, j, 1] -= el_up
                bad[:, j, 0] = bad[:, 2, 0] + (bad[:, j, 0] - bad[:, 2, 0]) * (1.0 - 0.5 * pull_in)
            for j in (6, 7, 10, 11, 21, 22, 23, 24):
                bad[:, j, 1] -= wr_up
                bad[:, j, 0] = bad[:, 2, 0] + (bad[:, j, 0] - bad[:, 2, 0]) * (1.0 - pull_in)

        bad[:, :, 0] += np.random.normal(0.0, 0.015 * sx, bad[:, :, 0].shape).astype(np.float32)
        bad[:, :, 1] += np.random.normal(0.0, 0.012 * sy, bad[:, :, 1].shape).astype(np.float32)
        _enforce_ntu_midline(bad)
        return bad

    elif exercise == "band_pull_apart":
        n = len(bad)
        sy = max(float(np.percentile(np.abs(bad[:, 0, 1] - bad[:, 2, 1]), 90)), 0.05)
        sx = max(float(np.percentile(np.abs(bad[:, 4, 0] - bad[:, 8, 0]), 90)), 0.05)

        wr_sp = np.abs(bad[:, 6, 0] - bad[:, 10, 0])
        lo_sp, hi_sp = float(np.percentile(wr_sp, 10)), float(np.percentile(wr_sp, 90))
        w = (
            np.clip((wr_sp - lo_sp) / (hi_sp - lo_sp), 0.0, 1.0).astype(np.float32)
            if (hi_sp - lo_sp) > 0.05 * sx
            else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
        )

        fault = np.random.choice(["arm_height_drift", "diagonal_tilt", "bent_elbow_row", "single_arm_shrug"], p=[0.30, 0.25, 0.25, 0.20])
        if fault == "arm_height_drift":
            direction = 1.0 if np.random.rand() < 0.65 else -1.0
            shift_y = direction * np.random.uniform(0.55, 0.88) * sy * (0.40 + 0.60 * w)
            for j in (5, 9):
                bad[:, j, 1] += 0.65 * shift_y
            for j in (6, 7, 10, 11, 21, 22, 23, 24):
                bad[:, j, 1] += shift_y
        elif fault == "diagonal_tilt":
            sgn = float(np.random.choice([-1.0, 1.0]))
            tilt = sgn * np.random.uniform(0.36, 0.60) * sy * (0.25 + 0.75 * w)
            bad[:, 5, 1] += 0.55 * tilt
            bad[:, 9, 1] -= 0.55 * tilt
            for j in (6, 7, 21, 22):
                bad[:, j, 1] += tilt
            for j in (10, 11, 23, 24):
                bad[:, j, 1] -= tilt
        elif fault == "bent_elbow_row":
            pull = np.random.uniform(0.55, 0.85) * w[:, None]
            for wr_j, sh_j, el_j, hand_js in ((6, 4, 5, (7, 21, 22)), (10, 8, 9, (11, 23, 24))):
                shift = pull * (bad[:, sh_j, :2] - bad[:, wr_j, :2])
                bad[:, wr_j, :2] += shift
                bad[:, wr_j, 1] -= np.random.uniform(0.05, 0.16) * sy * w
                for hj in hand_js:
                    bad[:, hj, :2] += shift
                    bad[:, hj, 1] -= 0.08 * sy * w
                bad[:, el_j, 1] += np.random.uniform(0.28, 0.48) * sy * w
        else:
            base_f = 0.5 * (bad[0] + bad[-1])
            pin_js = (5, 6, 7, 21, 22) if np.random.rand() < 0.5 else (9, 10, 11, 23, 24)
            for j in pin_js:
                bad[:, j, :2] = bad[:, j, :2] + float(np.random.uniform(0.75, 0.95)) * (base_f[j, :2] - bad[:, j, :2]) * w[:, None]
            shrug = np.random.uniform(0.20, 0.34) * sy * w
            for j in (4, 8):
                bad[:, j, 1] -= shrug
            bad[:, 3, 1] += 0.12 * sy * w

        bad[:, :, 0] += np.random.normal(0.0, 0.015 * sx, bad[:, :, 0].shape).astype(np.float32)
        bad[:, :, 1] += np.random.normal(0.0, 0.012 * sy, bad[:, :, 1].shape).astype(np.float32)
        _enforce_ntu_midline(bad)
        return bad

    elif exercise == "barbell_row":
        s2d = max(float(np.mean(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1))), 0.10)
        w = np.sin(np.linspace(0.0, np.pi, len(bad), dtype=np.float32))
        dx_t = float(np.mean(bad[:, 2, 0] - bad[:, 0, 0]))
        facing = 1.0 if dx_t >= 0.0 else -1.0
        fault = np.random.choice(["torso_heave", "back_round", "curl_swing"])
        if fault == "torso_heave":
            heave_y = np.random.uniform(0.35, 0.65) * s2d * w
            heave_x = -facing * np.random.uniform(0.20, 0.40) * s2d * w
            for j in (2, 3, 4, 8, 20):
                bad[:, j, 1] -= heave_y
                bad[:, j, 0] += heave_x
            for j in (5, 9):
                bad[:, j, 1] -= 0.5 * heave_y
                bad[:, j, 0] += 0.5 * heave_x
        elif fault == "back_round":
            hump = np.random.uniform(0.20, 0.40) * s2d * w
            for j in (2, 4, 8, 20):
                bad[:, j, 1] += hump * 0.65
                bad[:, j, 0] += facing * hump * 0.35
            bad[:, 3, 1] += hump * 1.45
            bad[:, 3, 0] += facing * hump * 0.55
        else:
            curl_x = facing * np.random.uniform(0.35, 0.70) * s2d * w
            curl_y = np.random.uniform(0.25, 0.50) * s2d * w
            for j in (6, 10, 7, 11, 21, 22, 23, 24):
                bad[:, j, 0] += curl_x
                bad[:, j, 1] -= curl_y

        bad[:, :, :2] += np.random.normal(0.0, 0.015 * s2d, bad[:, :, :2].shape).astype(np.float32)
        _enforce_ntu_midline(bad)
        return bad

    elif exercise == "deadlift":
        s2d = max(float(np.percentile(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1), 90)), 0.05)
        w_mid = np.sin(np.linspace(0.0, np.pi, len(bad), dtype=np.float32))
        w_hinge = 1.0 - 0.55 * w_mid
        facing = deadlift_facing_sign(bad)
        fault = np.random.choice(["bar_drift_round", "stiff_leg", "squat_cheat", "top_slant"], p=[0.30, 0.25, 0.25, 0.20])

        if fault == "bar_drift_round":
            drift = facing * np.random.uniform(0.42, 0.78) * s2d * w_hinge
            slump = np.random.uniform(0.18, 0.34) * s2d * w_hinge
            for j in (5, 9):
                bad[:, j, 0] += 0.55 * drift
                bad[:, j, 1] += 0.30 * slump
            for j in (6, 7, 10, 11, 21, 22, 23, 24):
                bad[:, j, 0] += drift
            for j in (2, 4, 8, 20):
                bad[:, j, 0] += 0.22 * drift
                bad[:, j, 1] += slump
            bad[:, 3, 0] += 0.35 * drift
            bad[:, 3, 1] += 1.65 * slump
        elif fault == "stiff_leg":
            hip_up = np.random.uniform(0.24, 0.40) * s2d * w_hinge
            kn_back = -facing * np.random.uniform(0.22, 0.38) * s2d * w_hinge
            for j in (0, 12, 16):
                bad[:, j, 1] -= hip_up
            for j in (13, 17):
                bad[:, j, 0] += kn_back
                bad[:, j, 1] -= 0.15 * hip_up
            for j in (2, 3, 4, 8, 20):
                bad[:, j, 1] += 0.38 * hip_up
                bad[:, j, 0] += facing * 0.25 * hip_up
        elif fault == "squat_cheat":
            hip_dn = np.random.uniform(0.28, 0.46) * s2d * w_hinge
            kn_fwd = facing * np.random.uniform(0.24, 0.42) * s2d * w_hinge
            for j in (0, 12, 16):
                bad[:, j, 1] += hip_dn
            for j in (13, 17):
                bad[:, j, 0] += kn_fwd
                bad[:, j, 1] += 0.15 * hip_dn
            for j in (2, 3, 4, 8, 20):
                bad[:, j, 0] -= facing * 0.28 * hip_dn
                bad[:, j, 1] += 0.20 * hip_dn
        else:
            deg = np.random.uniform(18.0, 32.0) * w_mid
            ang = np.radians(-deg) * facing
            c, s_sin = np.cos(ang), np.sin(ang)
            piv = bad[:, 0, :2].copy()
            for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24):
                rx = bad[:, j, 0] - piv[:, 0]
                ry = bad[:, j, 1] - piv[:, 1]
                bad[:, j, 0] = piv[:, 0] + c * rx - s_sin * ry
                bad[:, j, 1] = piv[:, 1] + s_sin * rx + c * ry

        bad[:, :, :2] += np.random.normal(0.0, 0.015 * s2d, bad[:, :, :2].shape).astype(np.float32)
        _enforce_ntu_midline(bad)
        return bad

    elif exercise == "dumbbell_reverse_lunge":
        s2d = max(float(np.percentile(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1), 90)), 0.05)
        w = np.sin(np.linspace(0.0, np.pi, len(bad), dtype=np.float32))
        facing = lunge_facing_sign(bad)
        mid_i = len(bad) // 2
        left_is_front = facing * (bad[mid_i, 14, 0] - bad[mid_i, 18, 0]) >= 0.0
        f_kn, b_kn = (13, 17) if left_is_front else (17, 13)
        b_an = 18 if left_is_front else 14

        fault = np.random.choice(["torso_lean", "shin_drift", "arm_curl", "short_stride"], p=[0.35, 0.25, 0.20, 0.20])
        if fault == "torso_lean":
            deg = np.random.uniform(28.0, 46.0) * w
            ang = np.radians(deg) * facing
            c, s_sin = np.cos(ang), np.sin(ang)
            piv = bad[:, 0, :2].copy()
            for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24):
                rx = bad[:, j, 0] - piv[:, 0]
                ry = bad[:, j, 1] - piv[:, 1]
                bad[:, j, 0] = piv[:, 0] + c * rx - s_sin * ry
                bad[:, j, 1] = piv[:, 1] + s_sin * rx + c * ry
        elif fault == "shin_drift":
            drift = facing * np.random.uniform(0.45, 0.72) * s2d * w
            bad[:, f_kn, 0] += drift
            bad[:, f_kn, 1] += 0.16 * abs(drift)
            for j in (0, 12, 16):
                bad[:, j, 0] += 0.22 * drift
            for j in (2, 3, 4, 8, 20):
                bad[:, j, 0] += 0.38 * drift
                bad[:, j, 1] += 0.16 * abs(drift)
            for j in (5, 6, 7, 9, 10, 11, 21, 22, 23, 24):
                bad[:, j, 0] += 0.30 * drift
        elif fault == "arm_curl":
            up = np.random.uniform(0.45, 0.80) * s2d * w
            fwd = facing * np.random.uniform(0.25, 0.50) * s2d * w
            for j in (5, 9):
                bad[:, j, 0] += 0.35 * fwd
                bad[:, j, 1] -= 0.20 * up
            for j in (6, 7, 10, 11, 21, 22, 23, 24):
                bad[:, j, 0] += fwd
                bad[:, j, 1] -= up
        else:
            pull = facing * np.random.uniform(0.38, 0.65) * s2d * w
            bad[:, b_kn, 0] += pull
            bad[:, b_an, 0] += pull * 0.90
            deg = np.random.uniform(18.0, 30.0) * w
            ang = np.radians(deg) * facing
            c, s_sin = np.cos(ang), np.sin(ang)
            piv = bad[:, 0, :2].copy()
            for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24):
                rx = bad[:, j, 0] - piv[:, 0]
                ry = bad[:, j, 1] - piv[:, 1]
                bad[:, j, 0] = piv[:, 0] + c * rx - s_sin * ry
                bad[:, j, 1] = piv[:, 1] + s_sin * rx + c * ry

        bad[:, :, :2] += np.random.normal(0.0, 0.015 * s2d, bad[:, :, :2].shape).astype(np.float32)
        _enforce_ntu_midline(bad)
        return bad

    elif exercise == "burpees":
        n = len(bad)
        s2d = max(float(np.percentile(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1), 90)), 0.05)
        facing = burpees_facing_sign(bad)

        sh = bad[:, 2, :2]
        an = 0.5 * (bad[:, 14, :2] + bad[:, 18, :2])
        vd = np.abs(an[:, 1] - sh[:, 1])
        hs = np.abs(an[:, 0] - sh[:, 0])
        raw_w = np.clip((hs / np.maximum(vd, 1e-4) - 0.65) / 0.60, 0.0, 1.0).astype(np.float32)
        if float(raw_w.max()) < 0.2:
            raw_w = np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))

        fault = np.random.choice(["plank_sag", "plank_pike", "no_pushup_slump"], p=[0.45, 0.25, 0.30])
        if fault == "plank_sag":
            sag = np.random.uniform(0.42, 0.72) * s2d * raw_w
            for j in (0, 12, 16):
                bad[:, j, 1] += sag
            for j in (13, 17):
                bad[:, j, 1] += 0.55 * sag
            bad[:, 3, 1] -= 0.18 * sag
        elif fault == "plank_pike":
            pike = np.random.uniform(0.45, 0.78) * s2d * raw_w
            for j in (0, 12, 16):
                bad[:, j, 1] -= pike
                bad[:, j, 0] += facing * 0.20 * pike
            for j in (13, 17):
                bad[:, j, 1] -= 0.45 * pike
        else:
            high = np.random.uniform(0.35, 0.60) * s2d * raw_w
            for j in (2, 3, 4, 8, 20):
                bad[:, j, 1] -= high
            for j in (5, 9):
                bad[:, j, 1] -= 0.45 * high
                bad[:, j, 0] += facing * 0.22 * high
            w_stand = (1.0 - raw_w) * np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
            slump = np.random.uniform(0.30, 0.50) * s2d * w_stand
            for j in (2, 3, 4, 8, 20):
                bad[:, j, 0] += facing * slump
                bad[:, j, 1] += 0.45 * slump

        bad[:, :, :2] += np.random.normal(0.0, 0.015 * s2d, bad[:, :, :2].shape).astype(np.float32)
        _enforce_ntu_midline(bad)
        return bad

    elif exercise == "mule_kick":
        n = len(bad)
        s2d = max(float(np.percentile(np.linalg.norm(bad[:, 2, :2] - bad[:, 0, :2], axis=1), 90)), 0.05)
        facing = mule_kick_facing_sign(bad)

        an_y = 0.5 * (bad[:, 14, 1] + bad[:, 18, 1])
        fl_y, pk_y = float(np.percentile(an_y, 90)), float(np.percentile(an_y, 10))
        w = (
            np.clip((fl_y - an_y) / (fl_y - pk_y), 0.0, 1.0).astype(np.float32)
            if (fl_y - pk_y) > 0.04
            else np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32))
        )

        fault = np.random.choice(["one_leg_kick", "low_hip_collapse", "arm_collapse_dive"], p=[0.40, 0.35, 0.25])
        if fault == "one_leg_kick":
            # Single-leg donkey kick: pin one leg on floor, keep hips lower/further back (matches train_bad bad_3/4/5)
            base_f = 0.5 * (bad[0] + bad[-1])
            pin_joints = (13, 14, 15) if np.random.rand() < 0.5 else (17, 18, 19)
            kick_joints = (17, 18, 19) if pin_joints[0] == 13 else (13, 14, 15)
            for j in pin_joints:
                bad[:, j, :2] = base_f[j, :2] + np.random.normal(0.0, 0.01 * s2d, (n, 2)).astype(np.float32)
            for j in (0, 12, 16):
                bad[:, j, :2] = bad[:, j, :2] + 0.55 * (base_f[j, :2] - bad[:, j, :2]) * w[:, None]
                bad[:, j, 1] += 0.18 * s2d * w
            bad[:, kick_joints[1], 1] -= 0.15 * s2d * w
        elif fault == "low_hip_collapse":
            # Failed lift + severe lumbar/hip sag toward floor (hips drop below shoulders, ankles barely hop)
            base_f = 0.5 * (bad[0] + bad[-1])
            tiny_amp = float(np.random.uniform(0.04, 0.16))
            for j in (0, 12, 13, 14, 15, 16, 17, 18, 19):
                bad[:, j, :2] = base_f[j, :2] + (bad[:, j, :2] - base_f[j, :2]) * tiny_amp
            sag = np.random.uniform(0.55, 0.90) * s2d * (0.50 + 0.50 * w)
            for j in (0, 12, 16):
                bad[:, j, 1] += sag
            for j in (13, 17):
                bad[:, j, 1] += 0.35 * sag
        else:
            # Severe support-arm collapse / dive onto elbows (shoulders plunge down near wrist/floor height)
            wr_y = 0.5 * (bad[:, 6, 1] + bad[:, 10, 1])
            arm_h = np.maximum(wr_y - bad[:, 2, 1], 0.5 * s2d)
            drop = np.random.uniform(0.62, 0.88) * arm_h * (0.30 + 0.70 * w)
            el_back = -facing * np.random.uniform(0.32, 0.55) * s2d * (0.30 + 0.70 * w)
            for j in (2, 4, 8, 20):
                bad[:, j, 1] += drop
            bad[:, 3, 1] += 1.15 * drop
            for j in (5, 9):
                bad[:, j, 0] += el_back
                bad[:, j, 1] += 0.75 * drop

        bad[:, :, :2] += np.random.normal(0.0, 0.015 * s2d, bad[:, :, :2].shape).astype(np.float32)
        _enforce_ntu_midline(bad)
        return bad

    raise ValueError(f"Unsupported exercise for synthetic bad form: {exercise}")


# ==========================================
# 4. EXTRACTION, AUGMENTATION & NORMALIZATION PIPELINE
# ==========================================
GOOD_2D_AUGMENTERS = {
    "barbell_row": lambda seq: augment_barbell_row_2d(seq, target_torso_range=(22.0, 68.0)),
    "pushup": augment_pushup_2d,
    "dumbbell_biceps_curls": augment_standing_curl_2d,
    "dumbbell_hammer_curls": augment_standing_curl_2d,
    "deadlift": augment_deadlift_2d,
    "dumbbell_reverse_lunge": augment_lunge_2d,
    "burpees": augment_burpees_2d,
    "mule_kick": augment_mule_kick_2d,
    "dumbbell_overhead_shoulder_press": augment_ohp_2d,
    "side_lateral_raise": augment_lateral_raise_2d,
    "band_pull_apart": augment_band_pull_apart_2d,
    "overhead_trap_raises": augment_trap_raise_2d,
}

EXERCISE_NORMALIZERS = {
    "dumbbell_biceps_curls": normalize_standing_sagittal,
    "dumbbell_hammer_curls": normalize_standing_sagittal,
    "deadlift": normalize_deadlift_sagittal,
    "dumbbell_reverse_lunge": normalize_lunge_sagittal,
    "burpees": normalize_burpees_sagittal,
    "mule_kick": normalize_mule_kick_sagittal,
    "barbell_row": lambda seq: normalize_barbell_row_sagittal(apply_joint_mask(seq, "barbell_row")),
    "pushup": lambda seq: normalize_barbell_row_sagittal(apply_joint_mask(seq, "pushup")),
    "dumbbell_overhead_shoulder_press": normalize_front_upper_2d,
    "side_lateral_raise": normalize_front_upper_2d,
    "band_pull_apart": normalize_front_upper_2d,
    "overhead_trap_raises": normalize_trap_raise_sagittal,
}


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

        if exercise in SIDE_VIEW_2D_EXERCISES:
            arr_chk = np.array(motion_data, dtype=np.float32)
            tl_chk = np.maximum(np.hypot(arr_chk[:, 2, 0] - arr_chk[:, 0, 0], arr_chk[:, 2, 1] - arr_chk[:, 0, 1]), 0.20)
            if float(np.mean(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]) / tl_chk)) > 0.65:
                continue
            # Keep only side-view pushup clips with visible upper-body sag (>+0.42) or pike (<-0.04)
            if exercise == "pushup" and folder == "train_bad":
                hy_mean = float(np.mean((arr_chk[:, 0, 1] - arr_chk[:, 2, 1]) / tl_chk))
                if -0.04 <= hy_mean <= 0.42:
                    continue
            elif exercise == "overhead_trap_raises" and folder == "train_bad":
                ra_m = 0.5 * (_ang2d(arr_chk[:, 12, :2], arr_chk[:, 4, :2], arr_chk[:, 5, :2]) + _ang2d(arr_chk[:, 16, :2], arr_chk[:, 8, :2], arr_chk[:, 9, :2]))
                el_m = 0.5 * (_ang2d(arr_chk[:, 4, :2], arr_chk[:, 5, :2], arr_chk[:, 6, :2]) + _ang2d(arr_chk[:, 8, :2], arr_chk[:, 9, :2], arr_chk[:, 10, :2]))
                tilt = np.degrees(np.arctan2(arr_chk[:, 2, 0] - arr_chk[:, 0, 0], np.maximum(np.abs(arr_chk[:, 2, 1] - arr_chk[:, 0, 1]), 0.10)))
                spine_d = float(np.max(np.abs(tilt - tilt[0])))
                if float(el_m.min()) >= 105.0 and spine_d <= 16.0 and float(ra_m.max()) >= 130.0:
                    continue
        elif exercise in FRONT_VIEW_2D_EXERCISES:
            arr_chk = np.array(motion_data, dtype=np.float32)
            th_chk = np.maximum(np.abs(0.5 * (arr_chk[:, 4, 1] + arr_chk[:, 8, 1]) - 0.5 * (arr_chk[:, 12, 1] + arr_chk[:, 16, 1])), 0.15)
            if float(np.mean(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]) / th_chk)) < 0.32:
                continue
            if exercise == "dumbbell_overhead_shoulder_press" and folder == "train_bad":
                sh_s = np.maximum(np.abs(arr_chk[:, 4, 0] - arr_chk[:, 8, 0]), 0.05)
                wr_ymin = float(np.percentile(0.5 * (arr_chk[:, 6, 1] + arr_chk[:, 10, 1]) - arr_chk[:, 2, 1], 10) / np.percentile(th_chk, 90))
                asym_mx = float(np.max(np.abs(arr_chk[:, 6, 1] - arr_chk[:, 10, 1]) / th_chk))
                el_sp_m = float(np.mean(np.abs(arr_chk[:, 5, 0] - arr_chk[:, 9, 0]) / sh_s))
                lat_mx = float(np.max(np.abs(arr_chk[:, 2, 0] - arr_chk[:, 0, 0]) / th_chk))
                if wr_ymin <= -0.68 and asym_mx <= 0.32 and el_sp_m <= 2.25 and lat_mx <= 0.25:
                    continue
            elif exercise == "side_lateral_raise" and folder == "train_bad":
                la, ra = _ang2d(arr_chk[:, 12, :2], arr_chk[:, 4, :2], arr_chk[:, 5, :2]), _ang2d(arr_chk[:, 16, :2], arr_chk[:, 8, :2], arr_chk[:, 9, :2])
                le, re = _ang2d(arr_chk[:, 4, :2], arr_chk[:, 5, :2], arr_chk[:, 6, :2]), _ang2d(arr_chk[:, 8, :2], arr_chk[:, 9, :2], arr_chk[:, 10, :2])
                abd_mx = float(np.maximum(la, ra).max())
                el_mn = float(np.minimum(le, re).min())
                asym_d = float(np.abs(la - ra).max())
                lat_mx = float(np.max(np.abs(arr_chk[:, 2, 0] - arr_chk[:, 0, 0]) / th_chk))
                wr_hike = float(np.maximum(arr_chk[:, 5, 1] - arr_chk[:, 6, 1], arr_chk[:, 9, 1] - arr_chk[:, 10, 1]).max() / np.percentile(th_chk, 90))
                if abd_mx <= 122.0 and el_mn >= 120.0 and asym_d <= 26.0 and lat_mx <= 0.24 and wr_hike <= 0.32:
                    continue
            elif exercise == "band_pull_apart" and folder == "train_bad":
                hdev_mx = float(np.max(np.abs(0.5 * (arr_chk[:, 6, 1] + arr_chk[:, 10, 1]) - arr_chk[:, 2, 1]) / th_chk))
                tilt_mx = float(np.max(np.abs(arr_chk[:, 6, 1] - arr_chk[:, 10, 1]) / th_chk))
                if hdev_mx <= 0.40 and tilt_mx <= 0.32:
                    continue

        rep_pairs = (
            rep_boundaries
            if isinstance(rep_boundaries[0], list)
            else [[rep_boundaries[i], rep_boundaries[i + 1]] for i in range(len(rep_boundaries) - 1)]
        )
        max_chunk = MAX_CHUNK_OVERRIDES.get(exercise, 220)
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
        print(f"[{exercise.upper()}] Skipped: not in the 12 active Fit3D exercises.")
        return

    good_folder = "fit3d_good_mp"  # MediaPipe NTU-25 good reps extracted from train_fit3d/ videos
    bad_folder = "train_bad"       # MediaPipe NTU-25 bad reps extracted from raw_bad_videos/

    dataset_x = []
    dataset_y = []

    # 1. Load real bad form first (4x per rep without exact-duplicate sagittal mirrors or Z no-ops)
    bad_reps_raw = _load_rep_chunks(bad_folder, exercise)
    real_bad_count = 0
    for sampled_bad in bad_reps_raw:
        if exercise in FRONT_VIEW_2D_EXERCISES:
            variants = (
                sampled_bad,
                jitter_2d_sequence(sampled_bad),
                mirror_sequence_x(sampled_bad),
                jitter_2d_sequence(mirror_sequence_x(sampled_bad)),
            )
        else:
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

    # 2. Load MediaPipe-extracted Fit3D good form
    good_reps_raw = _load_rep_chunks(good_folder, exercise)
    if not good_reps_raw:
        print(f"[{exercise.upper()}] Warning: No Good Form reps found in '{good_folder}'. Run extract_fit3d_good_videos.py first.")
        return

    good_reps_list = []
    aug_fn = GOOD_2D_AUGMENTERS[exercise]
    for sampled_good in good_reps_raw:
        for _ in range(6):
            item = aug_fn(sampled_good)
            dataset_x.append(item)
            dataset_y.append(1)
            good_reps_list.append(item)

    total_good_count = len(good_reps_list)

    # 3. Balance classes 50/50 (uses real bad reps first, fills any deficit with valid NTU-25 synthetic bad reps)
    deficit = total_good_count - real_bad_count
    if deficit > 0:
        print(f"[{exercise.upper()}] Real Bad={real_bad_count}, Good={total_good_count} -> Adding {deficit} synthetic bad reps...")
        for i in range(deficit):
            base_good = good_reps_list[i % len(good_reps_list)]
            dataset_x.append(generate_synthetic_bad_form(base_good, exercise))
            dataset_y.append(0)
    elif deficit < 0:
        good_deficit = abs(deficit)
        print(f"[{exercise.upper()}] Upsampling Good Form by {good_deficit} for 50/50 balance...")
        for i in range(good_deficit):
            base_good = good_reps_list[i % len(good_reps_list)]
            dataset_x.append(jitter_2d_sequence(base_good))
            dataset_y.append(1)
            total_good_count += 1

    # 4. Apply NTU-25 mask, normalize, and save
    os.makedirs("dataset", exist_ok=True)
    out_x = f"dataset/train_{exercise}_X.npy"
    out_y = f"dataset/train_{exercise}_y.npy"

    norm_fn = EXERCISE_NORMALIZERS[exercise]
    processed_x = [norm_fn(seq) for seq in dataset_x]
    np.save(out_x, np.array(processed_x, dtype=np.float32))
    np.save(out_y, np.array(dataset_y, dtype=np.int64))

    final_bad = len(dataset_y) - total_good_count
    print(f"Saved {out_x}: {total_good_count} Good | {final_bad} Bad (Real Bad: {real_bad_count}, Total: {len(dataset_y)})")


if __name__ == "__main__":
    exercises = sys.argv[1:] if len(sys.argv) > 1 else ALL_EXERCISES
    for ex in exercises:
        extract_and_augment(ex)
