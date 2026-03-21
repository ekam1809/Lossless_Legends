"""
Garment warp: perspective (fast, real-time) or TPS (smoother, slow on CPU).

Garment content bbox is mapped to body quad. Quad order matches camera view
(MediaPipe left = person's left = right side of image): [right_shoulder, left_shoulder,
left_hip, right_hip] so garment left->screen left. Quad is scaled and hips extended
via config (TORSO_SCALE, TORSO_EXTEND).

When USE_NECK_ALIGNED_WARP and a neck opening is detected in the garment alpha,
a 5-point homography maps (left opening, right opening, notch, hem corners) to
(body shoulders, neck target, hips). With USE_EXTENDED_GARMENT_BODY_POINTS, two
torso side samples add 7-point (neck) or 6-point (bbox) least-squares fits.
GPU path uses the same matrix via get_perspective_matrix.
"""
import numpy as np

from garment.content_bbox import content_bbox

# MediaPipe Pose landmark indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24

def _get_torso_extend():
    try:
        from config import TORSO_EXTEND
        return float(TORSO_EXTEND)
    except ImportError:
        return 0.12


def _get_torso_scale():
    try:
        from config import TORSO_SCALE
        return float(TORSO_SCALE)
    except ImportError:
        return 1.08


def _get_neck_up_ratio():
    try:
        from config import NECK_UP_RATIO
        return float(NECK_UP_RATIO)
    except ImportError:
        return 0.35


def _neck_point(ls, rs, scale=None):
    """Neck as midpoint of shoulders shifted up (no explicit neck landmark in MediaPipe)."""
    ls = (float(ls[0]), float(ls[1]))
    rs = (float(rs[0]), float(rs[1]))
    mid_x = (ls[0] + rs[0]) * 0.5
    mid_y = (ls[1] + rs[1]) * 0.5
    width = max(1, abs(rs[0] - ls[0]))
    up = width * _get_neck_up_ratio()
    neck = (mid_x, mid_y - up)
    if scale is not None and scale != 1.0:
        # scale around torso center would need full quad; simple scale from midpoint
        cx, cy = mid_x, mid_y
        neck = (cx + (neck[0] - cx) * scale, cy + (neck[1] - cy) * scale)
    return neck


def _torso_quad(ls, rs, lh, rh, extend=None, scale=None):
    """
    Build body quad for warp. MediaPipe left/right are from person's view, so in the
    image left_shoulder is often rightmost. We order dst as [rs, ls, lh, rh] so
    garment TL->right shoulder (image left), TR->left shoulder (image right).
    """
    if extend is None:
        extend = _get_torso_extend()
    if scale is None:
        scale = _get_torso_scale()
    ls = (float(ls[0]), float(ls[1]))
    rs = (float(rs[0]), float(rs[1]))
    lh = (float(lh[0]), float(lh[1]))
    rh = (float(rh[0]), float(rh[1]))
    width = max(1, abs(rs[0] - ls[0]))
    dy = width * extend
    lh = (lh[0], lh[1] + dy)
    rh = (rh[0], rh[1] + dy)
    # Order for camera view: right shoulder, left shoulder, left hip, right hip
    # so garment TL->rs, TR->ls, BR->lh, BL->rh (matches image left/right)
    quad = np.array([rs, ls, lh, rh], dtype=np.float32)
    if scale != 1.0:
        cx = quad[:, 0].mean()
        cy = quad[:, 1].mean()
        quad[:, 0] = cx + (quad[:, 0] - cx) * scale
        quad[:, 1] = cy + (quad[:, 1] - cy) * scale
    return quad


def _get_collar_lift():
    try:
        from config import COLLAR_LIFT
        return float(COLLAR_LIFT)
    except ImportError:
        return 0.25


def _get_use_neck_aligned_warp():
    try:
        from config import USE_NECK_ALIGNED_WARP
        return bool(USE_NECK_ALIGNED_WARP)
    except ImportError:
        return True


def _get_use_extended_correspondences():
    try:
        from config import USE_EXTENDED_GARMENT_BODY_POINTS
        return bool(USE_EXTENDED_GARMENT_BODY_POINTS)
    except ImportError:
        return True


def _body_torso_side_targets(rs, ls, lh, rh):
    """Image-right torso seam (rs–rh) and image-left (ls–lh), for side garment samples."""
    rs = (float(rs[0]), float(rs[1]))
    ls = (float(ls[0]), float(ls[1]))
    lh = (float(lh[0]), float(lh[1]))
    rh = (float(rh[0]), float(rh[1]))
    tr = (0.52 * rs[0] + 0.48 * rh[0], 0.48 * rs[1] + 0.52 * rh[1])
    tl = (0.52 * ls[0] + 0.48 * lh[0], 0.48 * ls[1] + 0.52 * lh[1])
    return np.array([tr, tl], dtype=np.float32)


def _homography_from_pairs(pts_src: np.ndarray, pts_dst: np.ndarray):
    import cv2

    if pts_src.shape[0] < 4 or pts_dst.shape[0] < 4:
        return None
    M, _ = cv2.findHomography(pts_src.astype(np.float32), pts_dst.astype(np.float32), method=0)
    if M is None or not np.all(np.isfinite(M)):
        return None
    return M.astype(np.float32)


def _homography_sane(m: np.ndarray, shirt, frame_w: int, frame_h: int) -> bool:
    """Reject degenerate fits (tiny/huge/off-screen warps) from over-determined homographies."""
    if m is None or not np.all(np.isfinite(m)):
        return False
    x0, y0, x1, y1 = content_bbox(shirt)
    corners = np.array(
        [[x0, y0, 1.0], [x1, y0, 1.0], [x1, y1, 1.0], [x0, y1, 1.0]],
        dtype=np.float64,
    ).T
    dst = m.astype(np.float64) @ corners
    w = dst[2, :]
    if np.any(np.abs(w) < 1e-8):
        return False
    xs = dst[0, :] / w
    ys = dst[1, :] / w
    bw = float(np.max(xs) - np.min(xs))
    bh = float(np.max(ys) - np.min(ys))
    area = max(bw * bh, 1.0)
    fa = float(max(frame_w * frame_h, 1))
    if area < 0.028 * fa:
        return False
    if area > 3.5 * fa:
        return False
    cx, cy = float(xs.mean()), float(ys.mean())
    if cx < -0.45 * frame_w or cx > 1.45 * frame_w:
        return False
    if cy < -0.45 * frame_h or cy > 1.45 * frame_h:
        return False
    return True


def _best_homography_with_fallback(shirt, ls, rs, lh, rh, landmarks, frame_w: int, frame_h: int):
    """
    Try richer fits first; fall back to stable 4-point if the warp would be tiny or off-screen.
    """
    ext = _get_use_extended_correspondences()
    if _get_use_neck_aligned_warp():
        try:
            from garment.neck_geometry import get_neck_model

            nm = get_neck_model(shirt)
            if nm.ok:
                if ext:
                    M = _homography_seven_point_neck(shirt, ls, rs, lh, rh, nm)
                    if M is not None and _homography_sane(M, shirt, frame_w, frame_h):
                        return M
                M = _homography_five_point_neck(shirt, ls, rs, lh, rh, nm)
                if M is not None and _homography_sane(M, shirt, frame_w, frame_h):
                    return M
        except Exception:
            pass
    if ext:
        M = _homography_six_point_bbox(shirt, ls, rs, lh, rh)
        if M is not None and _homography_sane(M, shirt, frame_w, frame_h):
            return M
    return _homography_four_point_legacy(shirt, ls, rs, lh, rh)


def _homography_four_point_legacy(shirt, ls, rs, lh, rh):
    """Rectangle content bbox → torso quad with collar lift (original behavior)."""
    import cv2

    x_min, y_min, x_max, y_max = content_bbox(shirt)
    pts_src = np.array(
        [
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max],
        ],
        dtype=np.float32,
    )
    pts_dst = _torso_quad(ls, rs, lh, rh)
    neck = _neck_point(ls, rs)
    lift = _get_collar_lift()
    pts_dst = pts_dst.copy()
    pts_dst[0] = pts_dst[0] + (np.array(neck) - pts_dst[0]) * lift
    pts_dst[1] = pts_dst[1] + (np.array(neck) - pts_dst[1]) * lift
    return cv2.getPerspectiveTransform(pts_src, pts_dst)


def _homography_five_point_neck(shirt, ls, rs, lh, rh, model):
    """
    Map neck opening (L, R, notch) + hem (BL, BR) to (rs, ls, neck, lh, rh).
    No extra collar lift — notch already pins the scoop to the neck target.
    """
    x_min, y_min, x_max, y_max = content_bbox(shirt)
    pts_src = np.array(
        [
            [model.left_xy[0], model.left_xy[1]],
            [model.right_xy[0], model.right_xy[1]],
            [model.notch_xy[0], model.notch_xy[1]],
            [float(x_min), float(y_max)],
            [float(x_max), float(y_max)],
        ],
        dtype=np.float32,
    )
    quad = _torso_quad(ls, rs, lh, rh)
    neck = np.array(_neck_point(ls, rs), dtype=np.float32)
    pts_dst = np.array(
        [quad[0], quad[1], neck, quad[2], quad[3]],
        dtype=np.float32,
    )
    return _homography_from_pairs(pts_src, pts_dst)


def _homography_seven_point_neck(shirt, ls, rs, lh, rh, model):
    """Five neck-aligned points plus torso side samples (tighter hem / side drape fit)."""
    from garment.garment_landmarks import garment_torso_side_points

    x_min, y_min, x_max, y_max = content_bbox(shirt)
    sides = garment_torso_side_points(shirt)
    if sides is None:
        return None
    (sx0, sy0), (sx1, sy1) = sides
    pts_src = np.array(
        [
            [model.left_xy[0], model.left_xy[1]],
            [model.right_xy[0], model.right_xy[1]],
            [model.notch_xy[0], model.notch_xy[1]],
            [float(x_min), float(y_max)],
            [float(x_max), float(y_max)],
            [sx0, sy0],
            [sx1, sy1],
        ],
        dtype=np.float32,
    )
    quad = _torso_quad(ls, rs, lh, rh)
    neck = np.array(_neck_point(ls, rs), dtype=np.float32)
    tr_tl = _body_torso_side_targets(rs, ls, lh, rh)
    pts_dst = np.array(
        [
            quad[0],
            quad[1],
            neck,
            quad[2],
            quad[3],
            tr_tl[0],
            tr_tl[1],
        ],
        dtype=np.float32,
    )
    return _homography_from_pairs(pts_src, pts_dst)


def _homography_six_point_bbox(shirt, ls, rs, lh, rh):
    """Legacy bbox corners + torso side samples (no neck opening)."""
    from garment.garment_landmarks import garment_torso_side_points

    x_min, y_min, x_max, y_max = content_bbox(shirt)
    sides = garment_torso_side_points(shirt)
    if sides is None:
        return None
    (sx0, sy0), (sx1, sy1) = sides
    pts_src = np.array(
        [
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max],
            [sx0, sy0],
            [sx1, sy1],
        ],
        dtype=np.float32,
    )
    pts_dst = _torso_quad(ls, rs, lh, rh)
    neck = _neck_point(ls, rs)
    lift = _get_collar_lift()
    pts_dst = pts_dst.copy()
    pts_dst[0] = pts_dst[0] + (np.array(neck) - pts_dst[0]) * lift
    pts_dst[1] = pts_dst[1] + (np.array(neck) - pts_dst[1]) * lift
    tr_tl = _body_torso_side_targets(rs, ls, lh, rh)
    pts_dst = np.vstack([pts_dst.astype(np.float32), tr_tl])
    return _homography_from_pairs(pts_src, pts_dst)


def perspective_homography_matrix(shirt, ls, rs, lh, rh, landmarks=None, frame_wh=None):
    """
    3x3 float32 matrix M used by cv2.warpPerspective: for each destination pixel (x, y),
    samples source at the mapped location (OpenCV convention).
    frame_wh: (width, height) for sanity checks; if None, legacy path without bbox validation.
    """
    if frame_wh is not None:
        fw, fh = int(frame_wh[0]), int(frame_wh[1])
        return _best_homography_with_fallback(shirt, ls, rs, lh, rh, landmarks, fw, fh)
    ext = _get_use_extended_correspondences()
    if _get_use_neck_aligned_warp():
        try:
            from garment.neck_geometry import get_neck_model

            nm = get_neck_model(shirt)
            if nm.ok:
                if ext:
                    M = _homography_seven_point_neck(shirt, ls, rs, lh, rh, nm)
                    if M is not None:
                        return M
                M = _homography_five_point_neck(shirt, ls, rs, lh, rh, nm)
                if M is not None:
                    return M
        except Exception:
            pass
    if ext:
        M = _homography_six_point_bbox(shirt, ls, rs, lh, rh)
        if M is not None:
            return M
    return _homography_four_point_legacy(shirt, ls, rs, lh, rh)


def get_perspective_matrix(frame, shirt, landmarks, homography_smoother=None):
    """Same homography as perspective warp; None if pose is insufficient."""
    if len(landmarks) < 25:
        return None
    ls = landmarks[LEFT_SHOULDER]
    rs = landmarks[RIGHT_SHOULDER]
    lh = landmarks[LEFT_HIP]
    rh = landmarks[RIGHT_HIP]
    fh, fw = frame.shape[:2]
    m = perspective_homography_matrix(shirt, ls, rs, lh, rh, landmarks, frame_wh=(fw, fh))
    if homography_smoother is not None:
        m = homography_smoother.smooth(m)
    return m


def _warp_perspective(frame, shirt, ls, rs, lh, rh, landmarks=None, homography_smoother=None):
    """Fast 4-point perspective warp: map garment content bbox onto body quad. Shoulders lifted toward neck to reduce collar gap."""
    import cv2

    fh, fw = frame.shape[:2]
    M = perspective_homography_matrix(shirt, ls, rs, lh, rh, landmarks, frame_wh=(fw, fh))
    if homography_smoother is not None:
        M = homography_smoother.smooth(M)
    warped = cv2.warpPerspective(
        shirt,
        M,
        (frame.shape[1], frame.shape[0]),
        borderMode=cv2.BORDER_TRANSPARENT,
    )
    return warped


def _warp_tps(frame, shirt, ls, rs, lh, rh):
    """Thin-Plate Spline warp with 5 points: collar → neck, corners → shoulders/hips (smoother, slow)."""
    import skimage.transform as skt
    scale = _get_torso_scale()
    x_min, y_min, x_max, y_max = content_bbox(shirt)
    mid_x = (x_min + x_max) * 0.5
    # 5 source points: collar (top-center), then TL, TR, BR, BL (same order as body)
    pts_src = np.array(
        [
            [y_min, mid_x],
            [y_min, x_min],
            [y_min, x_max],
            [y_max, x_max],
            [y_max, x_min],
        ],
        dtype=np.float64,
    )
    neck = _neck_point(ls, rs, scale=scale)
    pts_dst_quad = _torso_quad(ls, rs, lh, rh)
    # 5 dest points: neck, then rs, ls, lh, rh (row,col = y,x)
    pts_dst = np.array(
        [
            [neck[1], neck[0]],
            [pts_dst_quad[0][1], pts_dst_quad[0][0]],
            [pts_dst_quad[1][1], pts_dst_quad[1][0]],
            [pts_dst_quad[2][1], pts_dst_quad[2][0]],
            [pts_dst_quad[3][1], pts_dst_quad[3][0]],
        ],
        dtype=np.float64,
    )
    tps = skt.ThinPlateSplineTransform.from_estimate(pts_dst, pts_src)
    fh, fw = frame.shape[:2]
    output_shape = (fh, fw)

    def warp_channel(ch):
        w = skt.warp(
            ch, tps,
            output_shape=output_shape,
            order=1,
            mode="constant",
            cval=0,
            preserve_range=True,
        )
        return np.clip(w, 0, 255).astype(np.uint8)

    if shirt.ndim == 3 and shirt.shape[2] == 4:
        warped = np.stack(
            [warp_channel(shirt[:, :, k]) for k in range(4)],
            axis=2,
        )
    elif shirt.ndim == 3:
        warped = np.stack(
            [warp_channel(shirt[:, :, k]) for k in range(shirt.shape[2])],
            axis=2,
        )
    else:
        warped = warp_channel(shirt)
        if warped.ndim == 2:
            warped = warped[:, :, np.newaxis]
    return warped


def warp_shirt(frame, shirt, landmarks, homography_smoother=None):
    if len(landmarks) < 25:
        return frame

    ls = landmarks[LEFT_SHOULDER]
    rs = landmarks[RIGHT_SHOULDER]
    lh = landmarks[LEFT_HIP]
    rh = landmarks[RIGHT_HIP]

    try:
        from config import USE_TPS_WARP
    except ImportError:
        USE_TPS_WARP = False

    if USE_TPS_WARP:
        return _warp_tps(frame, shirt, ls, rs, lh, rh)
    return _warp_perspective(frame, shirt, ls, rs, lh, rh, landmarks, homography_smoother)