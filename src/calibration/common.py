"""
Shared helpers for RealSense <-> UR3e calibration with ArUco markers.

Conventions
  T_a_b   4x4 homogeneous transform that maps points expressed in frame b into frame a
          (equivalently: the pose of frame b in frame a).
  base    the UR base frame, as used by the teach pendant and ur_rtde
          (= frame "base" in the ROS ur_robot_driver, NOT "base_link").
  cam     the RealSense *colour optical* frame (x right, y down, z forward).
"""
import json
import os
from datetime import date
import numpy as np
import cv2

# ----------------------------------------------------------------------------
# Configuration: edit to match your markers
# ----------------------------------------------------------------------------
ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_LENGTH = 0.0971  # metres. MEASURE the printed black square with calipers!
# Anchor tags (calib_anchors.py): the alignment cross sits diagonally outside corner 0, at
# (-(0.5 + a) L, +(0.5 + a) L) in the marker frame. Printed by generate_markers.py --anchors.
ANCHOR_OFFSET = 0.3781

# ROS frame conventions
# ur_description: base_link -> base is a 180 deg rotation about z (ur_rtde / pendant use "base")
T_BASELINK_BASE = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])
# realsense2_camera: camera_link (x fwd, y left, z up) coincides with the depth frame;
# camera_depth_optical_frame is rotated rpy(-pi/2, 0, -pi/2) from it.
T_LINK_DEPTHOPT = np.array([[0, 0, 1.0, 0], [-1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, 0, 1.0]])


# ----------------------------------------------------------------------------
# Rigid-transform helpers
# ----------------------------------------------------------------------------
def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def ur_pose_to_T(pose):
    """UR pose [x, y, z, rx, ry, rz] (metres, axis-angle rotation vector) -> 4x4."""
    R, _ = cv2.Rodrigues(np.asarray(pose[3:], dtype=np.float64))
    return make_T(R, pose[:3])


def T_to_ur_pose(T):
    rvec, _ = cv2.Rodrigues(np.ascontiguousarray(T[:3, :3]))
    return [float(v) for v in T[:3, 3]] + [float(v) for v in rvec.ravel()]


def project_to_SO3(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def average_T(Ts):
    """Mean of nearby rigid transforms (chordal mean for the rotation)."""
    R = project_to_SO3(sum(T[:3, :3] for T in Ts))
    t = np.mean([T[:3, 3] for T in Ts], axis=0)
    return make_T(R, t)


def rot_angle_deg(R1, R2):
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def rot_to_quat(R):
    """3x3 rotation -> unit quaternion (x, y, z, w)."""
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w, x = 0.25 * s, (R[2, 1] - R[1, 2]) / s
        y, z = (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w, x = (R[2, 1] - R[1, 2]) / s, 0.25 * s
        y, z = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w, x = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s
        y, z = 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w, x = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s
        y, z = (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def rot_to_rpy(R):
    """3x3 rotation -> (roll, pitch, yaw) with R = Rz(yaw) Ry(pitch) Rx(roll), the convention of
    tf2 setRPY and of static_transform_publisher's --roll/--pitch/--yaw."""
    cp = float(np.hypot(R[0, 0], R[1, 0]))
    pitch = float(np.arctan2(-R[2, 0], cp))
    if cp > 1e-9:
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    else:  # pitch = +-90 deg: only yaw -/+ roll is defined; put it all in yaw
        roll = 0.0
        yaw = float(np.arctan2(-R[0, 1], R[1, 1]))
    return roll, pitch, yaw


def rpy_to_rot(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch),
                              np.cos(yaw), np.sin(yaw))
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


# ----------------------------------------------------------------------------
# ArUco detection (OpenCV >= 4.7 API)
# ----------------------------------------------------------------------------
def make_detector(dict_id=ARUCO_DICT):
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, params)


def marker_corners_3d(length=MARKER_LENGTH):
    """Corner coordinates in the marker frame, in OpenCV's detection order
    (0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left; x right, y up, z out of paper)."""
    h = length / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)


def detect(img, detector, K, dist, length=MARKER_LENGTH):
    """Returns {id: {"px": 4x2 corner pixels, "T": T_cam_marker}}."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    out = {}
    if ids is None:
        return out
    obj = marker_corners_3d(length)
    for c, i in zip(corners, ids.ravel()):
        px = c.reshape(4, 2).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, px, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            R, _ = cv2.Rodrigues(rvec)
            out[int(i)] = {"px": px, "T": make_T(R, tvec)}
    return out


def draw(img, dets, K, dist, length=MARKER_LENGTH, corner=0):
    """Outline, axes, id label, corner numbers; the red dot marks corner `corner`."""
    vis = img.copy()
    for i, d in dets.items():
        px = d["px"]
        cv2.polylines(vis, [px.astype(np.int32)], True, (0, 255, 0), 2)
        rvec, _ = cv2.Rodrigues(np.ascontiguousarray(d["T"][:3, :3]))
        cv2.drawFrameAxes(vis, K, dist, rvec, d["T"][:3, 3], length * 0.5, 2)
        for k in range(4):  # corner numbers: 0 = arrow corner on the sheet, then clockwise
            ck = tuple(int(v) for v in px[k])
            cv2.putText(vis, str(k), (ck[0] + 4, ck[1] + 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 0, 255), 1)
        c = tuple(int(v) for v in px[corner])
        cv2.circle(vis, c, 6, (0, 0, 255), -1)
        cv2.putText(vis, f"id {i}", (c[0] + 8, c[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return vis


def capture_average(cam, detector, n=30, length=MARKER_LENGTH):
    """Detect over n frames (scene must be static) and average per marker."""
    acc = {}
    for _ in range(n):
        for i, d in detect(cam.read(), detector, cam.K, cam.dist, length).items():
            acc.setdefault(i, []).append(d)
    out = {}
    for i, ds in acc.items():
        if len(ds) < max(1, int(0.8 * n)):  # flickering detection -> unreliable
            continue
        out[i] = {"px": np.mean([d["px"] for d in ds], axis=0),
                  "T": average_T([d["T"] for d in ds]), "n": len(ds)}
    return out


# ----------------------------------------------------------------------------
# RealSense colour stream
# ----------------------------------------------------------------------------
class RealSense:
    def __init__(self, width=1280, height=720, fps=30, serial=None):
        import pyrealsense2 as rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)  # only for extrinsics
        prof = self.pipe.start(cfg)
        color_prof = prof.get_stream(rs.stream.color)
        intr = color_prof.as_video_stream_profile().get_intrinsics()
        # Factory colour->depth extrinsics (the same numbers realsense2_camera uses for its TF):
        # p_depth_optical = R p_color_optical + t. librealsense stores R column-major.
        ex = color_prof.get_extrinsics_to(prof.get_stream(rs.stream.depth))
        T_depthopt_coloropt = make_T(np.array(ex.rotation).reshape(3, 3).T, ex.translation)
        self.T_link_optical = T_LINK_DEPTHOPT @ T_depthopt_coloropt  # camera_link -> colour optical
        # Factory intrinsics of the colour sensor (D4xx colour coefficients are OpenCV-compatible).
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
        self.dist = np.array(intr.coeffs, dtype=np.float64)
        print(f"[RealSense] {width}x{height}  fx={intr.fx:.1f} fy={intr.fy:.1f} "
              f"model={intr.model} coeffs={np.round(intr.coeffs, 4).tolist()}")
        for _ in range(30):  # let auto-exposure settle
            self.pipe.wait_for_frames()

    def read(self):
        f = self.pipe.wait_for_frames().get_color_frame()
        return np.asanyarray(f.get_data()).copy()

    def stop(self):
        self.pipe.stop()


# ----------------------------------------------------------------------------
# Solvers
# ----------------------------------------------------------------------------
def kabsch(A, B):
    """Rigid T (4x4) minimising sum ||R a_i + t - b_i||^2, i.e. B ~= T . A."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return make_T(R, cb - R @ ca)


def solve_fixed_camera(points, K, dist):
    """Eye-to-hand from touched corners.
    points: list of {"px": [u, v], "cam_xyz": [...], "base_xyz": [...]}.
    Method A (primary): PnP between robot-touched 3-D points and their pixels.
        Uses all markers jointly and does not depend on the printed marker size.
    Method B (cross-check): Kabsch between per-marker PnP corner positions and touched points.
    """
    Pb = np.array([p["base_xyz"] for p in points], dtype=np.float64)
    Pc = np.array([p["cam_xyz"] for p in points], dtype=np.float64)
    px = np.array([p["px"] for p in points], dtype=np.float64)
    if len(Pb) < 4:
        raise ValueError("Need at least 4 touched points (6+ recommended).")
    sv = np.linalg.svd(Pb - Pb.mean(0), compute_uv=False)
    if sv[1] < 0.05 * sv[0]:
        print("WARNING: touched points are nearly collinear; spread the markers out.")

    ok, rvec, tvec = cv2.solvePnP(Pb, px, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    rvec, tvec = cv2.solvePnPRefineLM(Pb, px, K, dist, rvec, tvec)
    T_base_cam = inv_T(make_T(cv2.Rodrigues(rvec)[0], tvec))
    proj, _ = cv2.projectPoints(Pb, rvec, tvec, K, dist)
    reproj_px = np.linalg.norm(proj.reshape(-1, 2) - px, axis=1)
    # pixel error -> approximate metric error on the table (px * depth / focal length)
    depth = (inv_T(T_base_cam) @ np.c_[Pb, np.ones(len(Pb))].T).T[:, 2]
    reproj_mm = 1000 * reproj_px * depth / K[0, 0]

    T_base_cam_B = kabsch(Pc, Pb)
    res_B = np.linalg.norm((T_base_cam_B @ np.c_[Pc, np.ones(len(Pc))].T).T[:, :3] - Pb, axis=1)

    return {
        "T_base_cam": T_base_cam,
        "reproj_px": reproj_px,
        "reproj_mm": reproj_mm,
        "T_base_cam_kabsch": T_base_cam_B,
        "kabsch_res_mm": 1000 * res_B,
        # disagreement measured where it matters (at the touched points), not at the camera
        # origin, whose position along the viewing axis is poorly determined by either method
        "diff_ws_mm": 1000 * float(np.max(np.linalg.norm(
            (T_base_cam_B @ inv_T(T_base_cam) @ np.c_[Pb, np.ones(len(Pb))].T).T[:, :3] - Pb,
            axis=1))),
    }


HAND_EYE_METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def solve_eye_in_hand(T_base_tcp_list, T_cam_marker_list):
    """Eye-in-hand (camera on the wrist, marker fixed on the table): solves AX = XB for
    X = T_tcp_cam. Every method is scored by how consistently it places the (fixed) marker
    in the base frame across all samples; the most consistent one is returned as best."""
    Rg = [T[:3, :3] for T in T_base_tcp_list]
    tg = [T[:3, 3].reshape(3, 1) for T in T_base_tcp_list]
    Rt = [T[:3, :3] for T in T_cam_marker_list]
    tt = [T[:3, 3].reshape(3, 1) for T in T_cam_marker_list]
    results = {}
    for name, method in HAND_EYE_METHODS.items():
        R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=method)
        X = make_T(R, t)
        T_base_marker = [A @ X @ B for A, B in zip(T_base_tcp_list, T_cam_marker_list)]
        mean = average_T(T_base_marker)
        pos_err = [np.linalg.norm(T[:3, 3] - mean[:3, 3]) for T in T_base_marker]
        rot_err = [rot_angle_deg(T[:3, :3], mean[:3, :3]) for T in T_base_marker]
        results[name] = {"T_tcp_cam": X,
                         "pos_rms_mm": 1000 * float(np.sqrt(np.mean(np.square(pos_err)))),
                         "pos_max_mm": 1000 * float(np.max(pos_err)),
                         "rot_rms_deg": float(np.sqrt(np.mean(np.square(rot_err)))),
                         "T_base_marker": mean}
    best = min(results, key=lambda k: results[k]["pos_rms_mm"])
    return best, results


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def camera_link_values(T_base_cam, T_link_optical):
    """Calibration result (UR base -> colour optical frame) -> base_link -> camera_link,
    in the form static_transform_publisher takes."""
    T = T_BASELINK_BASE @ T_base_cam @ inv_T(T_link_optical)
    roll, pitch, yaw = rot_to_rpy(T[:3, :3])
    x, y, z = (float(v) for v in T[:3, 3])
    return {"x": x, "y": y, "z": z, "yaw": yaw, "pitch": pitch, "roll": roll,
            "quaternion_xyzw": rot_to_quat(T[:3, :3]).tolist(), "matrix": T.tolist()}


def launch_snippet(v, comment=""):
    """Replacement for the `# base_link calibration` + `arguments=[...]` lines of
    static_tf_node_2 in perception.launch.py (same layout, so it pastes straight in)."""
    c = f" ({comment})" if comment else ""
    return (f"            # base_link calibration{c}\n"
            f"            arguments=[\n"
            f"                '--x', '{v['x']:.6f}', '--y', '{v['y']:.6f}', '--z', '{v['z']:.6f}',\n"
            f"                '--yaw', '{v['yaw']:.6f}', '--pitch', '{v['pitch']:.6f}', '--roll',\n"
            f"                '{v['roll']:.6f}', '--frame-id', 'base_link', "
            f"'--child-frame-id', 'camera_link']\n")


def write_calibration(out_path, T_base_cam, T_link_optical, comment, extra=None):
    """Save T_base_cam (+ base_link -> camera_link) and print/save the perception.launch.py lines."""
    extra = dict(extra or {})
    if T_link_optical is None:  # data recorded before the extrinsics were stored
        save_transform(out_path, T_base_cam, "base", "camera_color_optical_frame", extra)
        print("\nNo camera_link extrinsics in this data file: re-run the capture to get the "
              "perception.launch.py values.")
        return
    v = camera_link_values(T_base_cam, np.asarray(T_link_optical))
    extra["base_link_to_camera_link"] = v
    save_transform(out_path, T_base_cam, "base", "camera_color_optical_frame", extra,
                   print_ros=False)
    stem = os.path.splitext(out_path)[0]
    snippet = launch_snippet(v, f"{os.path.basename(stem)}, {date.today()}, {comment}")
    with open(stem + "_launch_args.txt", "w") as f:
        f.write(snippet)
    print("\n" + "=" * 78)
    print("perception.launch.py -> static_tf_node_2: replace its `# base_link calibration`")
    print(f"comment and `arguments=[...]` with these lines (also saved to {stem}_launch_args.txt):\n")
    print(snippet)
    print("Test without editing the launch file (comment out static_tf_node_2 first):")
    print(f"ros2 run tf2_ros static_transform_publisher --x {v['x']:.6f} --y {v['y']:.6f} "
          f"--z {v['z']:.6f} --yaw {v['yaw']:.6f} --pitch {v['pitch']:.6f} --roll {v['roll']:.6f} "
          "--frame-id base_link --child-frame-id camera_link")
    print("=" * 78)


def save_transform(path, T, parent, child, extra=None, print_ros=True):
    q = rot_to_quat(T[:3, :3])
    data = {"parent_frame": parent, "child_frame": child,
            "matrix": np.round(T, 8).tolist(),
            "translation_xyz_m": np.round(T[:3, 3], 6).tolist(),
            "quaternion_xyzw": np.round(q, 8).tolist()}
    if extra:
        data.update(extra)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nSaved {path}")
    print(np.array2string(T, precision=5, suppress_small=True))
    if not print_ros:
        return
    x, y, z = T[:3, 3]
    print("\nROS 2 static TF (child is the optical frame; see README for camera_link):")
    print(f"ros2 run tf2_ros static_transform_publisher --x {x:.6f} --y {y:.6f} --z {z:.6f} "
          f"--qx {q[0]:.8f} --qy {q[1]:.8f} --qz {q[2]:.8f} --qw {q[3]:.8f} "
          f"--frame-id {parent} --child-frame-id {child}")


def load_transform(path):
    with open(path) as f:
        return np.array(json.load(f)["matrix"], dtype=np.float64)
