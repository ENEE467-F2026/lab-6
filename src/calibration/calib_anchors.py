"""
Fixed-camera calibration from 4 anchor tags pinned on the 4 reference points
(points that sit at the same pose relative to the UR3e base at every station). No robot motion
is needed at a station once the reference points' base coordinates are known.

Anchor tag k (generate_markers.py --anchors) is ArUco ID k with an alignment cross outside its
corner 0. Push a pin through the cross into reference point k; the tag's rotation does not matter.
The solver fits the camera pose and each tag's in-plane rotation to all 16 tag corners, with the
cross of tag k held on reference point k and the tags lying in the plane of the 4 points.

  1. Reference coordinates, once (or once per station to check they really are identical):
       python calib_anchors.py refs --robot-ip 192.168.77.22 --pivot --out refs.json
     (--pivot: touch each mark 4x with the tool tilted differently; this also solves the
      pointer's tip offset, so the pendant TCP setting does not matter. Without --pivot the
      pendant TCP must be the tip. refs_base_xyz of a calib_template.py template.json also
      works, or type the coordinates (metres, pendant Base frame) into a json by hand.
      No pointer? --flange: centre the bare flange on the printed centring templates.)
  2. Each station: stop realsense2_camera, pin the tags (rotate each so its black square lies
     inside the camera view), then
       python calib_anchors.py station --refs refs.json --out T_base_cam_ws3.json
  3. Check once per station by hovering the tool over a tag (verify.py or Lab 6 Exercise 2c).

Accuracy is set mainly by how precisely the crosses sit on the points. In simulation with
100 mm tags, crosses within ~0.5 mm gave ~2-3 mm typical / ~5 mm worst-case error over the
workspace; one cross 3-5 mm off gave 5-15 mm, and the data alone cannot always reveal that.
"""
import argparse
import itertools
import json
import numpy as np
import cv2
from common import (MARKER_LENGTH, ANCHOR_OFFSET, RealSense, make_detector, detect, draw,
                    capture_average, marker_corners_3d, make_T, inv_T, ur_pose_to_T,
                    write_calibration)


def anchor_in_marker(L):
    return np.array([-(0.5 + ANCHOR_OFFSET) * L, (0.5 + ANCHOR_OFFSET) * L, 0.0])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def plane_frame(P):
    """Rotation whose z axis is the (upward) normal of the best-fit plane through P."""
    _, _, Vt = np.linalg.svd(P - P.mean(0))
    n = Vt[2] if Vt[2][2] >= 0 else -Vt[2]
    x = np.cross([0, 1, 0], n) if abs(n[1]) < 0.9 else np.cross([1, 0, 0], n)
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(n, x), n]


def levenberg_marquardt(resid, p, iters=200):
    lam = 1e-3
    for _ in range(iters):
        r = resid(p)
        J = np.empty((len(r), len(p)))
        for j in range(len(p)):
            d = np.zeros(len(p))
            d[j] = 1e-7
            J[:, j] = (resid(p + d) - r) / 1e-7
        A, g = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            if np.sum(resid(p + step) ** 2) < np.sum(r ** 2):
                p, lam = p + step, max(lam / 3, 1e-9)
                break
            lam *= 5
            if lam > 1e8:
                return p
        if np.linalg.norm(step) < 1e-10:
            break
    return p


def anchor_pixel(px, L):
    """Where the (hidden) cross centre is in the image, from the tag's own homography."""
    H, _ = cv2.findHomography(marker_corners_3d(L)[:, :2], px)
    a = H @ np.r_[anchor_in_marker(L)[:2], 1.0]
    return a[:2] / a[2]


def solve_anchors(refs, tags_px, K, dist, L):
    """refs: (n,3) base coordinates of the reference points (n >= 3).
    tags_px: list of (4,2) detected corners of the tag pinned on each reference point."""
    refs = np.asarray(refs, float)
    n = len(refs)
    obj = marker_corners_3d(L)
    off = obj - anchor_in_marker(L)
    Rp = plane_frame(refs)

    # initial camera pose: PnP on the cross centres, located through each tag's homography
    a_px = np.array([anchor_pixel(px, L) for px in tags_px])
    _, rv, tv = cv2.solvePnP(refs, a_px, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    T_bc0 = inv_T(make_T(cv2.Rodrigues(rv)[0], tv))
    # initial in-plane rotation of each tag from its own PnP pose
    yaw0 = []
    for px in tags_px:
        _, r_, _ = cv2.solvePnP(obj, px, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        xb = Rp.T @ T_bc0[:3, :3] @ cv2.Rodrigues(r_)[0][:, 0]
        yaw0.append(np.arctan2(xb[1], xb[0]))

    obs = np.vstack(tags_px)

    def corners_base(p):
        return np.vstack([refs[i] + (Rp @ Rz(p[6 + i]) @ off.T).T for i in range(n)])

    def resid(p):
        proj, _ = cv2.projectPoints(corners_base(p), p[:3], p[3:6], K, dist)
        return (proj.reshape(-1, 2) - obs).ravel()

    p = levenberg_marquardt(resid, np.r_[rv.ravel(), tv.ravel(), yaw0])
    T_base_cam = inv_T(make_T(cv2.Rodrigues(p[:3])[0], p[3:6]))
    reproj = np.linalg.norm(resid(p).reshape(n, 4, 2), axis=2)

    c0, nrm = refs.mean(0), Rp[:, 2]
    plane_res = 1000 * np.abs((refs - c0) @ nrm)
    return {"T_base_cam": T_base_cam, "reproj_px": reproj, "plane_res_mm": plane_res}


def solve_pivot(touches):
    """touches: list of (k, T_base_tcp) with the pointer tip on mark k.
    Solves R_i t + p_i = q_k in the least-squares sense (linear) for the tip offset t in the
    active TCP frame and every mark q_k in the UR base frame."""
    ks = sorted({k for k, _ in touches})
    col = {k: 3 + 3 * j for j, k in enumerate(ks)}
    A = np.zeros((3 * len(touches), 3 + 3 * len(ks)))
    b = np.zeros(3 * len(touches))
    for i, (k, T) in enumerate(touches):
        A[3 * i:3 * i + 3, :3] = T[:3, :3]
        A[3 * i:3 * i + 3, col[k]:col[k] + 3] = -np.eye(3)
        b[3 * i:3 * i + 3] = -T[:3, 3]
    sv = np.linalg.svd(A, compute_uv=False)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    t = x[:3]
    q = {k: x[col[k]:col[k] + 3] for k in ks}
    res = np.array([np.linalg.norm(T[:3, :3] @ t + T[:3, 3] - q[k]) for k, T in touches])
    return t, q, res, sv[-1] / sv[0]


def check_points(refs):
    """Frame-independent checks you can compare with a tape measure or the table drawing."""
    refs = np.asarray(refs)
    n = len(refs)
    print("\nDistances between marks [mm] (compare with a tape measure / the table layout):")
    for i in range(n):
        for j in range(i + 1, n):
            print(f"  {i + 1}-{j + 1}: {1000 * np.linalg.norm(refs[i] - refs[j]):8.1f}")
    if n >= 3:
        _, _, Vt = np.linalg.svd(refs - refs.mean(0))
        flat = 1000 * np.max(np.abs((refs - refs.mean(0)) @ Vt[2]))
        print(f"Largest distance from a common plane: {flat:.2f} mm (should be < ~1 mm on a flat table)")


def touch_refs(a):
    import rtde_receive
    rr = rtde_receive.RTDEReceiveInterface(a.robot_ip)
    tip = np.array(a.tip_offset_mm) / 1000.0
    out = {}
    if a.pivot:
        print(f"Pivot mode: {a.touches} touches per mark. Keep the tip on the mark and tilt the tool "
              "20-30 deg\nin a DIFFERENT direction each time (forward, back, left, right). "
              "ENTER after each touch.")
        touches = []
        for k in range(1, a.n_refs + 1):
            for j in range(a.touches):
                input(f"  mark {k}, touch {j + 1}/{a.touches} > ")
                touches.append((k, ur_pose_to_T(rr.getActualTCPPose())))
        rr.disconnect()
        t, q, res, cond = solve_pivot(touches)
        if cond < 0.02:
            print("WARNING: the tilts were too similar to pin down the tip offset; repeat with "
                  "larger tilts in more directions.")
        refs = [q[k].tolist() for k in sorted(q)]
        print(f"\nPointer tip offset in the active TCP frame: {np.round(t * 1000, 2)} mm "
              f"(length {np.linalg.norm(t) * 1000:.1f} mm)")
        print(f"Touch residuals: RMS {1000 * np.sqrt(np.mean(res ** 2)):.2f} mm, "
              f"max {1000 * res.max():.2f} mm   (~0.5 mm or less is good)")
        for (k, _), r in zip(touches, res):
            if r > max(1.0e-3, 3 * np.median(res)):
                print(f"  mark {k}: one touch is {1000 * r:.2f} mm off; consider redoing this mark")
        out.update({"tip_offset_m": t.tolist(), "touch_rms_mm": float(1000 * np.sqrt(np.mean(res ** 2)))})
    else:
        refs = []
        if a.flange:
            tip = np.zeros(3)
            print(f"Flange mode: pendant TCP must be all zeros. For each mark, centre the flange "
                  "flat on its template\n(even gap to a ring all round, just touching), ENTER. "
                  f"{a.repeats}x per mark: lift a little and re-centre between readings.")
        else:
            print(f"Touch marks 1-{a.n_refs} with the pointer tip ({a.repeats}x each, lift between "
                  "touches), ENTER after each touch.\nThe pendant TCP (or --tip-offset-mm) must be "
                  "the tip; --pivot does not need that.")
        for k in range(1, a.n_refs + 1):
            samples = []
            for j in range(a.repeats):
                while True:
                    input(f"  mark {k}, reading {j + 1} > ")
                    T = ur_pose_to_T(rr.getActualTCPPose())
                    tilt = np.degrees(np.arccos(np.clip(-T[2, 2], -1, 1)))  # tool z vs straight down
                    if not a.flange or tilt <= 1.0:
                        break
                    print(f"      flange is tilted {tilt:.1f} deg, so it is not flat on the table "
                          "(Move tab: Align, then jog). Take this reading again.")
                samples.append(T[:3, :3] @ tip + T[:3, 3])
            samples = np.array(samples)
            spread = 1000 * np.max(np.linalg.norm(samples - samples.mean(0), axis=1))
            refs.append(samples.mean(0).tolist())
            print(f"      spread {spread:.2f} mm")
        rr.disconnect()
    print("\nMarks in the UR base frame (pendant 'Base'), mm:")
    for k, r in enumerate(refs, 1):
        print(f"  {k}: {np.round(np.array(r) * 1000, 2)}")
    check_points(refs)
    out["refs_base_xyz"] = refs
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {a.out}")


def capture_tags(a, ids):
    cam, det = RealSense(serial=a.serial), make_detector()
    print(f"\nTags {ids} must be pinned on reference points 1-{len(ids)}.  "
          "[SPACE] capture  [q] quit")
    try:
        while True:
            img = cam.read()
            dets = detect(img, det, cam.K, cam.dist)
            vis = draw(img, dets, cam.K, cam.dist)
            for k, mid in enumerate(ids, 1):
                if mid in dets:
                    c = tuple(int(v) for v in anchor_pixel(dets[mid]["px"], MARKER_LENGTH))
                    cv2.drawMarker(vis, c, (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
                    cv2.putText(vis, f"REF {k}", (c[0] + 10, c[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
            missing = [m for m in ids if m not in dets]
            cv2.putText(vis, "all tags seen  [SPACE] capture" if not missing else
                        f"missing tags {missing}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0) if not missing else (0, 0, 255), 2)
            cv2.imshow("calib_anchors", vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                raise SystemExit
            if k == ord(" ") and not missing:
                avg = capture_average(cam, det, n=30)
                if all(m in avg for m in ids):
                    break
                print("Detections unstable, try again.")
        return {"K": cam.K.tolist(), "dist": cam.dist.tolist(), "marker_length": MARKER_LENGTH,
                "T_link_optical": cam.T_link_optical.tolist(),
                "tags_px": {str(m): avg[m]["px"].tolist() for m in ids}}
    finally:
        cam.stop()
        cv2.destroyAllWindows()


def estimate_marker_length(refs, tags_px, K, dist):
    """Printed tag size as seen by the camera. The cross pixels (from each tag's homography)
    and the PnP on the reference points do not depend on MARKER_LENGTH, so this is independent
    of the configured value."""
    refs = np.asarray(refs, float)
    L0 = 0.1  # any value: the homography-based cross pixel is scale-free
    a_px = np.array([anchor_pixel(px, L0) for px in tags_px])
    _, rv, tv = cv2.solvePnP(refs, a_px, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    rv, tv = cv2.solvePnPRefineLM(refs, a_px, K, dist, rv, tv)
    T_bc = inv_T(make_T(cv2.Rodrigues(rv)[0], tv))
    Rp = plane_frame(refs)
    c0, nrm = refs.mean(0), Rp[:, 2]
    sides = []
    for px in tags_px:
        u = cv2.undistortPoints(px.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
        d = (T_bc[:3, :3] @ np.c_[u, np.ones(len(u))].T).T
        o = T_bc[:3, 3]
        P = o + d * ((c0 - o) @ nrm / (d @ nrm))[:, None]
        sides += [np.linalg.norm(P[k] - P[(k + 1) % 4]) for k in range(4)]
    return float(np.median(sides))


def rank_assignments(refs, tags_px, ids, K, dist, L=None):
    """Fit every tag-to-mark assignment. With L=None each assignment uses the tag size measured
    from the image (so a wrong MARKER_LENGTH cannot hide the right assignment)."""
    out = []
    for perm in itertools.permutations(range(len(ids))):
        tp = [tags_px[p] for p in perm]
        try:
            Lp = L if L is not None else estimate_marker_length(refs, tp, K, dist)
            r = solve_anchors(refs, tp, K, dist, Lp)
        except (cv2.error, np.linalg.LinAlgError):
            continue
        out.append((float(np.sqrt(np.mean(r["reproj_px"] ** 2))), [ids[p] for p in perm], Lp))
    return sorted(out, key=lambda t: t[0])


def diagnose(refs, tags_px, ids, K, dist, L):
    """Run when the fit fails: find the tag size and the tag-to-mark assignment that fit."""
    print("\nDiagnosing (measuring the tags and trying every tag-to-mark assignment)...")
    ranked = rank_assignments(refs, tags_px, ids, K, dist)
    rms, new_ids, L_est = ranked[0]
    print(f"  Tags measure ~{L_est * 1000:.1f} mm in the image; MARKER_LENGTH used: {L * 1000:.1f} mm.")
    fix = []
    if abs(L_est - L) > 0.02 * L:
        print("  -> MARKER_LENGTH looks wrong. Set your caliper value in common.py (metres).")
        fix.append(f"--marker-length <your caliper value, ~{L_est:.4f}>")
    if new_ids != list(ids):
        print(f"  -> Tags {new_ids} seem to be on marks 1-{len(ids)} (RMS {rms:.2f} px):")
        for k, (m_old, m_new) in enumerate(zip(ids, new_ids), 1):
            if m_old != m_new:
                print(f"       mark {k} has tag {m_new} on it, not tag {m_old}")
        fix.append("--ids " + " ".join(map(str, new_ids)))
    else:
        print("  The tag-to-mark assignment looks right.")
    if len(ranked) > 1 and ranked[1][0] < 3 * max(rms, 0.3):
        print(f"  Note: assignment {ranked[1][1]} fits almost as well ({ranked[1][0]:.2f} px); the "
              "marks are nearly symmetric, so check the tags by eye before trusting a suggestion.")
    if fix and rms < 3.0:
        print("\nRe-solve from the saved data without recapturing:\n"
              f"  python3 calib_anchors.py station --solve-only anchors_data.json {' '.join(fix)} "
              "--out T_base_cam.json")
        if new_ids != list(ids):
            print("  (or move the tags so tag k sits on mark k, the k-th mark you measured, and "
                  "capture again)")
    elif not fix or rms >= 3.0:
        print(f"  No size or assignment fix explains it (best RMS {rms:.1f} px): check that refs.json "
              "belongs to this station and the tags lie flat with the crosses on the marks.")


def report(data, out_path):
    ids, refs = data["ids"], np.array(data["refs_base_xyz"], float)
    if any(str(m) not in data["tags_px"] for m in ids):
        raise SystemExit("All anchor tags must be detected.")
    tags = [np.array(data["tags_px"][str(m)]) for m in ids]
    r = solve_anchors(refs, tags, np.array(data["K"]), np.array(data["dist"]),
                      data["marker_length"])

    if np.max(r["plane_res_mm"]) > 2.0:
        print(f"WARNING: reference points are up to {np.max(r['plane_res_mm']):.1f} mm off a "
              "common plane; the tags must lie flat in one plane through the points.")
    print(f"\n{'ref':>4} {'tag':>4} {'reproj RMS [px]':>16}")
    for k, (m, e) in enumerate(zip(ids, r["reproj_px"])):
        print(f"{k + 1:>4} {m:>4} {np.sqrt(np.mean(e ** 2)):>16.2f}")
    rms = float(np.sqrt(np.mean(r["reproj_px"] ** 2)))
    print(f"\nOverall RMS reprojection {rms:.2f} px.")
    if rms > 3.0:
        print("Fit failed (RMS > 3 px). Nothing was saved.")
        diagnose(refs, tags, ids, np.array(data["K"]), np.array(data["dist"]),
                 data["marker_length"])
        raise SystemExit(1)
    ranked = rank_assignments(refs, tags, ids, np.array(data["K"]), np.array(data["dist"]),
                              data["marker_length"])
    better = [t for t in ranked if t[1] != list(ids) and t[0] < 0.7 * rms]
    if better:
        print(f"Tags {better[0][1]} on marks 1-{len(ids)} fit better ({better[0][0]:.2f} px) than "
              f"the order given. Nothing was saved.")
        diagnose(refs, tags, ids, np.array(data["K"]), np.array(data["dist"]),
                 data["marker_length"])
        raise SystemExit(1)
    runner = next((t for t in ranked if t[1] != list(ids)), None)
    if runner and runner[0] < 3 * max(rms, 0.3):
        print(f"WARNING: a different tag order {runner[1]} fits almost as well ({runner[0]:.2f} px). "
              "The marks are nearly symmetric,\nso the result is only right if tag k really sits on "
              "mark k (the k-th mark you measured). Check by eye.")
    if rms > 0.8:
        print("WARNING: in tests, crosses sitting on their points gave ~0.4-0.6 px; above ~0.8 px "
              "a cross is\nprobably a few mm off its point (or a tag is not flat). Re-pin the "
              "tags and capture again.")
    print("A low RMS does not prove the crosses are on their points: hover the tool over a tag "
          "once with\nverify.py (or Exercise 2c) to confirm.")
    write_calibration(out_path, r["T_base_cam"], data.get("T_link_optical"),
                      f"anchors, RMS {rms:.2f} px",
                      extra={"method": "anchor tags", "rms_reproj_px": rms})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["refs", "station"])
    ap.add_argument("--robot-ip")
    ap.add_argument("--refs", default="refs.json", help="json with refs_base_xyz (station mode)")
    ap.add_argument("--ids", type=int, nargs="+", default=None,
                    help="tag ids on reference points 1, 2, 3, 4 (default 1 2 3 4)")
    ap.add_argument("--marker-length", type=float, default=None,
                    help="override the tag size in metres (e.g. with --solve-only)")
    ap.add_argument("--n-refs", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=2, help="touches per point (refs mode)")
    ap.add_argument("--pivot", action="store_true",
                    help="refs mode: touch each mark from several tilts; solves the tip offset too")
    ap.add_argument("--touches", type=int, default=4, help="touches per mark with --pivot")
    ap.add_argument("--flange", action="store_true",
                    help="refs mode: measure with the bare flange centred on printed templates")
    ap.add_argument("--tip-offset-mm", type=float, nargs=3, default=[0, 0, 0])
    ap.add_argument("--serial")
    ap.add_argument("--data", default="anchors_data.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--solve-only", metavar="DATA_JSON")
    a = ap.parse_args()

    if a.mode == "refs":
        if not a.robot_ip:
            ap.error("refs mode needs --robot-ip")
        a.out = a.out or "refs.json"
        touch_refs(a)
        return

    a.out = a.out or "T_base_cam.json"
    if a.solve_only:
        with open(a.solve_only) as f:
            data = json.load(f)
        if a.ids:
            data["ids"] = a.ids
        if a.marker_length:
            data["marker_length"] = a.marker_length
        report(data, a.out)
        return
    a.ids = a.ids or [1, 2, 3, 4]
    if a.marker_length:
        raise SystemExit("--marker-length is for --solve-only; for a capture, set MARKER_LENGTH "
                         "in common.py")
    with open(a.refs) as f:
        refs = json.load(f)["refs_base_xyz"]
    if len(refs) != len(a.ids):
        ap.error(f"{len(refs)} reference points but {len(a.ids)} tag ids")
    data = capture_tags(a, a.ids)
    data.update({"ids": a.ids, "refs_base_xyz": refs})
    with open(a.data, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Raw data saved to {a.data}")
    report(data, a.out)


if __name__ == "__main__":
    main()