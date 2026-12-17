import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from four_bar_cd_solver import (
    build_four_bar_system,
    generalized_modal,
    scaled_svd_rank,
    solve_full_cycle_and_newmark,
    solve_planar_pose,
    solve_planar_cycle,
    orthonormal_reference_frame,
)


ROOT = Path(__file__).resolve().parent


def finite_number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return number


def vector3(value, name):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must contain exactly three numbers.")
    return [finite_number(v, f"{name}[{i}]") for i, v in enumerate(value)]


def geometry_lengths(geometry):
    points = {name: np.asarray(geometry[name], dtype=float)
              for name in ("O2", "A", "B", "O4")}
    return {
        "L1": float(np.linalg.norm(points["O4"] - points["O2"])),
        "L2": float(np.linalg.norm(points["A"] - points["O2"])),
        "L3": float(np.linalg.norm(points["B"] - points["A"])),
        "L4": float(np.linalg.norm(points["O4"] - points["B"])),
    }


def plane_basis(plane):
    plane = str(plane).upper()
    if plane == "XY":
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    if plane == "XZ":
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    if plane == "YZ":
        return np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    raise ValueError("plane must be XY, XZ or YZ.")


def checked_geometry_frame(frame):
    if not isinstance(frame, dict):
        raise ValueError("geometry_frame must contain origin, e1 and e2 vectors.")
    origin = np.asarray(vector3(frame.get("origin"), "geometry_frame.origin"))
    e1 = np.asarray(vector3(frame.get("e1"), "geometry_frame.e1"))
    e2 = np.asarray(vector3(frame.get("e2"), "geometry_frame.e2"))
    if abs(np.linalg.norm(e1) - 1.0) > 1e-8 or abs(np.linalg.norm(e2) - 1.0) > 1e-8:
        raise ValueError("geometry_frame basis vectors must be unit length.")
    if abs(float(np.dot(e1, e2))) > 1e-8:
        raise ValueError("geometry_frame basis vectors must be orthogonal.")
    return origin, e1, e2


def geometry_frame(geometry, plane="XY", frame=None):
    points = {name: np.asarray(geometry[name], dtype=float)
              for name in ("O2", "A", "B", "O4")}
    if frame is not None:
        origin, e1, e2 = checked_geometry_frame(frame)
        normal = np.cross(e1, e2)
        normal = normal / np.linalg.norm(normal)
        out_of_plane = max(abs(float(np.dot(points[name] - origin, normal)))
                           for name in ("A", "B", "O4"))
        local = {
            name: np.array([np.dot(point - origin, e1), np.dot(point - origin, e2)])
            for name, point in points.items()
        }
        return origin, e1, e2, normal, local, out_of_plane
    origin = points["O2"]
    ground = points["O4"] - origin
    l1 = float(np.linalg.norm(ground))
    if l1 <= 1e-12:
        raise ValueError("Ground link L1 must be positive.")
    e1 = ground / l1
    crank = points["A"] - origin
    normal = np.cross(e1, crank)
    if np.linalg.norm(normal) <= 1e-12:
        coupler = points["B"] - origin
        normal = np.cross(e1, coupler)
    if np.linalg.norm(normal) <= 1e-12:
        canonical_u, canonical_v = plane_basis(plane)
        reference = canonical_v - np.dot(canonical_v, e1) * e1
        if np.linalg.norm(reference) <= 1e-12:
            reference = canonical_u - np.dot(canonical_u, e1) * e1
        if np.linalg.norm(reference) <= 1e-12:
            raise ValueError("Cannot determine a plane for the supplied ground link.")
        normal = np.cross(e1, reference)
    normal = normal / np.linalg.norm(normal)
    e2 = np.cross(normal, e1)
    e2 = e2 / np.linalg.norm(e2)
    out_of_plane = max(abs(float(np.dot(points[name] - origin, normal)))
                       for name in ("A", "B", "O4"))
    local = {
        name: np.array([np.dot(point - origin, e1), np.dot(point - origin, e2)])
        for name, point in points.items()
    }
    return origin, e1, e2, normal, local, out_of_plane


def map_local_point(origin, e1, e2, point):
    return (origin + e1 * float(point[0]) + e2 * float(point[1])).tolist()


def requested_geometry_frame(config, geometry):
    if str(config.get("geometry_mode", "coordinates")).lower() != "lengths":
        return None
    frame = config.get("geometry_frame")
    if frame is not None:
        checked_geometry_frame(frame)
        return frame
    e1, e2 = plane_basis(config.get("plane", "XY"))
    return {"origin": geometry["O2"], "e1": e1.tolist(), "e2": e2.tolist()}


def initial_pose_parameters(config, geometry):
    mode = str(config.get("geometry_mode", "coordinates")).lower()
    _, _, _, _, local, _ = geometry_frame(
        geometry, config.get("plane", "XY"),
        requested_geometry_frame(config, geometry),
    )
    if mode == "coordinates":
        crank = local["A"]
        angle = float(np.degrees(np.arctan2(crank[1], crank[0])))
        coupler = local["B"] - local["A"]
        rocker = local["B"] - local["O4"]
        branch_cross = coupler[0] * rocker[1] - coupler[1] * rocker[0]
        branch = "open" if branch_cross >= 0 else "crossed"
        return angle, branch
    return (
        finite_number(config.get("crank_angle_deg", 90.0), "crank_angle_deg"),
        str(config.get("branch", "open")).lower(),
    )


def resolve_geometry_with_pose(config, reject_singular=False):
    mode = str(config.get("geometry_mode", "coordinates")).lower()
    plane = str(config.get("plane", "XY")).upper()
    if mode not in ("coordinates", "lengths"):
        raise ValueError("geometry_mode must be 'coordinates' or 'lengths'.")
    if plane not in ("XY", "XZ", "YZ"):
        raise ValueError("plane must be XY, XZ or YZ.")

    if mode == "coordinates":
        defaults = {
            "O2": [0.0, 0.0, 0.0],
            "A": [0.0, 0.1, 0.0],
            "B": [0.25, 0.15, 0.0],
            "O4": [0.3, 0.0, 0.0],
        }
        geometry = {
            name: vector3(config.get(name.lower(), config.get(name, defaults[name])), name)
            for name in defaults
        }
        lengths = geometry_lengths(geometry)
        if any(value <= 1e-12 for value in lengths.values()):
            raise ValueError("All four link lengths must be positive.")
        return geometry, None

    lengths = {key.upper(): finite_number(config.get(key.lower()), key.upper(), 1e-6)
               for key in ("L1", "L2", "L3", "L4")}
    crank_angle = finite_number(config.get("crank_angle_deg", 90.0), "crank_angle_deg")
    branch = str(config.get("branch", "open")).lower()
    if branch not in ("open", "crossed"):
        raise ValueError("branch must be 'open' or 'crossed'.")

    frame = config.get("geometry_frame")
    if frame is None:
        e1, e2 = plane_basis(plane)
        origin = np.zeros(3)
    else:
        origin, e1, e2 = checked_geometry_frame(frame)
    pose = solve_planar_pose(
        (0.0, 0.0), (lengths["L1"], 0.0), lengths["L2"], lengths["L3"],
        lengths["L4"], crank_angle, branch, reject_singular=reject_singular,
    )
    a, b = pose["A"], pose["B"]
    geometry = {
        "O2": origin.tolist(),
        "A": map_local_point(origin, e1, e2, a),
        "B": map_local_point(origin, e1, e2, b),
        "O4": (origin + e1 * lengths["L1"]).tolist(),
    }
    return geometry, pose


def resolve_geometry(config):
    geometry, _ = resolve_geometry_with_pose(config)
    return geometry


def resolve_cycle(config, geometry, omega_2, n_steps):
    mode = str(config.get("geometry_mode", "coordinates")).lower()
    plane = str(config.get("plane", "XY")).upper()
    lengths = geometry_lengths(geometry)
    supplied_frame = requested_geometry_frame(config, geometry)
    origin, e1, e2, normal, local, out_of_plane = geometry_frame(
        geometry, plane, supplied_frame
    )
    if out_of_plane > 1e-8:
        return None, None, "Joint coordinates are not coplanar; planar animation is unsupported."
    crank_angle, branch = initial_pose_parameters(config, geometry)
    try:
        cycle = solve_planar_cycle(
            o2=(0.0, 0.0), o4=(lengths["L1"], 0.0),
            l2=lengths["L2"], l3=lengths["L3"], l4=lengths["L4"],
            crank_angle_deg=crank_angle, branch=branch,
            n_steps=n_steps, omega_2=omega_2,
        )
    except ValueError as exc:
        return None, normal, f"Full crank revolution is not feasible: {exc}"
    if mode == "coordinates":
        initial = cycle["positions"][0]
        for name, point in (("A", initial[0]), ("B", initial[1])):
            if np.linalg.norm(point - local[name]) > 1e-8:
                raise ValueError(f"Supplied {name} coordinate is inconsistent with the selected assembly branch.")
    positions = np.empty((n_steps, 2, 3), dtype=float)
    for i, pair in enumerate(cycle["positions"]):
        positions[i, 0] = origin + e1 * pair[0, 0] + e2 * pair[0, 1]
        positions[i, 1] = origin + e1 * pair[1, 0] + e2 * pair[1, 1]
    cycle["positions"] = positions
    return cycle, normal, None


def serializable_frame(geometry, plane, config=None):
    config = config or {}
    frame = requested_geometry_frame(config, geometry)
    origin, e1, e2, normal, _, _ = geometry_frame(
        geometry, plane, frame
    )
    return {
        "origin": origin.tolist(),
        "e1": e1.tolist(),
        "e2": e2.tolist(),
        "normal": normal.tolist(),
    }


class MechanismHandler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            path = "/four_bar_interface.html"
        target = (ROOT / path.lstrip("/")).resolve()
        if ROOT not in target.parents and target != ROOT:
            self.send_error(403)
            return
        if not target.is_file():
            self.send_error(404)
            return
        mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_HEAD(self):
        path = urlparse(self.path).path
        if path == "/":
            path = "/four_bar_interface.html"
        target = (ROOT / path.lstrip("/")).resolve()
        if ROOT not in target.parents and target != ROOT or not target.is_file():
            self.send_error(404)
            return
        mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/pose":
            self.do_pose()
            return
        if path != "/api/solve":
            self.send_json(404, {"error": "Unknown API endpoint.", "code": "NOT_FOUND"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("Request body must contain valid JSON and be no larger than 1 MB.")
            config = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(config, dict):
                raise ValueError("JSON root must be an object.")

            joint_types_raw = config.get("joint_types", ["R", "R", "R", "R"])
            if not isinstance(joint_types_raw, list) or len(joint_types_raw) != 4:
                raise ValueError("joint_types must contain exactly four R, C or S values.")
            joint_types = tuple(str(v).upper() for v in joint_types_raw)
            if any(v not in ("R", "C", "S") for v in joint_types):
                raise ValueError("joint_types must contain exactly four R, C or S values.")

            geometry = resolve_geometry(config)
            lengths = geometry_lengths(geometry)
            initial_crank_angle, resolved_branch = initial_pose_parameters(config, geometry)
            _, _, _, geometry_normal, _, out_of_plane = geometry_frame(
                geometry, config.get("plane", "XY"),
                requested_geometry_frame(config, geometry),
            )
            mass_values = {}
            inertia_values = {}
            masses = config.get("masses", {})
            inertias = config.get("inertias", {})
            if not isinstance(masses, dict) or not isinstance(inertias, dict):
                raise ValueError("masses and inertias must be JSON objects.")
            for bid in (2, 3, 4):
                mass = finite_number(config.get(f"body{bid}_mass",
                                               masses.get(str(bid),
                                               masses.get(bid, {2: 0.5, 3: 1.2, 4: 0.8}[bid]))),
                                     f"body{bid}_mass", 1e-9)
                mass_values[bid] = mass
                inertia = inertias.get(str(bid),
                                                         inertias.get(bid,
                                                         [1e-4, 4.17e-4, 4.17e-4] if bid == 2 else
                                                         [1e-4, 6.50e-3, 6.50e-3] if bid == 3 else
                                                         [1e-4, 1.67e-3, 1.67e-3]))
                if isinstance(inertia, list) and len(inertia) == 3 and all(
                    isinstance(row, list) for row in inertia
                ):
                    if any(len(row) != 3 for row in inertia):
                        raise ValueError(f"Body {bid} inertia matrix must be 3x3.")
                    inertia_matrix = np.asarray([
                        [finite_number(inertia[r][c], f"body{bid}_inertia[{r},{c}]")
                         for c in range(3)] for r in range(3)
                    ], dtype=float)
                elif isinstance(inertia, list) and len(inertia) == 9:
                    inertia_matrix = np.asarray([
                        [finite_number(inertia[r * 3 + c], f"body{bid}_inertia[{r},{c}]")
                         for c in range(3)] for r in range(3)
                    ], dtype=float)
                elif isinstance(inertia, list) and len(inertia) == 3:
                    diagonal = [finite_number(v, f"body{bid}_inertia[{i}]", 0.0)
                                for i, v in enumerate(inertia)]
                    inertia_matrix = np.diag(diagonal)
                else:
                    raise ValueError(f"Body {bid} inertia must be a three-diagonal vector or 3x3 matrix.")
                if not np.allclose(inertia_matrix, inertia_matrix.T):
                    raise ValueError(f"Body {bid} inertia tensor must be symmetric.")
                if np.min(np.linalg.eigvalsh(inertia_matrix)) < 0:
                    raise ValueError(f"Body {bid} inertia tensor must be positive semidefinite.")
                inertia_values[bid] = inertia_matrix

            joint_axes = config.get("joint_axes", {})
            if not isinstance(joint_axes, dict):
                raise ValueError("joint_axes must be a JSON object.")
            for name in ("O2", "A", "B", "O4"):
                axis = joint_axes.get(name, geometry_normal.tolist())
                axis = vector3(axis, f"{name} axis")
                if np.linalg.norm(axis) <= 1e-12:
                    raise ValueError(f"{name} axis cannot be zero.")
                joint_axes[name] = axis

            k_trans = finite_number(config.get("k_trans", 1e8), "k_trans", 1e-12)
            k_rot = finite_number(config.get("k_rot", 1e5), "k_rot", 1e-12)
            k_lock = finite_number(config.get("k_lock", 1e6), "k_lock", 1e-12)
            omega_2 = finite_number(config.get("omega_2", 10.0), "omega_2")
            if omega_2 == 0:
                raise ValueError("omega_2 must be nonzero.")
            crank_direction = finite_number(config.get("direction", 1), "direction")
            if crank_direction not in (-1.0, 1.0):
                raise ValueError("direction must be 1 or -1.")
            omega_2_signed = crank_direction * abs(omega_2)
            n_steps = config.get("n_steps", 360)
            if isinstance(n_steps, bool) or not isinstance(n_steps, int):
                raise ValueError("n_steps must be an integer.")
            if n_steps < 30 or n_steps > 5000:
                raise ValueError("n_steps must be between 30 and 5000.")
            damping = finite_number(config.get("damping_ratio", 0.02), "damping_ratio", 0.0, 1.0)
            crank_angle = finite_number(config.get("crank_angle_deg", 90.0), "crank_angle_deg")
            branch = str(config.get("branch", "open")).lower()
            if branch not in ("open", "crossed"):
                raise ValueError("branch must be 'open' or 'crossed'.")
            lock_crank = config.get("lock_crank", False)
            if not isinstance(lock_crank, bool):
                raise ValueError("lock_crank must be a boolean.")

            load = config.get("load", [config.get("fx", 0.0), config.get("fy", -100.0), config.get("fz", 0.0)])
            if not isinstance(load, list) or len(load) != 3:
                raise ValueError("load must contain exactly three force components.")
            load = [finite_number(v, f"load[{i}]") for i, v in enumerate(load)]
            moment = config.get("moment", [0, 0, 0])
            if not isinstance(moment, list) or len(moment) != 3:
                raise ValueError("moment must contain exactly three components.")
            moment = [finite_number(v, f"moment[{i}]") for i, v in enumerate(moment)]

            cycle_data = None
            kinematic_warning = None
            if out_of_plane > 1e-8:
                kinematic_warning = "Joint coordinates are not coplanar; planar animation is unsupported."
            elif any(joint_type != "R" for joint_type in joint_types):
                kinematic_warning = "Planar four-bar animation requires four revolute joints."
            elif any(
                abs(abs(float(np.dot(
                    np.asarray(joint_axes[name]) / np.linalg.norm(joint_axes[name]),
                    geometry_normal,
                ))) - 1.0) > 1e-8
                for name in ("O2", "A", "B", "O4")
            ):
                kinematic_warning = "Joint axes must be parallel to the mechanism plane normal for planar animation."
            else:
                try:
                    signed_config = dict(config)
                    signed_config["omega_2"] = omega_2_signed
                    cycle_data, _, kinematic_warning = resolve_cycle(
                        signed_config, geometry, omega_2_signed, n_steps
                    )
                except ValueError as exc:
                    kinematic_warning = str(exc)

            A, Ke, M, labels, pts, bodies, dof_map = build_four_bar_system(
                joint_types=joint_types, lock_crank=lock_crank, joint_axes=joint_axes,
                k_trans=k_trans, k_rot=k_rot, k_lock=k_lock,
                geometry=geometry, masses=mass_values, inertias=inertia_values,
            )
            characteristic_length = float(max(lengths.values()))
            rank, singular_values, rank_tol = scaled_svd_rank(A, characteristic_length)
            rank_tol = float(rank_tol)
            mobility = int(A.shape[0] - rank)
            redundancy = int(A.shape[1] - rank)

            try:
                K = A @ Ke @ A.T
                modal = generalized_modal(K, M)
            except ValueError as exc:
                modal = {"frequencies_hz": [], "rigid_body_modes": None, "eigenvalues": [],
                         "negative_eigenvalues": None, "status": "INVALID", "warning": str(exc)}

            static_data = {"available": False, "force_n": load, "moment_nm": [float(v) for v in moment],
                           "status": "UNSUPPORTED"}
            if lock_crank:
                try:
                    K = A @ Ke @ A.T
                    w_ext = np.zeros(A.shape[0])
                    r = np.asarray(pts["B"]) - bodies[4]["com"]
                    wrench = np.hstack([np.asarray(load), np.cross(r, np.asarray(load)) + np.asarray(moment)])
                    w_ext[dof_map[4]:dof_map[4] + 6] = wrench
                    k_condition = float(np.linalg.cond(K))
                    if not np.isfinite(k_condition) or k_condition >= 1e12:
                        raise np.linalg.LinAlgError(
                            f"Static stiffness system is ill-conditioned (condition number {k_condition:.3e})."
                        )
                    displacement = np.linalg.solve(K, w_ext)
                    force_internal = Ke @ A.T @ displacement
                    translations = {
                        str(bid): displacement[dof_map[bid]:dof_map[bid] + 3].tolist()
                        for bid in (2, 3, 4)
                    }
                    rotations = {
                        str(bid): displacement[dof_map[bid] + 3:dof_map[bid] + 6].tolist()
                        for bid in (2, 3, 4)
                    }
                    translation_vectors = np.asarray([translations[str(bid)] for bid in (2, 3, 4)])
                    rotation_vectors = np.asarray([rotations[str(bid)] for bid in (2, 3, 4)])
                    translation_norm_m = float(np.linalg.norm(translation_vectors))
                    rotation_norm_rad = float(np.linalg.norm(rotation_vectors))
                    residual = K @ displacement - w_ext
                    force_residual = np.zeros(3)
                    moment_residual = np.zeros(3)
                    for bid in (2, 3, 4):
                        idx = dof_map[bid]
                        force_residual += residual[idx:idx + 3]
                        moment_residual += residual[idx + 3:idx + 6]
                    joint_reactions = {}
                    for name in ("O2", "A", "B", "O4"):
                        force = np.zeros(3)
                        moment = np.zeros(3)
                        components = {}
                        axis = np.asarray(joint_axes[name], dtype=float)
                        ex, ey, unit = None, None, None
                        try:
                            ex, ey, unit = orthonormal_reference_frame(joint_axes[name])
                        except ValueError:
                            pass
                        for i, label in enumerate(labels):
                            if not label.startswith(name + "_"):
                                continue
                            value = float(force_internal[i])
                            components[label] = value
                            if ex is not None:
                                if label.endswith("_Fx"):
                                    force += value * ex
                                elif label.endswith("_Fy"):
                                    force += value * ey
                                elif label.endswith("_Fz"):
                                    force += value * unit
                                elif label.endswith("_Mx"):
                                    moment += value * ex
                                elif label.endswith("_My"):
                                    moment += value * ey
                        joint_reactions[name] = {
                            "force_n": [float(v) for v in force],
                            "moment_nm": [float(v) for v in moment],
                            "constraint_components": components,
                            "status": "APPROXIMATE",
                            "model": "penalty-joint compliance reconstruction",
                        }
                    static_data = {
                        "available": True,
                        "force_n": load,
                        "moment_nm": [float(v) for v in moment],
                        "applied_force_magnitude_n": float(np.linalg.norm(load)),
                        "status": "APPROXIMATE",
                        "engineering_validation": "PENALTY_STIFFNESS_MODEL_NOT_INDEPENDENTLY_VALIDATED",
                        "modelling_assumptions":
                            "Elastic penalty joints and optional crank lock; not ideal rigid-body statics.",
                        "generalized_coordinate_order": [
                            "body2 xyz translation", "body2 xyz rotation",
                            "body3 xyz translation", "body3 xyz rotation",
                            "body4 xyz translation", "body4 xyz rotation",
                        ],
                        "translational_displacement_m": translation_norm_m,
                        "translational_displacement_mm": translation_norm_m * 1000.0,
                        "angular_displacement_rad": rotation_norm_rad,
                        "angular_displacement_deg": float(np.rad2deg(rotation_norm_rad)),
                        "body_translations_m": translations,
                        "body_translations_mm": {
                            bid: (np.asarray(value) * 1000.0).tolist()
                            for bid, value in translations.items()
                        },
                        "body_rotations_rad": rotations,
                        "body_rotations_deg": {
                            bid: np.rad2deg(np.asarray(value)).tolist()
                            for bid, value in rotations.items()
                        },
                        "actuator_torque_nm": float(force_internal[-1]) if len(force_internal) else 0.0,
                        "force_internal_n": float(np.linalg.norm(force_internal)),
                        "equilibrium_residual_n": float(np.linalg.norm(K @ displacement - w_ext)),
                        "force_equilibrium_residual_n": float(np.linalg.norm(force_residual)),
                        "moment_equilibrium_residual_nm": float(np.linalg.norm(moment_residual)),
                        "stiffness_condition_number": k_condition,
                        "joint_reactions": joint_reactions,
                        "equilibrium_residual_force_moment_wrench": float(np.linalg.norm(K @ displacement - w_ext)),
                    }
                except np.linalg.LinAlgError as exc:
                    static_data["warning"] = f"Static stiffness system is singular: {exc}"

            sdof = None
            if cycle_data is not None:
                sdof = solve_full_cycle_and_newmark(
                    omega_2=abs(omega_2_signed), n_steps=n_steps, damping_ratio=damping,
                    o2=(0.0, 0.0), o4=(lengths["L1"], 0.0),
                    l2=lengths["L2"], l3=lengths["L3"], l4=lengths["L4"],
                    crank_angle_deg=float(np.degrees(cycle_data["theta2"][0])),
                    branch=cycle_data["branch"],
                    body3_mass=mass_values[3], k_eff=k_trans,
                    force_y=float(load[1]),
                )
                sdof["status"] = "APPROXIMATE"
                sdof["scope"] = "equivalent SDOF oscillator; not four-bar structural deformation or full multibody dynamics"

            result = {
                "status": "ok" if kinematic_warning is None else "warning",
                "warning": kinematic_warning,
                "geometry": geometry,
                "geometry_frame": serializable_frame(
                    geometry, config.get("plane", "XY"), config
                ),
                "lengths": lengths,
                "plane": str(config.get("plane", "XY")).upper(),
                "branch": cycle_data["branch"] if cycle_data is not None else resolved_branch,
                "initial_crank_angle_deg": initial_crank_angle,
                "joint_types": joint_types,
                "joint_axes": joint_axes,
                "lock_crank": lock_crank,
                "constraints": {"rank": rank, "tolerance": rank_tol,
                                "singular_values": singular_values.tolist(),
                                "mobility": mobility, "over_constraint": redundancy,
                                "ndof": int(A.shape[0]), "nconstraints": int(A.shape[1])},
                "mobility": mobility,
                "over_constraint": redundancy,
                "rank": rank,
                "modal": modal,
                "statics": static_data,
                "kinematics": None if cycle_data is None else {
                    "valid": True,
                    "status": "VALIDATED",
                    "grashof": cycle_data["grashof"],
                    "loop_residual_max": cycle_data["loop_residual_max"],
                    "branch": cycle_data["branch"],
                    "positions": cycle_data["positions"].tolist(),
                    "initial_crank_angle_deg": float(np.degrees(cycle_data["theta2"][0])),
                    "position_format": "global XYZ [A, B]",
                    "theta2_deg": np.rad2deg(cycle_data["theta2"]).tolist(),
                    "theta3_deg": np.rad2deg(cycle_data["theta3"]).tolist(),
                    "theta4_deg": np.rad2deg(cycle_data["theta4"]).tolist(),
                    "jacobian_condition": cycle_data["jacobian_condition"].tolist(),
                    "singular_condition_limit": cycle_data["singular_condition_limit"],
                    "crank_direction": int(crank_direction),
                    "omega2_rad_s": cycle_data["omega2"].tolist(),
                    "omega3_rad_s": cycle_data["omega3"].tolist(),
                    "omega4_rad_s": cycle_data["omega4"].tolist(),
                    "alpha2_rad_s2": cycle_data["alpha2"].tolist(),
                    "alpha3_rad_s2": cycle_data["alpha3"].tolist(),
                    "alpha4_rad_s2": cycle_data["alpha4"].tolist(),
                    "a_linear_velocity_m_s": cycle_data["va"].tolist(),
                    "b_linear_velocity_m_s": cycle_data["vb"].tolist(),
                    "a_linear_acceleration_m_s2": cycle_data["aa"].tolist(),
                    "b_linear_acceleration_m_s2": cycle_data["ab"].tolist(),
                    "a_linear_m_s": cycle_data["aa"].tolist(),
                    "b_linear_m_s": cycle_data["ab"].tolist(),
                    "transmission_angle_deg": cycle_data["transmission_angle"].tolist(),
                    "period_s": 2.0 * np.pi / abs(omega_2_signed),
                },
                "dynamics": sdof,
                "grashof": None if cycle_data is None else cycle_data["grashof"],
                "cycle": [] if cycle_data is None else cycle_data["positions"].tolist(),
            }
            if sdof is not None:
                result.update({
                    "peak_displacement_mm": sdof["peak_displacement_mm"],
                    "peak_velocity_m_s": sdof["peak_velocity_m_s"],
                    "peak_acceleration_m_s2": sdof["peak_acceleration_m_s2"],
                    "model": sdof["model"],
                })
            self.send_json(200, result)
        except json.JSONDecodeError as exc:
            self.send_json(400, {"error": "Request body is not valid JSON.", "code": "INVALID_JSON",
                                 "detail": str(exc)})
        except UnicodeDecodeError as exc:
            self.send_json(400, {"error": "Request body must be UTF-8 encoded JSON.", "code": "INVALID_JSON",
                                 "detail": str(exc)})
        except ValueError as exc:
            self.send_json(400, {"error": str(exc), "code": "INVALID_CONFIGURATION"})
        except (TypeError, OverflowError) as exc:
            self.send_json(400, {"error": "Malformed numerical input.", "code": "INVALID_CONFIGURATION",
                                 "detail": str(exc)})
        except Exception as exc:
            self.send_json(500, {"error": "Internal solver failure.", "code": "SOLVER_FAILURE",
                                 "detail": str(exc)})

    def do_pose(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("Request body must contain valid JSON and be no larger than 1 MB.")
            config = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(config, dict):
                raise ValueError("JSON root must be an object.")
            if str(config.get("geometry_mode", "")).lower() != "lengths":
                raise ValueError("Pose requests must use geometry_mode 'lengths'.")

            joint_types = config.get("joint_types", ["R", "R", "R", "R"])
            if not isinstance(joint_types, list) or len(joint_types) != 4:
                raise ValueError("joint_types must contain exactly four revolute joints.")
            if any(str(value).upper() != "R" for value in joint_types):
                raise ValueError("Exact planar poses require four revolute joints.")

            geometry, pose = resolve_geometry_with_pose(
                config, reject_singular=True
            )
            lengths = geometry_lengths(geometry)
            requested_lengths = {
                f"L{index}": finite_number(config.get(f"l{index}"), f"L{index}", 1e-6)
                for index in range(1, 5)
            }
            plane = str(config.get("plane", "XY")).upper()
            frame = requested_geometry_frame(config, geometry)
            _, _, _, normal, _, out_of_plane = geometry_frame(geometry, plane, frame)
            if out_of_plane > 1e-8:
                raise ValueError("Pose geometry is not planar in its selected reference frame.")

            axes = config.get("joint_axes", {})
            if not isinstance(axes, dict):
                raise ValueError("joint_axes must be a JSON object.")
            for name in ("O2", "A", "B", "O4"):
                axis = np.asarray(vector3(axes.get(name, normal.tolist()), f"{name} axis"))
                norm = float(np.linalg.norm(axis))
                if norm <= 1e-12:
                    raise ValueError(f"{name} axis cannot be zero.")
                if abs(abs(float(np.dot(axis / norm, normal))) - 1.0) > 1e-8:
                    raise ValueError("Joint axes must be parallel to the mechanism plane normal.")

            crank_angle = finite_number(
                config.get("crank_angle_deg"), "crank_angle_deg"
            )
            branch = str(config.get("branch", "open")).lower()
            actual_lengths = geometry_lengths(geometry)
            length_error = max(
                abs(actual_lengths[f"L{index}"] - requested_lengths[f"L{index}"])
                for index in range(1, 5)
            )
            self.send_json(200, {
                "status": "ok",
                "geometry": geometry,
                "lengths": actual_lengths,
                "crank_angle_deg": crank_angle,
                "branch": branch,
                "loop_residual_m": pose["loop_residual"],
                "link_length_error_max_m": length_error,
                "jacobian_condition": pose["jacobian_condition"],
            })
        except json.JSONDecodeError as exc:
            self.send_json(400, {
                "error": "Request body is not valid JSON.",
                "code": "INVALID_JSON",
                "detail": str(exc),
            })
        except UnicodeDecodeError as exc:
            self.send_json(400, {
                "error": "Request body must be UTF-8 encoded JSON.",
                "code": "INVALID_JSON",
                "detail": str(exc),
            })
        except ValueError as exc:
            self.send_json(400, {"error": str(exc), "code": "INVALID_CONFIGURATION"})
        except (TypeError, OverflowError) as exc:
            self.send_json(400, {
                "error": "Malformed numerical input.",
                "code": "INVALID_CONFIGURATION",
                "detail": str(exc),
            })
        except Exception as exc:
            self.send_json(500, {
                "error": "Internal pose solver failure.",
                "code": "SOLVER_FAILURE",
                "detail": str(exc),
            })

    def log_message(self, fmt, *args):
        return


def main():
    parser = argparse.ArgumentParser(description="Four-bar mechanism server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4173)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), MechanismHandler)
    print(f"Serving at http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
