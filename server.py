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
    solve_planar_cycle,
)


ROOT = Path(__file__).resolve().parent


def finite_number(value, name, minimum=None, maximum=None):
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


def resolve_geometry(config):
    mode = str(config.get("geometry_mode", "coordinates")).lower()
    plane = str(config.get("plane", "XY")).upper()
    if mode not in ("coordinates", "lengths"):
        raise ValueError("geometry_mode must be 'coordinates' or 'lengths'.")
    if plane not in ("XY", "XZ", "YZ"):
        raise ValueError("plane must be XY, XZ or YZ.")

    if mode == "coordinates":
        names = ("O2", "A", "B", "O4")
        geometry = {name: vector3(config[name.lower()] if name.lower() in config else
                                   config.get(name, [0, 0, 0]), name) for name in names}
        if "o2" not in config and "O2" not in config:
            geometry["O2"] = [0.0, 0.0, 0.0]
        if "a" not in config and "A" not in config:
            geometry["A"] = [0.0, 0.1, 0.0]
        if "b" not in config and "B" not in config:
            geometry["B"] = [0.25, 0.15, 0.0]
        if "o4" not in config and "O4" not in config:
            geometry["O4"] = [0.3, 0.0, 0.0]
        return geometry

    lengths = {key.upper(): finite_number(config.get(key.lower()), key.upper(), 1e-6)
               for key in ("L1", "L2", "L3", "L4")}
    if any(length <= 0 for length in lengths.values()):
        raise ValueError("All link lengths must be positive.")
    crank_angle = finite_number(config.get("crank_angle_deg", 90.0), "crank_angle_deg")
    branch = str(config.get("branch", "open")).lower()
    if branch not in ("open", "crossed"):
        raise ValueError("branch must be 'open' or 'crossed'.")

    if plane == "XY":
        o2, o4 = (0.0, 0.0), (lengths["L1"], 0.0)
    elif plane == "XZ":
        o2, o4 = (0.0, 0.0), (lengths["L1"], 0.0)
    else:
        o2, o4 = (0.0, 0.0), (0.0, lengths["L1"])

    if plane == "XY":
        cycle = solve_planar_cycle(o2=o2, o4=o4, l2=lengths["L2"], l3=lengths["L3"],
                                   l4=lengths["L4"], crank_angle_deg=crank_angle,
                                   branch=branch, n_steps=360)
        a, b = cycle["positions"][0]
        return {"O2": [o2[0], o2[1], 0.0], "A": [a[0], a[1], 0.0],
                "B": [b[0], b[1], 0.0],
                "O4": [o4[0], o4[1], 0.0]}
    if plane == "XZ":
        cycle = solve_planar_cycle(o2=o2, o4=o4, l2=lengths["L2"], l3=lengths["L3"],
                                   l4=lengths["L4"], crank_angle_deg=crank_angle,
                                   branch=branch, n_steps=360)
        a, b = cycle["positions"][0]
        return {"O2": [0.0, 0.0, 0.0], "A": [a[0], 0.0, a[1]],
                "B": [b[0], 0.0, b[1]], "O4": [lengths["L1"], 0.0, 0.0]}
    cycle = solve_planar_cycle(o2=o2, o4=o4, l2=lengths["L2"], l3=lengths["L3"],
                               l4=lengths["L4"], crank_angle_deg=crank_angle,
                               branch=branch, n_steps=360)
    a, b = cycle["positions"][0]
    return {"O2": [0.0, 0.0, 0.0], "A": [0.0, a[0], a[1]],
            "B": [0.0, b[0], b[1]], "O4": [0.0, lengths["L1"], 0.0]}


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
        if urlparse(self.path).path != "/api/solve":
            self.send_json(404, {"error": "Unknown API endpoint.", "code": "NOT_FOUND"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("Request body must contain valid JSON and be no larger than 1 MB.")
            config = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(config, dict):
                raise ValueError("JSON root must be an object.")

            joint_types = tuple(str(v).upper() for v in config.get("joint_types", ["R", "R", "R", "R"]))
            if len(joint_types) != 4 or any(v not in ("R", "C", "S") for v in joint_types):
                raise ValueError("joint_types must contain exactly four R, C or S values.")

            geometry = resolve_geometry(config)
            mass_values = {}
            inertia_values = {}
            for bid in (2, 3, 4):
                mass = finite_number(config.get(f"body{bid}_mass",
                                               config.get("masses", {}).get(str(bid),
                                               config.get("masses", {}).get(bid, {2: 0.5, 3: 1.2, 4: 0.8}[bid]))),
                                     f"body{bid}_mass", 1e-9)
                mass_values[bid] = mass
                inertia = config.get("inertias", {}).get(str(bid),
                                                         config.get("inertias", {}).get(bid,
                                                         [1e-4, 4.17e-4, 4.17e-4] if bid == 2 else
                                                         [1e-4, 6.50e-3, 6.50e-3] if bid == 3 else
                                                         [1e-4, 1.67e-3, 1.67e-3]))
                if not isinstance(inertia, list) or len(inertia) not in (3, 9):
                    raise ValueError(f"Body {bid} inertia must be a three-diagonal vector or 3x3 matrix.")
                if len(inertia) == 3:
                    inertia_matrix = np.diag([finite_number(v, f"body{bid}_inertia[{i}]", 0.0)
                                              for i, v in enumerate(inertia)])
                else:
                    inertia_matrix = np.asarray([[finite_number(inertia[r * 3 + c], f"body{bid}_inertia[{r},{c}]")
                                                  for c in range(3)] for r in range(3)], dtype=float)
                    if not np.allclose(inertia_matrix, inertia_matrix.T):
                        raise ValueError(f"Body {bid} inertia tensor must be symmetric.")
                if np.min(np.linalg.eigvalsh(inertia_matrix)) < 0:
                    raise ValueError(f"Body {bid} inertia tensor must be positive semidefinite.")
                inertia_values[bid] = inertia_matrix

            joint_axes = config.get("joint_axes", {})
            for name in ("O2", "A", "B", "O4"):
                axis = joint_axes.get(name, [0.0, 0.0, 1.0])
                if not isinstance(axis, list) or len(axis) != 3:
                    raise ValueError(f"{name} axis must contain exactly three numbers.")
                axis = [finite_number(v, f"{name} axis[{i}]") for i, v in enumerate(axis)]
                if np.linalg.norm(axis) <= 1e-12:
                    raise ValueError(f"{name} axis cannot be zero.")
                joint_axes[name] = axis

            k_trans = finite_number(config.get("k_trans", 1e8), "k_trans", 1e-12)
            k_rot = finite_number(config.get("k_rot", 1e5), "k_rot", 1e-12)
            k_lock = finite_number(config.get("k_lock", 1e6), "k_lock", 1e-12)
            omega_2 = finite_number(config.get("omega_2", 10.0), "omega_2", 1e-12)
            n_steps = int(config.get("n_steps", 360))
            if n_steps < 30 or n_steps > 5000:
                raise ValueError("n_steps must be between 30 and 5000.")
            damping = finite_number(config.get("damping_ratio", 0.02), "damping_ratio", 0.0, 1.0)
            crank_angle = finite_number(config.get("crank_angle_deg", 90.0), "crank_angle_deg")
            branch = str(config.get("branch", "open")).lower()
            if branch not in ("open", "crossed"):
                raise ValueError("branch must be 'open' or 'crossed'.")
            lock_crank = bool(config.get("lock_crank", False))

            load = config.get("load", [config.get("fx", 0.0), config.get("fy", -100.0), config.get("fz", 0.0)])
            load = [finite_number(v, f"load[{i}]") for i, v in enumerate(load)]
            moment = [finite_number(v, f"moment[{i}]") for i, v in enumerate(config.get("moment", [0, 0, 0]))]

            planar = all(abs(float(p[2])) <= 1e-9 for p in geometry.values())
            if not planar:
                cycle_data = None
                kinematic_warning = "Spatial joint coordinates are not supported by planar loop-closure animation."
            else:
                p_o2 = np.asarray(geometry["O2"])
                p_o4 = np.asarray(geometry["O4"])
                lengths = {
                    "L1": np.linalg.norm(p_o4[:2] - p_o2[:2]),
                    "L2": np.linalg.norm(np.asarray(geometry["A"])[:2] - p_o2[:2]),
                    "L3": np.linalg.norm(np.asarray(geometry["B"])[:2] - np.asarray(geometry["A"])[:2]),
                    "L4": np.linalg.norm(p_o4[:2] - np.asarray(geometry["B"])[:2]),
                }
                try:
                    cycle = solve_planar_cycle(
                        o2=p_o2[:2], o4=p_o4[:2],
                        l2=lengths["L2"], l3=lengths["L3"], l4=lengths["L4"],
                        crank_angle_deg=crank_angle, branch=branch,
                        n_steps=n_steps, omega_2=omega_2,
                    )
                    cycle_data = cycle
                    kinematic_warning = None
                except ValueError as exc:
                    cycle_data = None
                    kinematic_warning = str(exc)

            lengths = {
                "L1": float(np.linalg.norm(np.asarray(geometry["O4"]) - np.asarray(geometry["O2"]))),
                "L2": float(np.linalg.norm(np.asarray(geometry["A"]) - np.asarray(geometry["O2"]))),
                "L3": float(np.linalg.norm(np.asarray(geometry["B"]) - np.asarray(geometry["A"]))),
                "L4": float(np.linalg.norm(np.asarray(geometry["O4"]) - np.asarray(geometry["B"]))),
            }

            A, Ke, M, labels, pts, bodies, dof_map = build_four_bar_system(
                joint_types=joint_types, lock_crank=lock_crank, joint_axes=joint_axes,
                k_trans=k_trans, k_rot=k_rot, k_lock=k_lock,
                geometry=geometry, masses=mass_values, inertias=inertia_values,
            )
            rank, singular_values, rank_tol = scaled_svd_rank(A)
            mobility = int(A.shape[0] - rank)
            redundancy = int(A.shape[1] - rank)

            try:
                K = A @ Ke @ A.T
                modal = generalized_modal(K, M)
            except ValueError as exc:
                modal = {"frequencies_hz": [], "rigid_body_modes": None, "eigenvalues": [], "warning": str(exc)}

            static_data = {"available": False, "force_n": load, "moment_nm": moment}
            if lock_crank:
                try:
                    K = A @ Ke @ A.T
                    w_ext = np.zeros(A.shape[0])
                    r = np.asarray(pts["B"]) - bodies[4]["com"]
                    wrench = np.hstack([np.asarray(load), np.cross(r, np.asarray(load)) + np.asarray(moment)])
                    w_ext[dof_map[4]:dof_map[4] + 6] = wrench
                    displacement = np.linalg.solve(K, w_ext)
                    force_internal = Ke @ A.T @ displacement
                    Kp = K[:3, :3]
                    static_data = {
                        "available": True,
                        "force_n": load,
                        "moment_nm": moment,
                        "applied_force_magnitude_n": float(np.linalg.norm(load)),
                        "static_displacement_m": float(np.linalg.norm(displacement[:12]) * 0.0 + np.linalg.norm(displacement)),
                        "translational_displacement_m": float(np.linalg.norm(displacement[:12:6])) if False else
                                                        float(np.linalg.norm(displacement[0:12:6])) ,
                        "actuator_torque_nm": float(force_internal[-1]) if len(force_internal) else 0.0,
                        "force_internal_n": float(np.linalg.norm(force_internal)),
                        "equilibrium_residual_n": float(np.linalg.norm(K @ displacement - w_ext)),
                        "angular_deflection_rad": float(np.linalg.norm(displacement[3::6])),
                    }
                except np.linalg.LinAlgError as exc:
                    static_data["warning"] = f"Static stiffness system is singular: {exc}"

            sdof = None
            if cycle_data is not None:
                sdof = solve_full_cycle_and_newmark(
                    omega_2=omega_2, n_steps=n_steps, damping_ratio=damping,
                    o2=np.asarray(geometry["O2"])[:2], o4=np.asarray(geometry["O4"])[:2],
                    l2=lengths["L2"], l3=lengths["L3"], l4=lengths["L4"],
                    crank_angle_deg=crank_angle, branch=branch,
                    body3_mass=mass_values[3], k_eff=k_trans,
                    force_y=float(load[1]),
                )

            result = {
                "status": "ok" if kinematic_warning is None else "warning",
                "warning": kinematic_warning,
                "geometry": geometry,
                "lengths": lengths,
                "plane": str(config.get("plane", "XY")).upper(),
                "branch": branch,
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
                    "grashof": cycle_data["grashof"],
                    "loop_residual_max": cycle_data["loop_residual_max"],
                    "branch": cycle_data["branch"],
                    "positions": cycle_data["positions"].reshape(-1, 4).tolist(),
                    "theta2_deg": np.rad2deg(cycle_data["theta2"]).tolist(),
                    "theta3_deg": np.rad2deg(cycle_data["theta3"]).tolist(),
                    "theta4_deg": np.rad2deg(cycle_data["theta4"]).tolist(),
                    "omega2_rad_s": cycle_data["omega2"].tolist(),
                    "omega3_rad_s": cycle_data["omega3"].tolist(),
                    "omega4_rad_s": cycle_data["omega4"].tolist(),
                    "alpha2_rad_s2": cycle_data["alpha2"].tolist(),
                    "alpha3_rad_s2": cycle_data["alpha3"].tolist(),
                    "alpha4_rad_s2": cycle_data["alpha4"].tolist(),
                    "a_linear_m_s": cycle_data["aa"].tolist(),
                    "b_linear_m_s": cycle_data["ab"].tolist(),
                    "transmission_angle_deg": cycle_data["transmission_angle"].tolist(),
                    "period_s": 2.0 * np.pi / omega_2,
                },
                "dynamics": sdof,
                "grashof": None if cycle_data is None else cycle_data["grashof"],
                "cycle": [] if cycle_data is None else cycle_data["positions"].reshape(-1, 4).tolist(),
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
        except ValueError as exc:
            self.send_json(400, {"error": str(exc), "code": "INVALID_CONFIGURATION"})
        except Exception as exc:
            self.send_json(500, {"error": "Internal solver failure.", "code": "SOLVER_FAILURE",
                                 "detail": str(exc)})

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
