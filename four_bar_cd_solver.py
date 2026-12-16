import numpy as np
import argparse
import json
from scipy.linalg import null_space, eigh
from scipy.optimize import least_squares


def wrench_column(pos, com, n_dir, is_moment=False):
    """Build a 6D unit screw wrench [F; M] referenced to a body's center of mass."""
    n = np.asarray(n_dir, dtype=float)
    norm = np.linalg.norm(n)
    if norm == 0.0:
        raise ValueError("Direction vector cannot be zero.")
    n = n / norm
    if is_moment:
        return np.hstack([np.zeros(3), n])
    r = np.asarray(pos, dtype=float) - np.asarray(com, dtype=float)
    return np.hstack([n, np.cross(r, n)])


def build_four_bar_system(
    joint_types=("R", "R", "R", "R"),
    lock_crank=False,
    tilt_rad_joint_b=0.0,
    k_trans=1e8,
    k_rot=1e5,
    k_lock=1e6,
    geometry=None,
    masses=None,
    inertias=None,
):
    """
    Assemble the 3D action/constraint matrix A (N_dof x N_con), stiffness matrix Ke,
    and mass matrix M_global for the baseline 4-bar linkage.

    Supported joint_types for joints ['O2', 'A', 'B', 'O4']:
      - 'R': Revolute around Z -> constrains Fx, Fy, Fz, Mx, My (5 wrenches)
      - 'C': Cylindrical along/around Z -> constrains Fx, Fy, Mx, My (4 wrenches)
      - 'S': Spherical -> constrains Fx, Fy, Fz (3 wrenches)
    """
    geometry = geometry or {}
    pts = {
        "O2": np.asarray(geometry.get("O2", [0.00, 0.00, 0.0]), dtype=float),
        "A": np.asarray(geometry.get("A", [0.00, 0.10, 0.0]), dtype=float),
        "B": np.asarray(geometry.get("B", [0.25, 0.15, 0.0]), dtype=float),
        "O4": np.asarray(geometry.get("O4", [0.30, 0.00, 0.0]), dtype=float),
    }

    masses = masses or {}
    inertias = inertias or {}
    bodies = {
        2: {"com": 0.5 * (pts["O2"] + pts["A"]), "mass": masses.get(2, 0.5), "inertia": inertias.get(2, [1e-4, 4.17e-4, 4.17e-4])},
        3: {"com": 0.5 * (pts["A"] + pts["B"]), "mass": masses.get(3, 1.2), "inertia": inertias.get(3, [1e-4, 6.50e-3, 6.50e-3])},
        4: {"com": 0.5 * (pts["B"] + pts["O4"]), "mass": masses.get(4, 0.8), "inertia": inertias.get(4, [1e-4, 1.67e-3, 1.67e-3])},
    }
    body_ids = sorted(bodies.keys())
    dof_map = {bid: i * 6 for i, bid in enumerate(body_ids)}
    n_dof = len(body_ids) * 6

    # Optional out-of-plane hinge axis tilt at Joint B (rotation about X)
    z_b = np.array([0.0, -np.sin(tilt_rad_joint_b), np.cos(tilt_rad_joint_b)])
    x_b = np.array([1.0, 0.0, 0.0])
    y_b = np.cross(z_b, x_b)

    joint_defs = [
        {"name": "O2", "pos": pts["O2"], "b1": 0, "b2": 2, "jtype": joint_types[0], "frame": np.eye(3)},
        {"name": "A",  "pos": pts["A"],  "b1": 2, "b2": 3, "jtype": joint_types[1], "frame": np.eye(3)},
        {"name": "B",  "pos": pts["B"],  "b1": 3, "b2": 4, "jtype": joint_types[2], "frame": np.column_stack([x_b, y_b, z_b])},
        {"name": "O4", "pos": pts["O4"], "b1": 4, "b2": 0, "jtype": joint_types[3], "frame": np.eye(3)},
    ]

    cols, stiffnesses, labels = [], [], []
    for j in joint_defs:
        ex, ey, ez = j["frame"][:, 0], j["frame"][:, 1], j["frame"][:, 2]
        wrenches = []
        if j["jtype"] == "R":
            wrenches = [
                (ex, False, k_trans, f"{j['name']}_Fx"),
                (ey, False, k_trans, f"{j['name']}_Fy"),
                (ez, False, k_trans, f"{j['name']}_Fz"),
                (ex, True,  k_rot,   f"{j['name']}_Mx"),
                (ey, True,  k_rot,   f"{j['name']}_My"),
            ]
        elif j["jtype"] == "C":
            wrenches = [
                (ex, False, k_trans, f"{j['name']}_Fx"),
                (ey, False, k_trans, f"{j['name']}_Fy"),
                (ex, True,  k_rot,   f"{j['name']}_Mx"),
                (ey, True,  k_rot,   f"{j['name']}_My"),
            ]
        elif j["jtype"] == "S":
            wrenches = [
                (ex, False, k_trans, f"{j['name']}_Fx"),
                (ey, False, k_trans, f"{j['name']}_Fy"),
                (ez, False, k_trans, f"{j['name']}_Fz"),
            ]
        else:
            raise ValueError(f"Unsupported joint type: {j['jtype']}")

        for axis, is_mom, k_val, lbl in wrenches:
            col = np.zeros(n_dof)
            if j["b2"] in dof_map:
                idx = dof_map[j["b2"]]
                col[idx : idx + 6] += wrench_column(j["pos"], bodies[j["b2"]]["com"], axis, is_mom)
            if j["b1"] in dof_map:
                idx = dof_map[j["b1"]]
                col[idx : idx + 6] -= wrench_column(j["pos"], bodies[j["b1"]]["com"], axis, is_mom)
            cols.append(col)
            stiffnesses.append(k_val)
            labels.append(lbl)

    if lock_crank:
        col = np.zeros(n_dof)
        col[dof_map[2] : dof_map[2] + 6] = wrench_column(pts["O2"], bodies[2]["com"], [0, 0, 1], is_moment=True)
        cols.append(col)
        stiffnesses.append(k_lock)
        labels.append("T_in_O2_Mz")

    A = np.column_stack(cols)
    Ke = np.diag(stiffnesses)

    m_diag = []
    for bid in body_ids:
        m = bodies[bid]["mass"]
        I = bodies[bid]["inertia"]
        m_diag.extend([m, m, m, I[0], I[1], I[2]])
    M_global = np.diag(m_diag)

    return A, Ke, M_global, labels, pts, bodies, dof_map


def diagnose_and_solve_static(
    joint_types=("R", "R", "R", "R"),
    lock_crank=True,
    tilt_deg_b=0.0,
    k_trans=1e8,
    k_rot=1e5,
    k_lock=1e6,
    geometry=None,
    masses=None,
    inertias=None,
    external_load=(0.0, -100.0, 0.0),
):
    """Step 1: Constraint-Design diagnostics, locked static solve, and modal check."""
    A, Ke, M_global, labels, pts, bodies, dof_map = build_four_bar_system(
        joint_types=joint_types,
        lock_crank=lock_crank,
        tilt_rad_joint_b=np.deg2rad(tilt_deg_b),
        k_trans=k_trans,
        k_rot=k_rot,
        k_lock=k_lock,
        geometry=geometry,
        masses=masses,
        inertias=inertias,
    )
    n_dof, n_con = A.shape
    rank = np.linalg.matrix_rank(A, tol=1e-7)
    mobility = n_dof - rank
    over_constraint = n_con - rank

    print(f"=== Joints={joint_types} | lock_crank={lock_crank} | tilt_B={tilt_deg_b:.2f} deg ===")
    print(f"N_dof={n_dof}, N_con={n_con}, rank={rank} -> Mobility M={mobility}, Over-constraint H={over_constraint}")

    if mobility > 0:
        kin_modes = null_space(A.T)
        if abs(kin_modes[5, 0]) > 1e-12:
            mode = kin_modes[:, 0] / kin_modes[5, 0]
            print(f"Instantaneous velocity ratios (omega_2=1): omega_3={mode[11]:.4f}, omega_4={mode[17]:.4f}")

    if mobility == 0:
        w_ext = np.zeros(n_dof)
        w_ext[dof_map[4] : dof_map[4] + 6] = wrench_column(
            pts["B"], bodies[4]["com"], external_load, is_moment=False
        )
        K_global = A @ Ke @ A.T
        u_static = np.linalg.solve(K_global, w_ext)
        f_internal = Ke @ A.T @ u_static

        parasitic_names = {"A_Fz", "A_Mx", "A_My", "B_Fz", "B_Mx", "B_My", "O4_Fz", "O4_Mx", "O4_My"}
        parasitic_vals = {lbl: val for lbl, val in zip(labels, f_internal) if lbl in parasitic_names}
        print("Key loads:", {lbl: round(float(val), 2) for lbl, val in zip(labels, f_internal) if abs(val) > 1e-2})
        print("Out-of-plane parasitic loads:", {k: round(float(v), 4) for k, v in parasitic_vals.items()})

        eigvals, _ = eigh(K_global, M_global)
        freqs_hz = np.sqrt(np.maximum(eigvals, 0.0)) / (2.0 * np.pi)
        print(f"First 3 natural frequencies (Hz): {np.round(freqs_hz[:3], 2)}")


def solve_full_cycle_and_newmark(omega_2=10.0, n_steps=360, damping_ratio=0.02):
    """
    Step 2: Full 360-degree planar loop-closure kinematics with warm-started Newton-Raphson
    (plus Grashof/branch check) and Newmark-Beta time-stepping for vertical/rotational load.
    """
    L1 = 0.300
    L2 = 0.100
    L3 = np.hypot(0.250, 0.050)
    L4 = np.hypot(-0.050, 0.150)

    # Grashof check: s + l vs p + q
    lengths = sorted([L1, L2, L3, L4])
    is_grashof = (lengths[0] + lengths[3]) <= (lengths[1] + lengths[2])
    print(f"=== Full-Cycle Kinematics & Newmark-Beta (Grashof={is_grashof}, omega_2={omega_2} rad/s) ===")

    # Initial angles from baseline geometry: O2->A=(0,0.1), A->B=(0.25,0.05), B->O4=(0.05,-0.15)
    theta2_0 = np.pi / 2.0
    theta3_0 = np.arctan2(0.05, 0.25)
    theta4_0 = np.arctan2(-0.15, 0.05)

    theta2_grid = np.linspace(0.0, 2.0 * np.pi, n_steps, endpoint=False)
    # Shift so starting point matches theta2_0 cleanly
    order = np.argsort(np.abs((theta2_grid - theta2_0 + np.pi) % (2 * np.pi) - np.pi))
    start_idx = int(order[0])

    q_sol = np.zeros((n_steps, 2))  # [theta3, theta4]
    q_curr = np.array([theta3_0, theta4_0])

    # Solve forward and backward from start_idx using warm starts
    for direction in (1, -1):
        q_prev = q_curr.copy()
        for k in range(1, n_steps // 2 + 2):
            idx = (start_idx + direction * k) % n_steps
            th2 = theta2_grid[idx]

            def residual(q):
                th3, th4 = q
                rx = L2 * np.cos(th2) + L3 * np.cos(th3) - L4 * np.cos(th4) - L1
                ry = L2 * np.sin(th2) + L3 * np.sin(th3) - L4 * np.sin(th4)
                return np.array([rx, ry])

            res = least_squares(residual, q_prev, method="lm", ftol=1e-12, xtol=1e-12, gtol=1e-12)
            if not res.success:
                raise RuntimeError(f"Loop closure failed at theta2={np.rad2deg(th2):.1f} deg: {res.message}")
            q_sol[idx] = res.x
            q_prev = res.x

    q_sol[start_idx] = q_curr

    # Newmark-Beta (constant average acceleration: gamma=0.5, beta=0.25) on locked/quasi-static
    # vertical heave mode u_y (m) at Joint B with lumped effective mass m_eff = 1.2 kg and stiffness k_eff = 1e6 N/m
    dt = (2.0 * np.pi / omega_2) / n_steps
    m_eff = 1.2
    k_eff = 1e6
    wn = np.sqrt(k_eff / m_eff)
    c_eff = 2.0 * damping_ratio * wn * m_eff

    gamma, beta = 0.5, 0.25
    u = np.zeros(n_steps)
    v = np.zeros(n_steps)
    a = np.zeros(n_steps)

    # Harmonic load Fy(t) = -100 * sin(omega_2 * t)
    t_grid = theta2_grid / omega_2
    f_ext = -100.0 * np.sin(omega_2 * t_grid)
    a[0] = f_ext[0] / m_eff

    k_eff_nb = k_eff + gamma * c_eff / (beta * dt) + m_eff / (beta * dt**2)
    for i in range(n_steps - 1):
        rhs = (
            f_ext[i + 1]
            + m_eff * (u[i] / (beta * dt**2) + v[i] / (beta * dt) + (1.0 / (2.0 * beta) - 1.0) * a[i])
            + c_eff * (
                gamma * u[i] / (beta * dt)
                + (gamma / beta - 1.0) * v[i]
                + dt * (gamma / (2.0 * beta) - 1.0) * a[i]
            )
        )
        u_next = rhs / k_eff_nb
        a_next = (u_next - u[i]) / (beta * dt**2) - v[i] / (beta * dt) - (1.0 / (2.0 * beta) - 1.0) * a[i]
        v_next = v[i] + dt * ((1.0 - gamma) * a[i] + gamma * a_next)
        u[i + 1], v[i + 1], a[i + 1] = u_next, v_next, a_next

    print(f"Theta3 range (deg): [{np.rad2deg(q_sol[:, 0].min()):.2f}, {np.rad2deg(q_sol[:, 0].max()):.2f}]")
    print(f"Theta4 range (deg): [{np.rad2deg(q_sol[:, 1].min()):.2f}, {np.rad2deg(q_sol[:, 1].max()):.2f}]")
    print(f"Peak Newmark displacement |u_y|_max = {np.max(np.abs(u)) * 1e3:.4f} mm, |a_y|_max = {np.max(np.abs(a)):.2f} m/s^2")


def parse_args():
    parser = argparse.ArgumentParser(description="Four-bar constraint-design solver")
    parser.add_argument("--config", help="Path to a JSON configuration file")
    parser.add_argument("--joint-types", default="R,R,R,R")
    parser.add_argument("--lock-crank", action="store_true")
    parser.add_argument("--tilt-deg-b", type=float, default=0.1)
    parser.add_argument("--k-trans", type=float, default=1e8)
    parser.add_argument("--k-rot", type=float, default=1e5)
    parser.add_argument("--k-lock", type=float, default=1e6)
    parser.add_argument("--load-x", type=float, default=0.0)
    parser.add_argument("--load-y", type=float, default=-100.0)
    parser.add_argument("--load-z", type=float, default=0.0)
    parser.add_argument("--omega-2", type=float, default=10.0)
    parser.add_argument("--n-steps", type=int, default=360)
    parser.add_argument("--damping-ratio", type=float, default=0.02)
    parser.add_argument("--body2-mass", type=float, default=0.5)
    parser.add_argument("--body3-mass", type=float, default=1.2)
    parser.add_argument("--body4-mass", type=float, default=0.8)
    parser.add_argument("--o2", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"))
    parser.add_argument("--a", nargs=3, type=float, default=[0.0, 0.1, 0.0], metavar=("X", "Y", "Z"))
    parser.add_argument("--b", nargs=3, type=float, default=[0.25, 0.15, 0.0], metavar=("X", "Y", "Z"))
    parser.add_argument("--o4", nargs=3, type=float, default=[0.3, 0.0, 0.0], metavar=("X", "Y", "Z"))
    parser.add_argument("--json", action="store_true", dest="json_output", help="Print machine-readable JSON")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as config_file:
            config = json.load(config_file)

    joint_types = tuple(str(v).upper() for v in config.get("joint_types", args.joint_types.split(",")))
    lock_crank = bool(config.get("lock_crank", args.lock_crank))
    tilt_deg_b = float(config.get("tilt_deg_b", args.tilt_deg_b))
    omega_2 = float(config.get("omega_2", args.omega_2))
    n_steps = int(config.get("n_steps", args.n_steps))
    damping_ratio = float(config.get("damping_ratio", args.damping_ratio))
    k_trans = float(config.get("k_trans", args.k_trans))
    k_rot = float(config.get("k_rot", args.k_rot))
    k_lock = float(config.get("k_lock", args.k_lock))
    load = tuple(float(v) for v in config.get("load", [args.load_x, args.load_y, args.load_z]))
    geometry = config.get("geometry", {
        "O2": args.o2,
        "A": args.a,
        "B": args.b,
        "O4": args.o4,
    })
    masses = {
        2: float(config.get("body2_mass", args.body2_mass)),
        3: float(config.get("body3_mass", args.body3_mass)),
        4: float(config.get("body4_mass", args.body4_mass)),
    }

    if args.json_output:
        A, Ke, M_global, labels, pts, bodies, dof_map = build_four_bar_system(
            joint_types=joint_types,
            lock_crank=lock_crank,
            tilt_rad_joint_b=np.deg2rad(tilt_deg_b),
            k_trans=k_trans,
            k_rot=k_rot,
            k_lock=k_lock,
            geometry=geometry,
            masses=masses,
        )
        rank = int(np.linalg.matrix_rank(A, tol=1e-7))
        mobility = int(A.shape[0] - rank)
        over_constraint = int(A.shape[1] - rank)
        print(json.dumps({
            "joint_types": joint_types,
            "lock_crank": lock_crank,
            "tilt_deg_b": tilt_deg_b,
            "omega_2": omega_2,
            "n_steps": n_steps,
            "damping_ratio": damping_ratio,
            "mobility": mobility,
            "over_constraint": over_constraint,
            "rank": rank,
            "ndof": A.shape[0],
            "nconstraints": A.shape[1],
        }))
    else:
        common = dict(
            k_trans=k_trans,
            k_rot=k_rot,
            k_lock=k_lock,
            geometry=geometry,
            masses=masses,
            external_load=load,
        )
        diagnose_and_solve_static(
            joint_types=joint_types,
            lock_crank=lock_crank,
            tilt_deg_b=tilt_deg_b,
            **common,
        )
        print()
        solve_full_cycle_and_newmark(omega_2=omega_2, n_steps=n_steps, damping_ratio=damping_ratio)
    # 1. Baseline 4R loop (unconstrained mobility M=1, over-constraint H=3)
    diagnose_and_solve_static(joint_types=("R", "R", "R", "R"), lock_crank=False)
    print()

    # 2. Locked 4R with 0.1 deg out-of-plane tilt at Joint B (shows parasitic Mx/My/Fz)
    diagnose_and_solve_static(joint_types=("R", "R", "R", "R"), lock_crank=True, tilt_deg_b=0.1)
    print()

    # 3. Exact-constraint redesign: replace two R joints with S joints (H drops from 3 to 0)
    diagnose_and_solve_static(joint_types=("R", "S", "S", "R"), lock_crank=True, tilt_deg_b=0.1)
    print()

    # 4. Full 360-deg loop closure + Newmark-Beta transient response
    solve_full_cycle_and_newmark(omega_2=10.0, n_steps=360)
