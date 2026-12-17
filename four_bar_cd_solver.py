import argparse
import json
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigvalsh


RANK_EPS = 1e-10


@dataclass(frozen=True)
class PlanarMechanism:
    o2: np.ndarray
    o4: np.ndarray
    l1: float
    l2: float
    l3: float
    l4: float
    crank_angle_deg: float
    branch: str


def _finite_vector(value, length, name):
    arr = np.asarray(value, dtype=float)
    if arr.shape != (length,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain {length} finite numbers.")
    return arr


def circle_intersection(p0, r0, p1, r1, tolerance=1e-10):
    p0 = _finite_vector(p0, 2, "p0")
    p1 = _finite_vector(p1, 2, "p1")
    if not np.isfinite(r0) or r0 < 0 or not np.isfinite(r1) or r1 < 0:
        raise ValueError("Circle radii must be finite and nonnegative.")
    d_vec = p1 - p0
    d = float(np.linalg.norm(d_vec))
    if d <= tolerance:
        if abs(r0 - r1) <= tolerance:
            raise ValueError("Coincident circles have infinitely many intersections.")
        raise ValueError("Circle centers cannot coincide.")
    if d > r0 + r1 + tolerance or d < abs(r0 - r1) - tolerance:
        raise ValueError("Link lengths do not define a valid planar assembly.")

    a = (r0 * r0 - r1 * r1 + d * d) / (2.0 * d)
    h_sq = r0 * r0 - a * a
    if abs(h_sq) <= tolerance * max(r0, r1, d):
        h_sq = 0.0
    h = float(np.sqrt(max(h_sq, 0.0)))
    midpoint = p0 + a * d_vec / d
    perpendicular = np.array([-d_vec[1], d_vec[0]]) / d
    points = (midpoint + h * perpendicular, midpoint - h * perpendicular)
    return points


def grashof_lengths(l1, l2, l3, l4):
    lengths = sorted([l1, l2, l3, l4])
    return bool(lengths[0] + lengths[3] <= lengths[1] + lengths[2])


def classify_branch(candidates, o2, o4, l2, l3, l4, theta2):
    a = np.asarray(o2) + l2 * np.array([np.cos(theta2), np.sin(theta2)])
    open_candidate = None
    crossed_candidate = None
    for b in candidates:
        theta3 = np.arctan2(b[1] - a[1], b[0] - a[0])
        theta4 = np.arctan2(b[1] - o4[1], b[0] - o4[0])
        coupler_vector = np.array([l3 * np.cos(theta3), l3 * np.sin(theta3)])
        rocker_vector = np.array([l4 * np.cos(theta4), l4 * np.sin(theta4)])
        coupler_cross = coupler_vector[0] * rocker_vector[1] - coupler_vector[1] * rocker_vector[0]
        if coupler_cross >= 0:
            open_candidate = b
        else:
            crossed_candidate = b
    return open_candidate, crossed_candidate


def solve_planar_pose(o2, o4, l2, l3, l4, crank_angle_deg, branch="open",
                      reject_singular=False, singular_condition_limit=1e12):
    o2 = _finite_vector(o2, 2, "o2")
    o4 = _finite_vector(o4, 2, "o4")
    lengths = np.asarray([l2, l3, l4], dtype=float)
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0):
        raise ValueError("L2, L3 and L4 must be positive and finite.")
    if not np.isfinite(crank_angle_deg):
        raise ValueError("Crank angle must be finite.")
    if branch not in ("open", "crossed"):
        raise ValueError("branch must be 'open' or 'crossed'.")
    if not np.isfinite(singular_condition_limit) or singular_condition_limit <= 1:
        raise ValueError("singular_condition_limit must be finite and greater than one.")
    theta2 = np.deg2rad(float(crank_angle_deg))
    a = o2 + l2 * np.array([np.cos(theta2), np.sin(theta2)])
    candidates = circle_intersection(a, l3, o4, l4)
    open_b, crossed_b = classify_branch(candidates, o2, o4, l2, l3, l4, theta2)
    b = open_b if branch == "open" else crossed_b
    if b is None:
        raise ValueError(f"No {branch} assembly exists at crank angle {crank_angle_deg:.9g} degrees.")
    theta3 = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
    theta4 = float(np.arctan2(b[1] - o4[1], b[0] - o4[0]))
    jacobian = np.array([
        [-l3 * np.sin(theta3), l4 * np.sin(theta4)],
        [l3 * np.cos(theta3), -l4 * np.cos(theta4)],
    ])
    condition = float(np.linalg.cond(jacobian))
    if reject_singular and (
        not np.isfinite(condition) or condition >= singular_condition_limit
    ):
        raise ValueError(
            f"Kinematic configuration is singular or ill-conditioned at "
            f"crank angle {crank_angle_deg:.9g} degrees."
        )
    residual = (
        a + l3 * np.array([np.cos(theta3), np.sin(theta3)])
        - o4 - l4 * np.array([np.cos(theta4), np.sin(theta4)])
    )
    return {
        "A": a,
        "B": b,
        "theta2": float(theta2),
        "theta3": theta3,
        "theta4": theta4,
        "loop_residual": float(np.linalg.norm(residual, ord=np.inf)),
        "jacobian_condition": condition,
    }


def solve_planar_cycle(o2=(0.0, 0.0), o4=(0.300, 0.0),
                       l2=0.100, l3=0.255, l4=0.158,
                       crank_angle_deg=90.0, branch="open", n_steps=360,
                       omega_2=10.0, crank_acceleration=0.0,
                       singular_condition_limit=1e12):
    o2 = _finite_vector(o2, 2, "o2")
    o4 = _finite_vector(o4, 2, "o4")
    values = np.asarray([l2, l3, l4], dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("L2, L3 and L4 must be positive and finite.")
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 30:
        raise ValueError("n_steps must be an integer at least 30.")
    if branch not in ("open", "crossed"):
        raise ValueError("branch must be 'open' or 'crossed'.")
    if not np.isfinite(crank_angle_deg):
        raise ValueError("Initial crank angle must be finite.")
    if not np.isfinite(omega_2) or omega_2 == 0:
        raise ValueError("omega_2 must be nonzero and finite.")
    if not np.isfinite(crank_acceleration):
        raise ValueError("crank_acceleration must be finite.")
    if not np.isfinite(singular_condition_limit) or singular_condition_limit <= 1:
        raise ValueError("singular_condition_limit must be finite and greater than one.")

    l1 = float(np.linalg.norm(o4 - o2))
    if l1 <= RANK_EPS:
        raise ValueError("Ground length L1 must be positive.")
    theta2_initial = np.deg2rad(float(crank_angle_deg))
    theta2 = theta2_initial + np.arange(n_steps) * (2.0 * np.pi / n_steps)

    positions = np.empty((n_steps, 2, 2), dtype=float)
    theta3 = np.empty(n_steps)
    theta4 = np.empty(n_steps)
    for i, angle in enumerate(theta2):
        pose = solve_planar_pose(
            o2, o4, l2, l3, l4, np.rad2deg(angle), branch,
            reject_singular=True,
            singular_condition_limit=singular_condition_limit,
        )
        a, selected = pose["A"], pose["B"]
        th3, th4 = pose["theta3"], pose["theta4"]
        if pose["loop_residual"] > 1e-8:
            raise ValueError("Four-bar loop closure residual exceeds 1e-8 m.")
        positions[i] = (a, selected)
        theta3[i], theta4[i] = th3, th4

    omega3 = np.empty(n_steps)
    omega4 = np.empty(n_steps)
    alpha3 = np.empty(n_steps)
    alpha4 = np.empty(n_steps)
    va = np.empty((n_steps, 2))
    vb = np.empty((n_steps, 2))
    aa = np.empty((n_steps, 2))
    ab = np.empty((n_steps, 2))
    transmission = np.empty(n_steps)
    jacobian_conditions = np.empty(n_steps)
    singular_indices = []

    for i in range(n_steps):
        angle = theta2[i]
        th3, th4 = theta3[i], theta4[i]
        jac = np.array([
            [-l3 * np.sin(th3), l4 * np.sin(th4)],
            [ l3 * np.cos(th3), -l4 * np.cos(th4)],
        ])
        jacobian_conditions[i] = float(np.linalg.cond(jac))
        if not np.isfinite(jacobian_conditions[i]) or jacobian_conditions[i] >= singular_condition_limit:
            singular_indices.append(i)
            raise ValueError(
                f"Kinematic configuration is singular or ill-conditioned at "
                f"crank angle {np.rad2deg(angle):.3f} degrees "
                f"(condition number {jacobian_conditions[i]:.3e})."
            )
        rhs = -l2 * omega_2 * np.array([-np.sin(angle), np.cos(angle)])
        try:
            qdot = np.linalg.solve(jac, rhs)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Kinematic configuration is singular at crank angle {np.rad2deg(angle):.3f} degrees.") from exc
        omega3[i], omega4[i] = qdot
        va[i] = l2 * omega_2 * np.array([-np.sin(angle), np.cos(angle)])
        vb[i] = va[i] + l3 * omega3[i] * np.array([-np.sin(th3), np.cos(th3)])
        aa[i] = l2 * (
            crank_acceleration * np.array([-np.sin(angle), np.cos(angle)]
            ) - omega_2 ** 2 * np.array([np.cos(angle), np.sin(angle)])
        )
        jac_dot = np.array([
            [-l3 * np.cos(th3) * omega3[i], l4 * np.cos(th4) * omega4[i]],
            [-l3 * np.sin(th3) * omega3[i], l4 * np.sin(th4) * omega4[i]],
        ])
        crank_acc = l2 * (
            crank_acceleration * np.array([-np.sin(angle), np.cos(angle)])
            - omega_2 ** 2 * np.array([np.cos(angle), np.sin(angle)])
        )
        qacc_rhs = -crank_acc - jac_dot @ qdot
        try:
            qacc = np.linalg.solve(jac, qacc_rhs)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Kinematic acceleration is singular at crank angle {np.rad2deg(angle):.3f} degrees.") from exc
        alpha3[i], alpha4[i] = qacc
        ab[i] = aa[i] + l3 * (
            alpha3[i] * np.array([-np.sin(th3), np.cos(th3)])
            - omega3[i] ** 2 * np.array([np.cos(th3), np.sin(th3)])
        )
        coupler = np.array([np.cos(th3), np.sin(th3)])
        rocker = np.array([o4[0] - positions[i, 1, 0], o4[1] - positions[i, 1, 1]])
        rocker_norm = np.linalg.norm(rocker)
        transmission[i] = 0.0 if rocker_norm <= RANK_EPS else np.degrees(
            np.arccos(np.clip(abs(np.dot(coupler, rocker) / (rocker_norm)), -1.0, 1.0))
        )

    loop_residual_max = max(
        float(np.linalg.norm(
            positions[i, 0]
            + l3 * np.array([np.cos(theta3[i]), np.sin(theta3[i])])
            - o4
            - l4 * np.array([np.cos(theta4[i]), np.sin(theta4[i])]),
            ord=np.inf,
        ))
        for i in range(n_steps)
    )
    return {
        "valid": True,
        "positions": positions,
        "l1": l1,
        "l2": l2,
        "l3": l3,
        "l4": l4,
        "grashof": grashof_lengths(l1, l2, l3, l4),
        "theta2": theta2,
        "theta3": theta3,
        "theta4": theta4,
        "omega2": np.full(n_steps, omega_2),
        "omega3": omega3,
        "omega4": omega4,
        "alpha2": np.full(n_steps, crank_acceleration),
        "alpha3": alpha3,
        "alpha4": alpha4,
        "va": va,
        "vb": vb,
        "aa": aa,
        "ab": ab,
        "transmission_angle": transmission,
        "jacobian_condition": jacobian_conditions,
        "singular_indices": singular_indices,
        "singular_condition_limit": float(singular_condition_limit),
        "loop_residual_max": loop_residual_max,
        "branch": branch,
    }


def wrench_column(pos, com, direction, is_moment=False):
    direction = _finite_vector(direction, 3, "wrench direction")
    norm = np.linalg.norm(direction)
    if norm <= RANK_EPS:
        raise ValueError("Direction vector cannot be zero.")
    unit = direction / norm
    if is_moment:
        return np.hstack([np.zeros(3), unit])
    r = _finite_vector(pos, 3, "position") - _finite_vector(com, 3, "center of mass")
    return np.hstack([unit, np.cross(r, unit)])


def orthonormal_reference_frame(axis):
    unit = _finite_vector(axis, 3, "joint axis")
    norm = float(np.linalg.norm(unit))
    if norm <= RANK_EPS:
        raise ValueError("Joint axis cannot be zero.")
    unit /= norm
    reference = np.eye(3)[int(np.argmin(np.abs(unit)))]
    ex = np.cross(reference, unit)
    ex /= np.linalg.norm(ex)
    ey = np.cross(unit, ex)
    ey /= np.linalg.norm(ey)
    return ex, ey, unit


def build_four_bar_system(joint_types=("R", "R", "R", "R"),
                          lock_crank=False, joint_axes=None,
                          k_trans=1e8, k_rot=1e5, k_lock=1e6,
                          geometry=None, masses=None, inertias=None):
    if len(joint_types) != 4 or any(t not in ("R", "C", "S") for t in joint_types):
        raise ValueError("joint_types must contain exactly four values from R, C or S.")
    geometry = geometry or {}
    pts = {
        "O2": _finite_vector(geometry.get("O2", [0, 0, 0]), 3, "O2"),
        "A": _finite_vector(geometry.get("A", [0, 0.1, 0]), 3, "A"),
        "B": _finite_vector(geometry.get("B", [0.25, 0.15, 0]), 3, "B"),
        "O4": _finite_vector(geometry.get("O4", [0.3, 0, 0]), 3, "O4"),
    }
    masses = masses or {}
    inertias = inertias or {}
    bodies = {}
    for bid, pair in ((2, ("O2", "A")), (3, ("A", "B")), (4, ("B", "O4"))):
        com = 0.5 * (pts[pair[0]] + pts[pair[1]])
        mass = float(masses.get(bid, {2: 0.5, 3: 1.2, 4: 0.8}[bid]))
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError(f"Body {bid} mass must be positive and finite.")
        inertia = np.asarray(inertias.get(bid, np.diag({2: [1e-4, 4.17e-4, 4.17e-4],
                                                        3: [1e-4, 6.50e-3, 6.50e-3],
                                                        4: [1e-4, 1.67e-3, 1.67e-3]}[bid])), dtype=float)
        if inertia.shape != (3,) and inertia.shape != (3, 3):
            raise ValueError(f"Body {bid} inertia must be a 3-vector or 3x3 tensor.")
        if inertia.shape == (3,):
            inertia = np.diag(inertia)
        if not np.all(np.isfinite(inertia)):
            raise ValueError(f"Body {bid} inertia contains nonfinite values.")
        if not np.allclose(inertia, inertia.T) or np.min(np.linalg.eigvalsh(inertia)) < 0:
            raise ValueError(f"Body {bid} inertia tensor must be symmetric positive semidefinite.")
        bodies[bid] = {"com": com, "mass": mass, "inertia": inertia}

    for name in ("k_trans", "k_rot", "k_lock"):
        value = {"k_trans": k_trans, "k_rot": k_rot, "k_lock": k_lock}[name]
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite.")

    dof_map = {2: 0, 3: 6, 4: 12}
    n_dof = 18
    joint_axes = joint_axes or {}
    joint_defs = [
        ("O2", pts["O2"], 0, 2, joint_types[0]),
        ("A", pts["A"], 2, 3, joint_types[1]),
        ("B", pts["B"], 3, 4, joint_types[2]),
        ("O4", pts["O4"], 4, 0, joint_types[3]),
    ]
    cols, stiffnesses, labels = [], [], []

    for name, pos, b1, b2, jtype in joint_defs:
        ex, ey, axis = orthonormal_reference_frame(
            joint_axes.get(name, [0.0, 0.0, 1.0])
        )
        if jtype == "R":
            axes = [(ex, False, k_trans, f"{name}_Fx"), (ey, False, k_trans, f"{name}_Fy"),
                    (axis, False, k_trans, f"{name}_Fz"), (ex, True, k_rot, f"{name}_Mx"),
                    (ey, True, k_rot, f"{name}_My")]
        elif jtype == "C":
            axes = [(ex, False, k_trans, f"{name}_Fx"), (ey, False, k_trans, f"{name}_Fy"),
                    (ex, True, k_rot, f"{name}_Mx"), (ey, True, k_rot, f"{name}_My")]
        else:
            axes = [(ex, False, k_trans, f"{name}_Fx"), (ey, False, k_trans, f"{name}_Fy"),
                    (axis, False, k_trans, f"{name}_Fz")]
        for direction, is_moment, stiffness, label in axes:
            col = np.zeros(n_dof)
            if b2 in dof_map:
                idx = dof_map[b2]
                col[idx:idx + 6] += wrench_column(pos, bodies[b2]["com"], direction, is_moment)
            if b1 in dof_map:
                idx = dof_map[b1]
                col[idx:idx + 6] -= wrench_column(pos, bodies[b1]["com"], direction, is_moment)
            cols.append(col)
            stiffnesses.append(stiffness)
            labels.append(label)

    if lock_crank:
        _, _, crank_axis = orthonormal_reference_frame(
            joint_axes.get("O2", [0.0, 0.0, 1.0])
        )
        col = np.zeros(n_dof)
        col[dof_map[2]:dof_map[2] + 6] = wrench_column(
            pts["O2"], bodies[2]["com"], crank_axis, True
        )
        cols.append(col)
        stiffnesses.append(k_lock)
        labels.append("T_in_O2_axis")

    A = np.column_stack(cols)
    Ke = np.diag(stiffnesses)
    M_global = np.zeros((n_dof, n_dof), dtype=float)
    for bid in (2, 3, 4):
        inertia = bodies[bid]["inertia"]
        mass = bodies[bid]["mass"]
        idx = dof_map[bid]
        M_global[idx:idx + 3, idx:idx + 3] = mass * np.eye(3)
        M_global[idx + 3:idx + 6, idx + 3:idx + 6] = inertia
    return A, Ke, M_global, labels, pts, bodies, dof_map


def scaled_svd_rank(A, characteristic_length=1.0):
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError("Constraint matrix must be two-dimensional.")
    if not np.isfinite(characteristic_length) or characteristic_length <= 0:
        raise ValueError("characteristic_length must be positive and finite.")
    scaled_A = A.copy()
    # Rows 3:6 of every 6-DOF body block are rotational coordinates.
    # Multiplying rotational rows by a characteristic length gives rotational
    # and translational generalized coordinates comparable units before rank.
    for start in range(0, scaled_A.shape[0], 6):
        scaled_A[start + 3:start + 6, :] *= characteristic_length
    # Scale constraint columns to unit Euclidean norm. This removes arbitrary
    # units and basis scaling without changing the matrix's subspace rank.
    column_norms = np.linalg.norm(scaled_A, axis=0)
    safe_norms = np.where(column_norms > np.finfo(float).eps, column_norms, 1.0)
    scaled_A = A / safe_norms
    singular_values = np.linalg.svd(scaled_A, compute_uv=False)
    scale = max(float(np.max(singular_values)) if singular_values.size else 0.0, 1.0)
    tol = max(scaled_A.shape) * np.finfo(float).eps * scale
    rank = int(np.count_nonzero(singular_values > tol))
    return rank, singular_values, tol


def generalized_modal(K, M):
    K = 0.5 * (K + K.T)
    M = 0.5 * (M + M.T)
    if not np.allclose(K, K.T, rtol=1e-9, atol=1e-12):
        raise ValueError("Global stiffness matrix is not symmetric.")
    if not np.allclose(M, M.T, rtol=1e-9, atol=1e-12):
        raise ValueError("Mass matrix is not symmetric.")
    mass_eigenvalues = np.linalg.eigvalsh(M)
    mass_scale = max(float(np.max(np.abs(mass_eigenvalues))), 1e-12)
    mass_tolerance = max(M.shape[0], 1) * np.finfo(float).eps * mass_scale
    if np.any(mass_eigenvalues < -mass_tolerance):
        raise ValueError("Mass matrix is negative definite.")
    if np.count_nonzero(mass_eigenvalues <= mass_tolerance):
        raise ValueError("Mass matrix is singular.")
    if np.linalg.cond(M) >= 1e12:
        raise ValueError("Mass matrix is ill-conditioned.")
    eigenvalues = eigvalsh(K, M, check_finite=True)
    eigenvalues = np.real(eigenvalues)
    stiffness_scale = max(float(np.max(np.abs(eigenvalues))), 1e-12)
    eigenvalue_tolerance = max(K.shape[0], 1) * np.finfo(float).eps * stiffness_scale
    negative = int(np.count_nonzero(eigenvalues < -eigenvalue_tolerance))
    rigid_count = int(np.count_nonzero(np.abs(eigenvalues) <= eigenvalue_tolerance))
    unstable = eigenvalues < -eigenvalue_tolerance
    usable = ~unstable
    frequency_values = [
        None if unstable[i] else float(np.sqrt(max(eigenvalues[i], 0.0)) / (2.0 * np.pi))
        for i in range(len(eigenvalues))
    ]
    return {
        "frequencies_hz": frequency_values,
        "rigid_body_modes": rigid_count,
        "eigenvalues": eigenvalues.tolist(),
        "negative_eigenvalues": negative,
        "eigenvalue_tolerance": float(eigenvalue_tolerance),
        "mass_condition_number": float(np.linalg.cond(M)),
        "status": "UNSTABLE" if negative else "COMPUTED",
        "engineering_validation": "NOT_INDEPENDENTLY_VALIDATED",
        "interpretation_warning":
            "Numerical eigenvalue computation only; not an independently validated mechanism model.",
    }


def solve_full_cycle_and_newmark(omega_2=10.0, n_steps=360, damping_ratio=0.02,
                                 o2=(0.0, 0.0), o4=(0.300, 0.0),
                                 l2=0.100, l3=0.255, l4=0.158,
                                 crank_angle_deg=90.0, branch="open",
                                 body3_mass=1.2, k_eff=1e6, force_y=-100.0):
    if not 0 <= damping_ratio <= 1:
        raise ValueError("damping_ratio must be between 0 and 1.")
    if body3_mass <= 0 or k_eff <= 0:
        raise ValueError("body3_mass and k_eff must be positive.")
    cycle = solve_planar_cycle(o2=o2, o4=o4, l2=l2, l3=l3, l4=l4,
                               crank_angle_deg=crank_angle_deg, branch=branch,
                               n_steps=n_steps, omega_2=omega_2)
    dt = cycle["l1"] * 0.0 + (2.0 * np.pi / omega_2) / n_steps
    wn = np.sqrt(k_eff / body3_mass)
    c_eff = 2.0 * damping_ratio * wn * body3_mass
    gamma, beta = 0.5, 0.25
    u = np.zeros(n_steps)
    v = np.zeros(n_steps)
    accel = np.zeros(n_steps)
    force = force_y * np.sin(omega_2 * np.arange(n_steps) * dt)
    accel[0] = (force[0] - c_eff * v[0] - k_eff * u[0]) / body3_mass
    k_eff_n = k_eff + gamma * c_eff / (beta * dt) + body3_mass / (beta * dt * dt)
    for i in range(n_steps - 1):
        rhs = (force[i + 1]
               + body3_mass * (u[i] / (beta * dt * dt) + v[i] / (beta * dt) + (1 / (2 * beta) - 1) * accel[i])
               + c_eff * (gamma * u[i] / (beta * dt) + (gamma / beta - 1) * v[i]
                          + dt * (gamma / (2 * beta) - 1) * accel[i]))
        u[i + 1] = rhs / k_eff_n
        accel[i + 1] = (u[i + 1] - u[i]) / (beta * dt * dt) - v[i] / (beta * dt) - (1 / (2 * beta) - 1) * accel[i]
        v[i + 1] = v[i] + dt * ((1 - gamma) * accel[i] + gamma * accel[i + 1])
    return {
        "model": "equivalent SDOF Newmark-Beta oscillator",
        "period_s": 2.0 * np.pi / omega_2,
        "peak_displacement_m": float(np.max(np.abs(u))),
        "peak_displacement_mm": float(np.max(np.abs(u)) * 1000),
        "peak_velocity_m_s": float(np.max(np.abs(v))),
        "peak_acceleration_m_s2": float(np.max(np.abs(accel))),
        "displacement_m": u.tolist(),
        "velocity_m_s": v.tolist(),
        "acceleration_m_s2": accel.tolist(),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Four-bar constraint-design solver")
    parser.add_argument("--config")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.config:
        with open(args.config, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    else:
        config = {}
    geometry = config.get("geometry", {
        "O2": [0, 0, 0], "A": [0, 0.1, 0], "B": [0.25, 0.15, 0], "O4": [0.3, 0, 0],
    })
    joint_types = tuple(config.get("joint_types", ["R", "R", "R", "R"]))
    A, Ke, M, labels, pts, bodies, dof_map = build_four_bar_system(
        joint_types=joint_types, lock_crank=bool(config.get("lock_crank", False)),
        joint_axes=config.get("joint_axes"),
        k_trans=float(config.get("k_trans", 1e8)),
        k_rot=float(config.get("k_rot", 1e5)),
        k_lock=float(config.get("k_lock", 1e6)),
        geometry=geometry,
        masses=config.get("masses"),
        inertias=config.get("inertias"),
    )
    rank, _, tol = scaled_svd_rank(A)
    mobility = A.shape[0] - rank
    redundancy = A.shape[1] - rank
    print(json.dumps({
        "mobility": mobility,
        "over_constraint": redundancy,
        "rank": rank,
        "rank_tolerance": tol,
        "ndof": A.shape[0],
        "nconstraints": A.shape[1],
    }, indent=2))
