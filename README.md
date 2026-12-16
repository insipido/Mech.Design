# Mech.Design - Four-Bar Engineering Solver

The application provides a Python/SciPy engineering solver, HTTP API and Three.js interface for planar four-bar mechanisms.

## Dependencies

- Python 3.10+
- NumPy
- SciPy

```bash
python -m pip install numpy scipy
```

## Start

```bash
cd /workspaces/Mech.Design
python server.py --host 127.0.0.1 --port 4173
```

Open `http://127.0.0.1:4173/`.

## Solver CLI

```bash
python four_bar_cd_solver.py --json
```

The CLI is a constraint-summary interface. The complete API is authoritative.

## Tests

```bash
python -m unittest discover -v
python -m unittest -v test_solver.py
```

The suite contains 14 unit/API tests covering geometry, exact circle intersections, branch construction, loop closure, constraint rank, joint axes, modal solving, dynamic parameter sensitivity and structured API errors.

## API

`POST /api/solve`

Coordinate mode:

```json
{
  "geometry_mode": "coordinates",
  "o2": [0, 0, 0],
  "a": [0, 0.1, 0],
  "b": [0.25, 0.15, 0],
  "o4": [0.3, 0, 0],
  "joint_types": ["R", "R", "R", "R"],
  "joint_axes": {
    "O2": [0, 0, 1],
    "A": [0, 0, 1],
    "B": [0, 0, 1],
    "O4": [0, 0, 1]
  },
  "lock_crank": false,
  "n_steps": 360
}
```

Length mode additionally accepts `l1`, `l2`, `l3`, `l4`, `crank_angle_deg`, `branch` (`open` or `crossed`) and `plane` (`XY`, `XZ`, or `YZ`).

The response contains:

- Validated joint geometry and calculated SI-unit link lengths
- Constraint singular values, rank, mobility and redundancy
- Planar kinematics, loop residual, angles, derivatives and transmission angle
- Symmetric generalized modal frequencies
- Locked static displacement and actuator reaction information
- A clearly labelled SDOF Newmark-Beta oscillator
- Structured warning/error information

## Numerical assumptions

- Internal geometry is metres.
- Planar kinematics are exact circle-intersection solutions.
- Loop closure tolerance is `1e-8 m`.
- Rank tolerance is `max(A.shape) * eps * max(1, max(singular_value))`.
- Natural frequencies use `K phi = omega^2 M phi`.
- The SDOF dynamics result is not a full multibody mechanism response.
- Spatial joint coordinates and incompatible joint axes disable planar cycle animation and are not fabricated.

## Known limitations

- Full 3D spatial kinematics and multibody dynamics are not implemented.
- Browser controls are live and connected to the API, but a Playwright executable is not included in this repository.
- Static and modal matrices use the original six-DOF-per-link stiffness model; reactions should be interpreted under that compliant model.
