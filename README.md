# Four-Bar Mechanism Solver

The application uses a Python backend as the authoritative source for four-bar geometry and planar kinematics. The browser sends input parameters to the API and renders the validated joint coordinates returned by the solver.

## Requirements and installation

- Python 3.10+
- NumPy
- SciPy

```bash
python -m pip install numpy scipy
```

## Start the application

```bash
python server.py --host 127.0.0.1 --port 4173
```

Open <http://127.0.0.1:4173/>.

The default coordinate-mode geometry is in millimetres in the interface and metres in the API:

- O2 = (0, 0, 0)
- A = (0, 100, 0)
- B = (250, 150, 0)
- O4 = (300, 0, 0)
- Initial crank angle = 90 degrees
- Applied force = (0, -100, 0) N

In coordinate mode, all four link lengths are calculated from the supplied three-dimensional joint positions. In length mode, the backend solves the initial circle intersection and maps the mechanism into the selected XY, XZ or YZ plane. Switching modes retains the current pose and frame when that pose is representable by the other mode.

## API

### `POST /api/solve`

The JSON request body accepts either coordinate or length geometry.

Coordinate mode:

```json
{
  "geometry_mode": "coordinates",
  "o2": [0, 0, 0],
  "a": [0, 0.1, 0],
  "b": [0.25, 0.15, 0],
  "o4": [0.3, 0, 0],
  "omega_2": 10,
  "n_steps": 360,
  "joint_types": ["R", "R", "R", "R"],
  "load": [0, -100, 0]
}
```

Length mode:

```json
{
  "geometry_mode": "lengths",
  "l1": 0.3,
  "l2": 0.1,
  "l3": 0.25495097567963926,
  "l4": 0.15811388300841897,
  "crank_angle_deg": 90,
  "branch": "open",
  "plane": "XY"
}
```

The optional `geometry_frame` object (`origin`, `e1`, and `e2` vectors) lets a mode switch preserve a translated or rotated planar pose. Its basis vectors must be unit length and orthogonal.

The response includes:

- The validated `geometry`, exact 3D `lengths`, and `geometry_frame`.
- A measured maximum loop-closure residual in metres.
- Kinematic `positions` as global XYZ coordinates for A and B at each sample. `position_format` documents this shape.
- A `warning` and `kinematics: null` when coordinates are noncoplanar, joints do not support the planar model, or a full crank cycle is unavailable. The supplied 3D geometry and true 3D lengths are still returned.
- Constraint, modal and static results where their current simplified models permit.
- The clearly labelled equivalent-SDOF Newmark-Beta result (not full multibody dynamics).

Invalid JSON or inputs return HTTP 400 with a structured object, for example:

```json
{
  "error": "L2 must be at least 1e-06.",
  "code": "INVALID_CONFIGURATION"
}
```

Unknown API paths return HTTP 404. Unexpected solver failures return HTTP 500 with `code: "SOLVER_FAILURE"`.

### `POST /api/pose`

The browser uses this endpoint to solve the exact current crank angle for each rendered animation pose. It accepts a length-mode request with `l1`–`l4`, `crank_angle_deg`, `branch`, `plane`, and optional `geometry_frame`, `joint_types`, and `joint_axes`. It returns authoritative XYZ joint coordinates, measured link lengths, loop-closure residual, maximum requested-length error, and the kinematic Jacobian condition number. The endpoint rejects incompatible axes, invalid geometry, and singular or ill-conditioned poses with structured HTTP 400 errors; the frontend also checks the returned residual and length errors against `1e-8 m` before rendering.

Animation interpolates crank angle using elapsed wall-clock simulation time and solves each pose through `/api/pose`; it does not interpolate joint coordinates. Only the newest queued pose is solved after an in-flight request, and geometry updates invalidate stale pose responses.

## Numerical conventions and validation

- SI units are used internally and at the API boundary.
- Link lengths are positive, finite, full 3D Euclidean distances.
- The closure check uses the actual O2-to-O4 displacement and reports the measured maximum residual; the acceptance tolerance is `1e-8 m`.
- Planar coordinates are solved in a local orthonormal frame and mapped back to global XYZ.
- Full-cycle animation is disabled if the geometry is not coplanar, the joints are not four revolute joints, joint axes are not parallel to the plane normal, or the selected branch cannot complete the sampled revolution.
- Exact per-angle animation rejects poses with Jacobian condition number at or above `1e12`; this is a guard against animating through singular configurations, not a general numerical-conditioning analysis.
- Joint-axis reference frames are constructed as orthonormal right-handed bases.
- The period is `2*pi/omega_2`; for 10 rad/s it is approximately `0.62831853 s`.
- Link masses must be positive and finite. Inertia tensors must be finite, symmetric and positive semidefinite. Stiffness and axis vectors are validated.
- Constraint rank uses characteristic-length rotational scaling followed by column normalization; rank is distinct from finite mechanism mobility.
- Modal eigenvalues are reported as numerical computation only. Negative eigenvalues are marked unstable and never converted to valid frequencies.
- Static displacements and reactions use the explicit penalty-compliance model and are labelled approximate until independently validated.
- For every rigid body, the generalized mass block is [mI(3) 0; 0 I(3)], where I is the full 3x3 inertia tensor about the body center of mass. Off-diagonal inertia terms are retained.
- Static displacement is reported separately: translational vectors and norm in metres/mm, and rotational vectors and norm in radians/degrees. These quantities never share a norm or unit.
- The static stiffness model uses each body's 3 translation and 3 small-rotation degrees of freedom in this order: body 2 translation/rotation, body 3 translation/rotation, body 4 translation/rotation.
- `a_linear_m_s` and `b_linear_m_s` are retained as deprecated aliases for joint linear acceleration. Use `a_linear_acceleration_m_s2` and `b_linear_acceleration_m_s2` for the correctly named SI quantity.

## Tests

Run the unit and API integration suite:

```bash
python -m unittest -v test_solver.py
```

The automated browser suite uses Playwright and Chromium:

```bash
python -m pip install playwright
python -m playwright install chromium
python -m unittest -v test_browser.py
```

On Linux systems missing Chromium libraries, install the browser dependencies with `python -m playwright install-deps chromium`. The browser suite starts and stops its own local server and checks startup, default geometry, coordinate/length mode switching, geometry and axis/plane inputs, invalid configurations, slider/animation controls, camera controls, rapid updates, console errors, exact pose responses, animation rate, and duplicate animation-frame scheduling. It requires network access to the pinned Three.js CDN module.

Run both suites together:

```bash
python -m unittest discover -v
```

The tests cover coordinate and length modes, exact default lengths, rotated/translated ground-link closure, XY/XZ/YZ local-plane equivalence, exact per-angle rigid-link lengths at different sample counts, singular pose rejection, crank-lock alignment with normalized O2 axes, animation period, mass/stiffness/input validation, and structured API errors.

### Latest exact-pose validation

The Chromium regression executes exact-pose checks at 0°, 45°, 90°, 90.37°, 137.25°, 180°, 270°, and 359.9° with cycle sample counts 30, 60, 360, and 720. The browser suite also tests delayed pose responses at 50 ms, 150 ms, and 300 ms, stale-response rejection, rapid geometry changes, Pause/Stop/Reset, clockwise and counter-clockwise motion, and duplicate animation-loop detection.

Verified in the Stage A/P1 regression run:

- 34 Python and API tests passed.
- 1 Playwright browser acceptance test passed.
- Maximum rendered-angle error: `0.000°`.
- Maximum link-length error: `1.943e-16 m`.
- Maximum loop-closure residual: `2.220e-16 m`.
- Maximum app animation-frame callbacks pending: `1`.
- Angular-rate measurements: 5 rad/s, 10 rad/s, and 20 rad/s.
- Browser Pose API requests: 85 in the recorded run.
- Superseded pose requests: 3.
- Stale responses rejected: 5.
- Average measured Pose API latency: `18.673 ms`.

These measurements describe the current Chromium environment; API latency and rendered frame rate are not engineering tolerances. Exact rendered poses remain governed by the `0.01°`, `1e-8 m` length, and `1e-8 m` closure tolerances.

Git implementation commit: `47501e0b3c510203eddc7a4f09b0b59246d5bf57`.

## Limitations and issue register

Full spatial mechanism kinematics and animation, full multibody dynamics, validated joint reactions, and advanced engineering visualization remain unsupported. Spatial/noncoplanar inputs are reported rather than animated with fabricated positions.

P1 correction status:

| Issue | Status | Notes |
|---|---|---|
| P1-01 | RESOLVED | Constraint rank applies characteristic-length rotational scaling, then column normalization. |
| P1-02 | RESOLVED | Complete 3×3 inertia tensors are retained in six-degree-of-freedom body mass blocks. |
| P1-03 | RESOLVED | Translation and rotation displacement units and individual body components are separate. |
| P1-04 | PARTIALLY RESOLVED | Compliance-model joint reactions and actuator torque are exposed; independent rigid-body reaction equilibrium remains incomplete. |
| P1-05 | PARTIALLY RESOLVED | Symmetric generalized modal solver includes negative, rigid, mass-condition and singular-mass checks; numerical and engineering status are separated. |
| P1-06 | PARTIALLY RESOLVED | SVD, Jacobian conditioning and cycle singularity checks are improved; independent toggle-position benchmarks remain. |

Previous issue register from `directions.txt`:

| Issue | Status | Notes |
|---|---|---|
| I-01 | RESOLVED | Browser module runtime and update defects corrected; browser evidence reported with this change. |
| I-02 | RESOLVED | Backend validates and returns the authoritative mechanism geometry. |
| I-03 | RESOLVED | Coordinate/length mode synchronization retains exact lengths and geometry frame. |
| I-04 | RESOLVED | Impossible length configurations return structured validation errors. |
| I-05 | RESOLVED | XYZ coordinates and 3D Euclidean lengths are preserved. |
| I-06 | RESOLVED | API validates numerical, geometry, joint and simulation inputs. |
| I-07 | PARTIALLY RESOLVED | Fixed branch selection is preserved by exact pose solving; continuous branch transition validation remains. |
| I-08 | RESOLVED | Constraint rank uses characteristic-length scaling, column normalization, and documented tolerance. |
| I-09 | PARTIALLY RESOLVED | Axis basis and compatibility checks corrected; broader P1 joint-axis analysis remains. |
| I-10 | PARTIALLY RESOLVED | Static locking, displacement units, separate residuals, and approximate joint reactions are implemented. |
| I-11 | RESOLVED | Translational and angular displacement are reported independently with SI and degree/mm conversions. |
| I-12 | PARTIALLY RESOLVED | Modal numerical status, negative eigenvalues and rigid modes are separated; independently solved benchmarks remain. |
| I-13 | PARTIALLY RESOLVED | Animation uses elapsed time and the initial-angle phase; broader P1 validation remains. |
| I-14 | PARTIALLY RESOLVED | Animated geometry and force arrows are reused; broader P1 renderer work remains. |
| I-15 | RESOLVED | Backend and interface expose masses and editable symmetric 3×3 inertia tensors. |
| I-16 | NOT STARTED | P2 analytical derivative work is outside P0 scope. |
| I-17 | NOT STARTED | P2 actuator-torque work is outside P0 scope. |
| I-18 | NOT STARTED | P2 multibody dynamics is outside P0 scope. |
| I-19 | NOT STARTED | P2 CAD-style visualization is outside P0 scope. |
| I-20 | PARTIALLY RESOLVED | Selectable kinematic plots and animation cursor are implemented; reaction/dynamics graph datasets remain limited. |
| I-21 | RESOLVED | Focused Python/API tests and browser acceptance checks executed. |
| I-22 | PARTIALLY RESOLVED | P0 behavior, API, numerical conventions and limitations documented; P1/P2 documentation remains. |
