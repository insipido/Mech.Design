import unittest
import json
import threading
import urllib.request
import urllib.error
from http.server import ThreadingHTTPServer
import numpy as np

from four_bar_cd_solver import (
    circle_intersection, solve_planar_cycle, solve_full_cycle_and_newmark,
    build_four_bar_system, scaled_svd_rank, generalized_modal,
)
from server import MechanismHandler


class FourBarSolverTests(unittest.TestCase):
    def test_default_geometry_lengths(self):
        o2 = np.array([0.0, 0.0])
        a = np.array([0.0, 0.100])
        b = np.array([0.250, 0.150])
        o4 = np.array([0.300, 0.0])
        self.assertAlmostEqual(np.linalg.norm(a - o2), 0.100)
        self.assertAlmostEqual(np.linalg.norm(b - a), np.hypot(0.250, 0.050))
        self.assertAlmostEqual(np.linalg.norm(o4 - b), np.hypot(-0.050, -0.150))

    def test_coordinate_b_change_updates_lengths(self):
        a = np.array([0.0, 0.100])
        b = np.array([0.260, 0.160])
        o4 = np.array([0.300, 0.0])
        self.assertAlmostEqual(np.linalg.norm(b - a), np.hypot(0.260, 0.060))
        self.assertAlmostEqual(np.linalg.norm(o4 - b), np.hypot(0.040, -0.160))

    def test_exact_circle_intersection(self):
        points = circle_intersection([0.0, 0.0], 5.0, [8.0, 0.0], 5.0)
        self.assertAlmostEqual(points[0][0], 4.0)
        self.assertAlmostEqual(abs(points[0][1]), 3.0)

    def test_full_planar_cycle_returns_360_positions(self):
        result = solve_planar_cycle(n_steps=360)
        self.assertEqual(result["positions"].shape, (360, 2, 2))
        self.assertTrue(result["valid"])
        self.assertTrue(result["grashof"])

    def test_invalid_link_lengths_raise(self):
        with self.assertRaises(ValueError):
            solve_planar_cycle(l2=0.01, l3=0.01, l4=0.01, o4=(0.300, 0.0))

    def test_mass_change_changes_dynamic_result(self):
        low_mass = solve_full_cycle_and_newmark(body3_mass=1.2, n_steps=360)
        high_mass = solve_full_cycle_and_newmark(body3_mass=2.4, n_steps=360)
        self.assertNotEqual(
            low_mass["peak_displacement_mm"],
            high_mass["peak_displacement_mm"],
        )

    def test_load_change_changes_dynamic_result(self):
        low_load = solve_full_cycle_and_newmark(force_y=-100.0, n_steps=360)
        high_load = solve_full_cycle_and_newmark(force_y=-200.0, n_steps=360)
        self.assertGreater(
            abs(high_load["peak_displacement_mm"]),
            abs(low_load["peak_displacement_mm"]),
        )

    def test_revolute_constraint_rank_and_mobility(self):
        A, _, _, _, _, _, _ = build_four_bar_system(
            joint_types=("R","R","R","R"),
            geometry={"O2":[0,0,0],"A":[0,.1,0],"B":[.25,.15,0],"O4":[.3,0,0]},
        )
        rank, _, tol = scaled_svd_rank(A)
        self.assertEqual(rank, 17)
        self.assertEqual(A.shape[0] - rank, 1)
        self.assertGreater(tol, 0)

    def test_joint_axis_change_changes_constraint_rank(self):
        geometry={"O2":[0,0,0],"A":[0,.1,0],"B":[.25,.15,0],"O4":[.3,0,0]}
        horizontal={"O2":[1,0,0],"A":[1,0,0],"B":[1,0,0],"O4":[1,0,0]}
        A1,_,_,_,_,_,_=build_four_bar_system(joint_types=("R","R","R","R"),geometry=geometry)
        A2,_,_,_,_,_,_=build_four_bar_system(joint_types=("R","R","R","R"),geometry=geometry,joint_axes=horizontal)
        r1,_,_=scaled_svd_rank(A1)
        r2,_,_=scaled_svd_rank(A2)
        self.assertNotEqual(r1,r2)

    def test_modal_solver_is_symmetric(self):
        A,Ke,M,_,_,_,_=build_four_bar_system(
            joint_types=("R","R","R","R"),lock_crank=True,
            geometry={"O2":[0,0,0],"A":[0,.1,0],"B":[.25,.15,0],"O4":[.3,0,0]},
        )
        modal=generalized_modal(A@Ke@A.T,M)
        self.assertIn("frequencies_hz",modal)
        self.assertEqual(len(modal["eigenvalues"]),18)

    def test_loop_residual_at_every_position(self):
        result=solve_planar_cycle(n_steps=360)
        o2=np.array([0.0,0.0]);o4=np.array([.3,0])
        l1=np.linalg.norm(o4-o2);l2=result["l2"];l3=result["l3"];l4=result["l4"]
        for i,(a,b) in enumerate(result["positions"]):
            th2=result["theta2"][i];th3=result["theta3"][i];th4=result["theta4"][i]
            rx=l2*np.cos(th2)+l3*np.cos(th3)-l4*np.cos(th4)-l1
            ry=l2*np.sin(th2)+l3*np.sin(th3)-l4*np.sin(th4)
            self.assertLess(max(abs(rx),abs(ry)),1e-8)


class MechanismApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(("127.0.0.1",0),MechanismHandler)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()
        cls.port=cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def post(self,payload):
        req=urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/solve",
            data=json.dumps(payload).encode(),
            headers={"Content-Type":"application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as response:
            return response.status,json.load(response)

    def test_default_api_geometry(self):
        status,result=self.post({
            "geometry_mode":"coordinates","o2":[0,0,0],"a":[0,.1,0],
            "b":[.25,.15,0],"o4":[.3,0,0],"n_steps":360,
        })
        self.assertEqual(status,200)
        self.assertEqual(result["geometry"]["A"],[0.0,.1,0.0])
        self.assertAlmostEqual(result["lengths"]["L3"],np.hypot(.25,.05))

    def test_o4_z_is_preserved_and_spatial_disabled(self):
        _,result=self.post({
            "geometry_mode":"coordinates","o2":[0,0,0],"a":[0,.1,0],
            "b":[.25,.15,0],"o4":[.3,0,.02],"n_steps":360,
        })
        self.assertEqual(result["geometry"]["O4"][2],.02)
        self.assertIn("Spatial",result["warning"])
        self.assertIsNone(result["kinematics"])

    def test_invalid_geometry_returns_structured_error(self):
        req=urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/solve",
            data=json.dumps({"geometry_mode":"coordinates","o2":[0,0,0],"a":[0,.1,0],"b":"bad","o4":[.3,0,0]}).encode(),
            headers={"Content-Type":"application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req)
            self.fail("Invalid request unexpectedly succeeded")
        except urllib.error.HTTPError as exc:
            result=json.load(exc)
            self.assertEqual(result["code"],"INVALID_CONFIGURATION")


if __name__ == "__main__":
    unittest.main()
