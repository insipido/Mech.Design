import unittest
import json
import threading
import urllib.request
import urllib.error
from unittest.mock import patch
from http.server import ThreadingHTTPServer
import numpy as np

from four_bar_cd_solver import (
    circle_intersection, solve_planar_cycle, solve_full_cycle_and_newmark,
    build_four_bar_system, scaled_svd_rank, generalized_modal,
    orthonormal_reference_frame, solve_planar_pose,
)
from server import MechanismHandler, resolve_geometry_with_pose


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

    def test_rotated_translated_ground_vector_closes(self):
        phi = 0.37
        o2 = np.array([1.2, -0.7])
        o4 = o2 + 0.3 * np.array([np.cos(phi), np.sin(phi)])
        result = solve_planar_cycle(
            o2=o2, o4=o4, crank_angle_deg=np.rad2deg(phi) + 90,
            l3=np.hypot(.25, .05), l4=np.hypot(.05, .15),
            n_steps=360,
        )
        rotation = np.array([[np.cos(phi), -np.sin(phi)],
                             [np.sin(phi), np.cos(phi)]])
        expected_a = o2 + rotation @ np.array([0.0, .1])
        expected_b = o2 + rotation @ np.array([.25, .15])
        np.testing.assert_allclose(result["positions"][0, 0], expected_a, atol=1e-12)
        np.testing.assert_allclose(result["positions"][0, 1], expected_b, atol=1e-12)
        self.assertLessEqual(result["loop_residual_max"], 1e-8)

    def test_joint_axis_basis_is_orthonormal_for_arbitrary_directions(self):
        for axis in ([1, 0, 0], [0, 1, 0], [1, 2, 3], [-.3, .7, .2]):
            ex, ey, unit = orthonormal_reference_frame(axis)
            basis = np.column_stack((ex, ey, unit))
            np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-14)
            self.assertAlmostEqual(np.linalg.det(basis), 1.0, places=14)
        with self.assertRaisesRegex(ValueError, "cannot be zero"):
            orthonormal_reference_frame([0, 0, 0])

    def test_exact_pose_preserves_lengths_across_angles_and_step_counts(self):
        lengths=(.3,.1,np.hypot(.25,.05),np.hypot(.05,.15))
        for n_steps in (30,60,360,720):
            cycle=solve_planar_cycle(
                o2=(0,0),o4=(lengths[0],0),l2=lengths[1],
                l3=lengths[2],l4=lengths[3],n_steps=n_steps,
            )
            sample_angles=np.linspace(90,450,17,endpoint=False)
            for angle in sample_angles:
                pose=solve_planar_pose(
                    (0,0),(lengths[0],0),lengths[1],lengths[2],
                    lengths[3],angle,cycle["branch"],reject_singular=True,
                )
                a,b=pose["A"],pose["B"]
                actual=(np.linalg.norm(a),np.linalg.norm(b-a),
                        np.linalg.norm(np.array([lengths[0],0])-b))
                np.testing.assert_allclose(actual,lengths[1:],atol=1e-12,rtol=0)

    def test_api_pose_geometry_and_diagnostics_share_one_solver_result(self):
        config={
            "geometry_mode":"lengths","l1":.3,"l2":.1,
            "l3":np.hypot(.25,.05),"l4":np.hypot(.05,.15),
            "crank_angle_deg":137.25,"branch":"open",
        }
        with patch("server.solve_planar_pose",wraps=solve_planar_pose) as solver:
            geometry,pose=resolve_geometry_with_pose(config,reject_singular=True)
        self.assertEqual(solver.call_count,1)
        np.testing.assert_allclose(geometry["A"][:2],pose["A"],atol=1e-14)
        np.testing.assert_allclose(geometry["B"][:2],pose["B"],atol=1e-14)
        self.assertLessEqual(pose["loop_residual"],1e-12)
        self.assertTrue(np.isfinite(pose["jacobian_condition"]))

    def test_pose_solver_rejects_singular_configuration_for_animation(self):
        with self.assertRaisesRegex(ValueError,"singular or ill-conditioned"):
            solve_planar_pose((0,0),(.3,0),.1,.1,.1,0,"open",reject_singular=True)

    def test_crank_lock_uses_normalized_o2_axis_for_each_plane(self):
        cases=[
            ([0,0,4],{"O2":[0,0,0],"A":[0,.1,0],"B":[.25,.15,0],"O4":[.3,0,0]}),
            ([0,-1,0],{"O2":[0,0,0],"A":[0,0,.1],"B":[.25,0,.15],"O4":[.3,0,0]}),
            ([1,0,0],{"O2":[0,0,0],"A":[0,0,.1],"B":[0,.25,.15],"O4":[0,.3,0]}),
        ]
        for axis,geometry in cases:
            axes={name:axis for name in ("O2","A","B","O4")}
            matrix,*_=build_four_bar_system(
                lock_crank=True,joint_axes=axes,geometry=geometry,
            )
            lock_column=matrix[:,-1]
            np.testing.assert_allclose(
                lock_column[3:6],np.asarray(axis)/np.linalg.norm(axis),atol=1e-14
            )
            np.testing.assert_allclose(np.delete(lock_column,np.arange(3,6)),0,atol=1e-14)

    def test_full_inertia_tensor_is_preserved_in_global_mass_matrix(self):
        geometry={"O2":[0,0,0],"A":[0,.1,0],"B":[.25,.15,0],"O4":[.3,0,0]}
        diagonal={"2":np.diag([.001,.002,.003]),"3":np.diag([.004,.005,.006]),
                  "4":np.diag([.007,.008,.009])}
        offdiag={
            "2":np.array([[.001,.0002,.000],[.0002,.002,.0001],[.000,.0001,.003]]),
            "3":np.array([[.004,.0003,.000],[.0003,.005,.0002],[.000,.0002,.006]]),
            "4":np.array([[.007,.0004,.000],[.0004,.008,.0003],[.000,.0003,.009]]),
        }
        _,_,M1,_,_,_,_=build_four_bar_system(geometry=geometry,inertias={int(k):v for k,v in diagonal.items()})
        _,_,M2,_,_,_,_=build_four_bar_system(geometry=geometry,inertias={int(k):v for k,v in offdiag.items()})
        difference=M2-M1
        np.testing.assert_allclose(difference[3:6,3:6],offdiag["2"]-diagonal["2"],atol=1e-15)
        np.testing.assert_allclose(difference[9:12,9:12],offdiag["3"]-diagonal["3"],atol=1e-15)
        np.testing.assert_allclose(difference[15:18,15:18],offdiag["4"]-diagonal["4"],atol=1e-15)
        self.assertGreater(float(np.linalg.norm(difference)),0)

    def test_characteristic_length_scaling_preserves_rank(self):
        geometry={"O2":[0,0,0],"A":[0,.1,0],"B":[.25,.15,0],"O4":[.3,0,0]}
        A,*_=build_four_bar_system(joint_types=("R","R","R","R"),geometry=geometry)
        rank_01,_,tol_01=scaled_svd_rank(A,0.1)
        rank_03,_,tol_03=scaled_svd_rank(A,0.3)
        rank_default,_,_=scaled_svd_rank(A)
        self.assertEqual(rank_01,rank_03)
        self.assertEqual(rank_01,rank_default)
        self.assertGreater(tol_01,0)
        self.assertGreater(tol_03,0)

    def test_locked_crank_has_zero_mobility(self):
        geometry={"O2":[0,0,0],"A":[0,.1,0],"B":[.25,.15,0],"O4":[.3,0,0]}
        A,*_=build_four_bar_system(
            joint_types=("R","R","R","R"),lock_crank=True,geometry=geometry,
        )
        rank,_,_=scaled_svd_rank(A,0.3)
        mobility=A.shape[0]-rank
        self.assertEqual(mobility,0)

    def test_modal_negative_eigenvalue_is_unstable_not_validated(self):
        K=-np.eye(3)
        M=np.eye(3)
        modal=generalized_modal(K,M)
        self.assertEqual(modal["status"],"UNSTABLE")
        self.assertEqual(modal["negative_eigenvalues"],3)
        self.assertTrue(all(value is None for value in modal["frequencies_hz"]))
        self.assertEqual(modal["engineering_validation"],"NOT_INDEPENDENTLY_VALIDATED")

    def test_kinematic_derivatives_match_finite_difference(self):
        cycle=solve_planar_cycle(n_steps=360)
        i=90
        h=1e-5
        pose0=solve_planar_pose((0,0),(.3,0),.1,.25495097567963926,.15811388300841897,
                                np.rad2deg(cycle["theta2"][i]),"open")
        pose_plus=solve_planar_pose((0,0),(.3,0),.1,.25495097567963926,.15811388300841897,
                                np.rad2deg(cycle["theta2"][i])+h,"open")
        numerical_domega3=(pose_plus["theta3"]-pose0["theta3"])/(np.deg2rad(h))
        self.assertAlmostEqual(numerical_domega3*10.0,cycle["omega3"][i],delta=2e-3)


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

    def post_error(self,payload,path="/api/solve"):
        req=urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload,allow_nan=True).encode(),
            headers={"Content-Type":"application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as context:
            urllib.request.urlopen(req)
        with context.exception as response:
            return response.code,json.load(response)

    def post_pose(self,payload):
        req=urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/pose",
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
        np.testing.assert_allclose(result["kinematics"]["positions"][0],
                                   [[0,.1,0],[.25,.15,0]],atol=1e-12)
        self.assertLessEqual(result["kinematics"]["loop_residual_max"],1e-8)
        self.assertEqual(result["statics"]["force_n"],[0.0,-100.0,0.0])

    def test_static_outputs_separate_translation_rotation_and_units(self):
        status,result=self.post({
            "geometry_mode":"coordinates","o2":[0,0,0],"a":[0,.1,0],
            "b":[.25,.15,0],"o4":[.3,0,0],"lock_crank":True,
            "load":[0,-100,0],"moment":[0,0,25],
        })
        self.assertEqual(status,200)
        statics=result["statics"]
        self.assertTrue(statics["available"])
        self.assertEqual(statics["status"],"APPROXIMATE")
        self.assertGreaterEqual(statics["translational_displacement_m"],0)
        self.assertAlmostEqual(
            statics["translational_displacement_mm"],
            statics["translational_displacement_m"]*1000,
        )
        self.assertGreaterEqual(statics["angular_displacement_rad"],0)
        self.assertAlmostEqual(
            np.degrees(statics["angular_displacement_rad"]),
            statics["angular_displacement_deg"],
        )
        self.assertEqual(set(statics["body_translations_m"]),{"2","3","4"})
        self.assertEqual(set(statics["body_rotations_rad"]),{"2","3","4"})

    def test_kinematic_api_names_preserve_units_and_simplified_dynamics_label(self):
        _,result=self.post({"omega_2":10.0})
        kinematics=result["kinematics"]
        self.assertIn("a_linear_velocity_m_s",kinematics)
        self.assertIn("a_linear_acceleration_m_s2",kinematics)
        self.assertIn("b_linear_acceleration_m_s2",kinematics)
        self.assertEqual(result["dynamics"]["status"],"APPROXIMATE")
        self.assertIn("not four-bar structural deformation",result["dynamics"]["scope"])

    def test_clockwise_direction_and_joint_reactions_are_reported(self):
        _,clockwise=self.post({
            "geometry_mode":"coordinates","o2":[0,0,0],"a":[0,.1,0],
            "b":[.25,.15,0],"o4":[.3,0,0],"lock_crank":True,
            "direction":-1,"omega_2":10.0,
        })
        self.assertEqual(clockwise["kinematics"]["crank_direction"],-1)
        reactions=clockwise["statics"]["joint_reactions"]
        self.assertEqual(set(reactions),{"O2","A","B","O4"})
        for reaction in reactions.values():
            self.assertEqual(len(reaction["force_n"]),3)
            self.assertEqual(len(reaction["moment_nm"]),3)
            self.assertEqual(reaction["status"],"APPROXIMATE")

    def test_coordinate_length_mode_round_trip_uses_exact_geometry(self):
        _,coordinates=self.post({
            "geometry_mode":"coordinates","o2":[0,0,0],"a":[0,.1,0],
            "b":[.25,.15,0],"o4":[.3,0,0],
        })
        lengths=coordinates["lengths"]
        _,from_lengths=self.post({
            "geometry_mode":"lengths","l1":lengths["L1"],"l2":lengths["L2"],
            "l3":lengths["L3"],"l4":lengths["L4"],
            "crank_angle_deg":coordinates["kinematics"]["initial_crank_angle_deg"],
            "branch":coordinates["branch"],"geometry_frame":coordinates["geometry_frame"],
        })
        for name in ("O2","A","B","O4"):
            np.testing.assert_allclose(from_lengths["geometry"][name],
                                       coordinates["geometry"][name],atol=1e-12)

    def test_coordinate_b_change_updates_backend_lengths(self):
        _,result=self.post({
            "geometry_mode":"coordinates","o2":[0,0,0],"a":[0,.1,0],
            "b":[.260,.160,0],"o4":[.3,0,0],
        })
        self.assertAlmostEqual(result["lengths"]["L3"],np.hypot(.260,.060))
        self.assertAlmostEqual(result["lengths"]["L4"],np.hypot(.040,-.160))

    def test_l2_change_recalculates_valid_pose(self):
        status,result=self.post({
            "geometry_mode":"lengths","l1":.3,"l2":.15,
            "l3":np.hypot(.25,.05),"l4":np.hypot(.05,.15),
            "crank_angle_deg":90,"branch":"open",
        })
        self.assertEqual(status,200)
        self.assertAlmostEqual(result["lengths"]["L2"],.15)
        self.assertTrue(np.all(np.isfinite(result["geometry"]["B"])))
        self.assertIn("Full crank revolution is not feasible",result["warning"])

    def test_length_mode_preserves_crank_angles_beyond_half_turn(self):
        payload={
            "geometry_mode":"lengths","l1":.3,"l2":.1,
            "l3":np.hypot(.25,.05),"l4":np.hypot(.05,.15),
            "branch":"open","crank_angle_deg":270,
        }
        _,result=self.post(payload)
        self.assertAlmostEqual(result["geometry"]["A"][0],0,delta=1e-12)
        self.assertAlmostEqual(result["geometry"]["A"][1],-.1,delta=1e-12)
        np.testing.assert_allclose(result["kinematics"]["positions"][0][0],
                                   result["geometry"]["A"],atol=1e-12)
        payload["geometry_frame"]=result["geometry_frame"]
        _,round_trip=self.post(payload)
        for name in ("O2","A","B","O4"):
            np.testing.assert_allclose(round_trip["geometry"][name],
                                       result["geometry"][name],atol=1e-12)

    def test_impossible_length_configuration_is_rejected(self):
        status,result=self.post_error({
            "geometry_mode":"lengths","l1":.3,"l2":.1,"l3":.01,"l4":.01,
        })
        self.assertEqual(status,400)
        self.assertEqual(result["code"],"INVALID_CONFIGURATION")
        self.assertIn("valid planar assembly",result["error"])

    def test_xz_and_yz_length_modes_map_into_requested_planes(self):
        link_lengths={"l1":.3,"l2":.1,"l3":np.hypot(.25,.05),"l4":np.hypot(.05,.15)}
        _,xz=self.post({"geometry_mode":"lengths","plane":"XZ",**link_lengths})
        _,yz=self.post({"geometry_mode":"lengths","plane":"YZ",**link_lengths})
        self.assertAlmostEqual(xz["geometry"]["A"][2],.1,places=12)
        self.assertAlmostEqual(xz["geometry"]["A"][1],0,places=12)
        self.assertAlmostEqual(yz["geometry"]["A"][1],0,places=12)
        self.assertAlmostEqual(yz["geometry"]["A"][2],.1,places=12)

    def test_api_rotated_translated_ground_preserves_initial_pose(self):
        phi=.37
        rotation=np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
        origin=np.array([1.2,-.7])
        local={
            "o2":np.array([0.,0.]),
            "a":np.array([0.,.1]),
            "b":np.array([.25,.15]),
            "o4":np.array([.3,0.]),
        }
        coordinates={name:(origin+rotation@point).tolist()+[0.] for name,point in local.items()}
        _,result=self.post({
            "geometry_mode":"coordinates",
            **coordinates,
        })
        self.assertAlmostEqual(result["kinematics"]["loop_residual_max"],0,delta=1e-8)
        for key in ("A","B"):
            np.testing.assert_allclose(result["kinematics"]["positions"][0][0 if key=="A" else 1],
                                       result["geometry"][key],atol=1e-12)

    def test_o4_z_is_preserved_and_spatial_disabled(self):
        _,result=self.post({
            "geometry_mode":"coordinates","o2":[0,0,0],"a":[0,.1,0],
            "b":[.25,.15,0],"o4":[.3,0,.02],"n_steps":360,
        })
        self.assertEqual(result["geometry"]["O4"][2],.02)
        self.assertIn("not coplanar",result["warning"])
        self.assertAlmostEqual(result["lengths"]["L1"],np.sqrt(.3**2+.02**2))
        self.assertIsNone(result["kinematics"])
        self.assertEqual(result["geometry"]["A"],[0.0,.1,0.0])

    def test_api_period_matches_angular_velocity(self):
        _,result=self.post({"omega_2":10.0})
        self.assertAlmostEqual(result["kinematics"]["period_s"],2*np.pi/10,places=14)

    def test_pose_api_preserves_lengths_across_planes_and_sample_counts(self):
        lengths={"l1":.3,"l2":.1,"l3":np.hypot(.25,.05),"l4":np.hypot(.05,.15)}
        planes=[
            ("XY",[0,0,1]),
            ("XZ",[0,-1,0]),
            ("YZ",[1,0,0]),
        ]
        reference_local=None
        for n_steps in (30,60,360,720):
            for plane,axis in planes:
                with self.subTest(n_steps=n_steps,plane=plane):
                    _,cycle=self.post({
                        "geometry_mode":"lengths","plane":plane,
                        **lengths,"n_steps":n_steps,
                    })
                    self.assertIsNotNone(cycle["kinematics"])
                    for angle in (90,90.37,137.25,270,449.9):
                        _,pose=self.post_pose({
                            "geometry_mode":"lengths","plane":plane,
                            **lengths,"crank_angle_deg":angle,"branch":"open",
                            "joint_types":["R"]*4,
                            "joint_axes":{name:axis for name in ("O2","A","B","O4")},
                        })
                        self.assertEqual(pose["status"],"ok")
                        self.assertLessEqual(pose["loop_residual_m"],1e-12)
                        self.assertLessEqual(pose["link_length_error_max_m"],1e-12)
                        points=pose["geometry"]
                        actual=[
                            np.linalg.norm(np.asarray(points["O4"])-points["O2"]),
                            np.linalg.norm(np.asarray(points["A"])-points["O2"]),
                            np.linalg.norm(np.asarray(points["B"])-points["A"]),
                            np.linalg.norm(np.asarray(points["O4"])-points["B"]),
                        ]
                        np.testing.assert_allclose(
                            actual,[lengths["l1"],lengths["l2"],lengths["l3"],lengths["l4"]],
                            atol=1e-12,rtol=0,
                        )
                        if angle==137.25:
                            local_a=(
                                pose["geometry"]["A"][0:2] if plane=="XY"
                                else [pose["geometry"]["A"][0],pose["geometry"]["A"][2]]
                                if plane=="XZ"
                                else pose["geometry"]["A"][1:3]
                            )
                            local_b=(
                                pose["geometry"]["B"][0:2] if plane=="XY"
                                else [pose["geometry"]["B"][0],pose["geometry"]["B"][2]]
                                if plane=="XZ"
                                else pose["geometry"]["B"][1:3]
                            )
                            local_pose=np.asarray([local_a,local_b])
                            if reference_local is None:
                                reference_local=local_pose
                            else:
                                np.testing.assert_allclose(
                                    local_pose,reference_local,atol=1e-12,rtol=0
                                )

    def test_pose_api_rejects_incompatible_axes_and_singular_pose(self):
        payload={
            "geometry_mode":"lengths","l1":.3,"l2":.1,
            "l3":np.hypot(.25,.05),"l4":np.hypot(.05,.15),
            "crank_angle_deg":90,"branch":"open",
        }
        status,error=self.post_error(
            {**payload,"joint_axes":{"O2":[1,0,0]}},path="/api/pose"
        )
        self.assertEqual(status,400)
        self.assertIn("parallel",error["error"])
        singular={
            "geometry_mode":"lengths","l1":.3,"l2":.1,"l3":.1,"l4":.1,
            "crank_angle_deg":0,"branch":"open",
        }
        status,error=self.post_error(singular,path="/api/pose")
        self.assertEqual(status,400)
        self.assertIn("singular",error["error"])

    def test_invalid_geometry_returns_structured_error(self):
        status,result=self.post_error({
            "geometry_mode":"coordinates","o2":[0,0,0],"a":[0,.1,0],"b":"bad","o4":[.3,0,0],
        })
        self.assertEqual(status,400)
        self.assertEqual(result["code"],"INVALID_CONFIGURATION")

    def test_invalid_api_parameters_return_structured_errors(self):
        invalid_payloads=[
            {"body2_mass":0},
            {"k_trans":0},
            {"joint_axes":{"O2":[0,0,0]}},
            {"joint_types":["R","R","R","P"]},
            {"n_steps":30.5},
            {"fy":float("nan")},
            {"omega_2":True},
            {"geometry_mode":"lengths","l1":.3,"l2":.1,"l3":.255,"l4":.158,
             "geometry_frame":{"origin":[0,0,0],"e1":[1,0,0],"e2":[2,0,0]}},
            {"inertias":{"2":[1,2,-1]}},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                status,result=self.post_error(payload)
                self.assertEqual(status,400)
                self.assertEqual(result["code"],"INVALID_CONFIGURATION")
                self.assertTrue(result["error"])


if __name__ == "__main__":
    unittest.main()
