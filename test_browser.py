import math
import socket
import subprocess
import sys
import time
import unittest
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parent


class FourBarBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            cls.port = sock.getsockname()[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.server = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "server.py"),
                "--host",
                "127.0.0.1",
                "--port",
                str(cls.port),
            ],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if cls.server.poll() is not None:
                raise RuntimeError("The Four-Bar server exited before becoming ready.")
            try:
                urllib.request.urlopen(cls.base_url, timeout=0.5).close()
                break
            except OSError:
                time.sleep(0.1)
        else:
            cls.server.terminate()
            cls.server.wait(timeout=5)
            raise RuntimeError("The Four-Bar server did not become ready.")

    @classmethod
    def tearDownClass(cls):
        if cls.server.poll() is None:
            cls.server.terminate()
            cls.server.wait(timeout=5)

    def test_browser_acceptance_workflow(self):
        page_errors = []
        console_errors = []
        solve_results = []
        pose_requests = []
        invalid_responses = []

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--enable-webgl",
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                ],
            )
            page = browser.new_page()
            page.add_init_script(
                """
                (() => {
                  const original = window.requestAnimationFrame.bind(window);
                  window.__rafPending = 0;
                  window.__rafMaxPending = 0;
                  window.__rafMaxStack = "";
                  window.__delayNextSolveMs = 0;
                  window.__delayedSolveCount = 0;
                  window.__delayNextPoseMs = 0;
                  window.__delayedPoseCount = 0;
                  window.requestAnimationFrame = callback => {
                    const stack = new Error().stack || "";
                    const appCallback = stack.includes(window.location.origin);
                    if (appCallback) {
                      window.__rafPending += 1;
                      if (window.__rafPending > window.__rafMaxPending) {
                        window.__rafMaxPending = window.__rafPending;
                        window.__rafMaxStack = stack;
                      }
                    }
                    return original(time => {
                      if (appCallback) window.__rafPending -= 1;
                      callback(time);
                    });
                  };
                  const originalFetch = window.fetch.bind(window);
                  window.fetch = (input, init) => {
                    const url = typeof input === "string" ? input : input.url;
                    const pending = originalFetch(input, init);
                    if (url.endsWith("/api/solve") && window.__delayNextSolveMs > 0) {
                      const delay = window.__delayNextSolveMs;
                      window.__delayNextSolveMs = 0;
                      window.__delayedSolveCount += 1;
                      return pending.then(response => new Promise(resolve => {
                        setTimeout(() => resolve(response), delay);
                      }));
                    }
                    if (url.endsWith("/api/pose") && window.__delayNextPoseMs > 0) {
                      const delay = window.__delayNextPoseMs;
                      window.__delayNextPoseMs = 0;
                      window.__delayedPoseCount += 1;
                      return pending.then(response => new Promise(resolve => {
                        setTimeout(() => resolve(response), delay);
                      }));
                    }
                    return pending;
                  };
                })();
                """
            )
            page.on("pageerror", lambda error: page_errors.append(str(error)))
            page.on(
                "console",
                lambda message: console_errors.append(message.text)
                if message.type == "error"
                else None,
            )

            def on_response(response):
                if response.url.endswith("/api/solve") and response.status == 200:
                    solve_results.append(response.json())
                if response.url.endswith("/api/solve") and response.status == 400:
                    invalid_responses.append(response.status)

            def on_request(request):
                if request.url.endswith("/api/pose"):
                    pose_requests.append(request.url)

            page.on("response", on_response)
            page.on("request", on_request)

            def measure_angular_velocity(omega):
                page.locator("#omega").fill(str(omega))
                expected_period = f"{2 * math.pi / omega:.4f} s"
                page.wait_for_function(
                    "(period) => document.querySelector('#period').textContent.includes(period)",
                    arg=expected_period,
                    timeout=10000,
                )
                page.locator("#play").click()
                sample = page.evaluate(
                    """
                    durationMs => new Promise(resolve => {
                      const slider = document.querySelector("#angleRange");
                      let startTime = null;
                      let startAngle = 0;
                      let lastAngle = 0;
                      let maxAngleError = 0;
                      let maxLengthError = 0;
                      function record(time) {
                        const simulationAngle =
                          Number(slider.dataset.simulationAngleDeg);
                        const renderedAngle =
                          Number(slider.dataset.renderedAngleDeg);
                        const angleError =
                          Number(slider.dataset.renderedAngleErrorDeg);
                        const lengthError =
                          Number(slider.dataset.renderedLinkLengthErrorM);
                        if (startTime === null) {
                          startTime = time;
                          startAngle = simulationAngle;
                        }
                        lastAngle = simulationAngle;
                        maxAngleError = Math.max(maxAngleError, angleError);
                        maxLengthError = Math.max(maxLengthError, lengthError);
                        if (time - startTime >= durationMs) {
                          resolve({
                            elapsed: (time - startTime) / 1000,
                            startAngle,
                            lastAngle,
                            maxAngleError,
                            maxLengthError,
                            renderedAngle,
                          });
                        } else {
                          requestAnimationFrame(record);
                        }
                      }
                      requestAnimationFrame(record);
                    })
                    """,
                    220,
                )
                page.locator("#pause").click()
                paused_state = page.locator("#angleRange").evaluate(
                    """slider => ({
                      angle: slider.dataset.renderedAngleDeg,
                      simulation: slider.dataset.simulationAngleDeg,
                    })"""
                )
                page.wait_for_timeout(120)
                self.assertEqual(
                    page.locator("#angleRange").evaluate(
                        """slider => ({
                          angle: slider.dataset.renderedAngleDeg,
                          simulation: slider.dataset.simulationAngleDeg,
                        })"""
                    ),
                    paused_state,
                    "Pause should freeze simulation and rendered angles.",
                )
                angle_delta = (
                    sample["lastAngle"] - sample["startAngle"] + 360
                ) % 360
                measured_omega = math.radians(angle_delta) / sample["elapsed"]
                self.assertAlmostEqual(measured_omega, omega, delta=0.5)
                self.assertLessEqual(sample["maxAngleError"], 0.01)
                self.assertLessEqual(sample["maxLengthError"], 1e-8)
                return measured_omega, sample

            page.goto(self.base_url, wait_until="networkidle", timeout=30000)
            page.locator("#status").wait_for()
            page.wait_for_function(
                "() => document.querySelector('#status').textContent === 'Solver updated'",
                timeout=20000,
            )

            self.assertEqual(page.locator("#fy").input_value(), "-100")
            self.assertEqual(page.locator("#O2X").input_value(), "0")
            self.assertEqual(page.locator("#AY").input_value(), "100")
            self.assertEqual(page.locator("#BX").input_value(), "250")
            self.assertEqual(page.locator("#BY").input_value(), "150")
            self.assertEqual(page.locator("#O4X").input_value(), "300")
            self.assertIn("0.6283 s", page.locator("#period").inner_text())

            default_render = page.locator("#canvas").screenshot()
            page.locator("#BX").fill("260")
            page.locator("#BY").fill("160")
            page.wait_for_function(
                "() => document.querySelector('#lengthsOutput').textContent.includes('266.8 mm')",
                timeout=10000,
            )
            updated_render = page.locator("#canvas").screenshot()
            self.assertNotEqual(default_render, updated_render)
            self.assertIn("164.9 mm", page.locator("#lengthsOutput").inner_text())

            page.locator("#geometryMode").select_option("lengths")
            page.wait_for_function(
                "() => document.querySelector('#status').textContent.startsWith('Solver')"
            )
            self.assertAlmostEqual(
                float(page.locator("#BX").input_value()),
                260,
                delta=1e-8,
            )
            page.locator("#geometryMode").select_option("coordinates")
            page.wait_for_timeout(250)
            coordinate_values = {
                "O2X": "10", "O2Y": "20", "O2Z": "30",
                "AX": "10", "AY": "120", "AZ": "30",
                "BX": "260", "BY": "170", "BZ": "30",
                "O4X": "310", "O4Y": "20", "O4Z": "30",
            }
            for input_id, value in coordinate_values.items():
                page.locator(f"#{input_id}").fill(value)
            page.wait_for_function(
                "() => document.querySelector('#status').textContent === 'Solver updated'",
                timeout=10000,
            )
            page.locator("#geometryMode").select_option("lengths")
            page.wait_for_timeout(250)
            page.locator("#l1").fill("300")
            page.locator("#l2").fill("150")
            page.wait_for_function(
                "() => document.querySelector('#l2').value === '150'",
                timeout=10000,
            )
            page.wait_for_timeout(350)
            self.assertNotEqual(page.locator("#status").inner_text(), "Invalid configuration")
            self.assertAlmostEqual(float(page.locator("#l2").input_value()), 150)
            page.locator("#l2").fill("100")
            page.wait_for_function(
                "() => document.querySelector('#status').textContent === 'Solver updated'",
                timeout=10000,
            )
            page.locator("#l4").fill("158.11388300841897")
            page.wait_for_timeout(200)

            page.locator("#plane").select_option("XZ")
            page.wait_for_timeout(350)
            self.assertEqual(page.locator("#warning").is_visible(), False)
            self.assertEqual(page.locator("#plane").input_value(), "XZ")
            page.locator("#plane").select_option("YZ")
            page.wait_for_timeout(350)
            self.assertEqual(page.locator("#warning").is_visible(), False)

            page.locator("#plane").select_option("XY")
            page.wait_for_timeout(300)
            page.locator("#axisO2X").fill("0.1")
            page.wait_for_function(
                "() => document.querySelector('#warning').textContent.includes('parallel')",
                timeout=10000,
            )
            self.assertTrue(page.locator("#play").is_disabled())
            page.locator("#axisO2X").fill("0")
            page.wait_for_function(
                "() => document.querySelector('#status').textContent === 'Solver updated'",
                timeout=10000,
            )
            page.locator("#typeO2").select_option("S")
            page.wait_for_function(
                "() => document.querySelector('#warning').textContent.includes('four revolute')",
                timeout=10000,
            )
            self.assertTrue(page.locator("#play").is_disabled())
            page.locator("#typeO2").select_option("R")
            page.wait_for_function(
                "() => document.querySelector('#status').textContent === 'Solver updated'",
                timeout=10000,
            )
            page.locator("#geometryMode").select_option("coordinates")
            page.wait_for_timeout(250)
            page.locator("#O4Z").fill("20")
            page.wait_for_function(
                "() => document.querySelector('#warning').textContent.includes('not coplanar')",
                timeout=10000,
            )
            self.assertTrue(page.locator("#play").is_disabled())
            page.locator("#O4Z").fill("0")
            page.locator("#BX").fill("250")
            page.locator("#BY").fill("150")
            page.locator("#O2X").fill("0")
            page.locator("#O2Y").fill("0")
            page.locator("#O4X").fill("300")
            page.locator("#O4Y").fill("0")
            page.locator("#AY").fill("100")
            page.wait_for_function(
                "() => document.querySelector('#status').textContent === 'Solver updated'",
                timeout=10000,
            )

            page.locator("#geometryMode").select_option("lengths")
            page.wait_for_timeout(300)
            page.locator("#l3").fill("1000")
            page.wait_for_function(
                "() => document.querySelector('#status').textContent === 'Invalid configuration'",
                timeout=10000,
            )
            self.assertTrue(page.locator("#warning").is_visible())
            self.assertTrue(page.locator("#play").is_disabled())
            page.locator("#l3").fill("254.95097567963926")
            page.locator("#l2").fill("100")
            page.locator("#l4").fill("158.11388300841897")
            page.wait_for_function(
                "() => document.querySelector('#status').textContent === 'Solver updated'",
                timeout=10000,
            )

            exact_angles = [0, 45, 90, 90.37, 137.25, 180, 270, 359.9]
            exact_pose_measurements = []
            for step_count in (30, 60, 360, 720):
                page.locator("#steps").fill(str(step_count))
                page.wait_for_timeout(180)
                for angle in exact_angles:
                    page.locator("#angleRange").fill(str(angle))
                    page.wait_for_timeout(500)
                    measurement = page.locator("#angleRange").evaluate(
                        """slider => ({
                          angleError: Number(slider.dataset.renderedAngleErrorDeg),
                          lengthError: Number(slider.dataset.renderedLinkLengthErrorM),
                          closureResidual: Number(slider.dataset.loopClosureResidualM),
                          rendered: Number(slider.dataset.renderedAngleDeg),
                          simulation: Number(slider.dataset.simulationAngleDeg)
                        })"""
                    )
                    exact_pose_measurements.append(measurement)
                    self.assertLessEqual(measurement["angleError"], 0.01)
                    rendered_error = abs(measurement["rendered"] - angle)
                    rendered_error = min(rendered_error, 360 - rendered_error)
                    self.assertLessEqual(rendered_error, 0.01)
                    self.assertLessEqual(measurement["lengthError"], 1e-8)
                    self.assertLessEqual(measurement["closureResidual"], 1e-8)

            for delay_ms in (50, 150, 300):
                page.evaluate(
                    "(delay) => {window.__delayNextPoseMs=delay}",
                    delay_ms,
                )
                page.locator("#angleRange").fill("123.25")
                page.wait_for_function(
                    "() => window.__delayedPoseCount > 0",
                    timeout=10000,
                )
                page.locator("#angleRange").fill("246.75")
                page.wait_for_function(
                    "() => document.querySelector('#angleRange').dataset.renderedAngleDeg && "
                    "Math.abs(Number(document.querySelector('#angleRange').dataset.renderedAngleDeg)-246.75)<=0.01",
                    timeout=10000,
                )

            page.locator("#angleRange").fill("137.25")
            page.wait_for_function(
                "() => document.querySelector('#angleRange').dataset.renderedAngleDeg && "
                "Math.abs(Number(document.querySelector('#angleRange').dataset.renderedAngleDeg)-137.25)<=0.01",
                timeout=10000,
            )
            page.locator("#angleRange").fill("137.5")
            page.wait_for_function(
                "() => document.querySelector('#angleRange').dataset.renderedAngleDeg && Math.abs(Number(document.querySelector('#angleRange').dataset.renderedAngleDeg) - 137.5) <= 0.01",
                timeout=10000,
            )
            rate_measurements = [
                (rate, *measure_angular_velocity(rate)) for rate in (5, 10, 20)
            ]
            page.locator("#stop").click()
            page.wait_for_timeout(200)
            self.assertAlmostEqual(
                float(page.locator("#angleRange").input_value()), 90, delta=0.01
            )
            self.assertAlmostEqual(
                float(page.locator("#angleRange").get_attribute("data-rendered-angle-deg")),
                90,
                delta=0.01,
            )
            page.locator("#play").click()
            page.wait_for_timeout(200)
            page.locator("#reset").click()
            page.wait_for_timeout(200)
            self.assertAlmostEqual(float(page.locator("#angleRange").input_value()), 90, delta=0.01)
            self.assertAlmostEqual(
                float(page.locator("#angleRange").get_attribute("data-rendered-angle-deg")),
                90,
                delta=0.01,
            )

            page.locator("#front").click()
            page.locator("#top").click()
            page.locator("#side").click()
            page.locator("#iso").click()
            page.locator("#fit").click()
            page.locator("#gridToggle").click()
            page.locator("#gridToggle").click()

            page.locator("#geometryMode").select_option("coordinates")
            page.wait_for_timeout(200)
            page.evaluate("window.__delayNextSolveMs = 600")
            page.locator("#BX").fill("251")
            page.wait_for_function("() => window.__delayedSolveCount === 1", timeout=10000)
            page.locator("#BX").fill("252")
            page.locator("#BY").fill("152")
            page.wait_for_function(
                "() => document.querySelector('#lengthsOutput').textContent.includes('257.3 mm')",
                timeout=10000,
            )
            self.assertAlmostEqual(float(page.locator("#BX").input_value()), 252)
            newest_render = page.locator("#canvas").screenshot()
            page.wait_for_timeout(700)
            self.assertIn("257.3 mm", page.locator("#lengthsOutput").inner_text())
            self.assertEqual(newest_render, page.locator("#canvas").screenshot())
            self.assertEqual(
                page.evaluate("() => window.__rafMaxPending"),
                1,
                "The app should keep exactly one animation-frame callback pending: "
                + str(page.evaluate("() => window.__rafMaxStack")),
            )
            valid_cycles = [
                result for result in solve_results
                if result and result.get("kinematics")
            ]
            self.assertTrue(valid_cycles, "The backend should provide validated cycle poses.")
            link_errors = []
            closure_residuals = []
            for result in valid_cycles:
                geometry = result["geometry"]
                lengths = result["lengths"]
                for a, b in result["kinematics"]["positions"]:
                    actual = (
                        math.dist(geometry["O2"], geometry["O4"]),
                        math.dist(geometry["O2"], a),
                        math.dist(a, b),
                        math.dist(b, geometry["O4"]),
                    )
                    expected = tuple(lengths[f"L{i}"] for i in range(1, 5))
                    link_errors.extend(
                        abs(actual[i] - expected[i]) for i in range(4)
                    )
                closure_residuals.append(
                    result["kinematics"]["loop_residual_max"]
                )
            max_link_error = max(link_errors)
            max_closure_residual = max(closure_residuals)
            self.assertLessEqual(max_link_error, 1e-8)
            self.assertLessEqual(max_closure_residual, 1e-8)
            self.assertEqual(invalid_responses, [400])
            self.assertGreater(len(pose_requests), 0)
            self.assertEqual(page_errors, [])
            self.assertEqual(len(console_errors), 1)
            self.assertEqual(
                [message for message in console_errors if "400 (Bad Request)" not in message],
                [],
            )
            print(
                "Playwright measurements: "
                f"rates={[(rate, round(measured, 3)) for rate, measured, _ in rate_measurements]}; "
                f"max link-length error={max_link_error:.3e} m; "
                f"max closure residual={max_closure_residual:.3e} m; "
                f"max rendered-angle error={max(sample['maxAngleError'] for _, _, sample in rate_measurements):.3f} deg; "
                f"max app RAF callbacks pending={page.evaluate('() => window.__rafMaxPending')}; "
                f"pose requests={page.evaluate('() => window.__poseMetrics.requests')}; "
                f"superseded={page.evaluate('() => window.__poseMetrics.superseded')}; "
                f"stale responses={page.evaluate('() => window.__poseMetrics.staleResponses')}; "
                f"average pose latency={page.evaluate('() => window.__poseMetrics.averageLatencyMs'):.3f} ms."
            )
            browser.close()


if __name__ == "__main__":
    unittest.main()
