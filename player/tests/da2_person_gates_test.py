"""Contract tests for manual person-edge diagnostic traces."""
from functools import lru_cache
import sys
from pathlib import Path
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from da2_background_test import W, fixture  # noqa: E402
from da2_background_motion import Anchor  # noqa: E402
from da2_history import project  # noqa: E402
from da2_person_gates import trace_motion  # noqa: E402
from da2_person_history import trace_history  # noqa: E402
from da2_person_spatial import trace_spatial  # noqa: E402


def _probe(key, frame, x, y, s, distance, code, prev_x):
    eye = 0 if s > 0 else 1
    u = float(x - s * distance)
    q = int(round(float(project(code, np.array([u], "f"),
                                np.array([y], "i8"),
                                np.array([eye], "i8"))[0])))
    return dict(key=str(key), frame=int(frame), track="person", x=float(x),
                y=int(y), s=int(s), eye=eye, q=q, distance=int(distance),
                prev_x=None if prev_x is None else float(prev_x), u=u)


def _edge_probes(f, frame, distances=range(6, 33), prev_x=None):
    e, code = f["e"], f["code"]
    out = []
    for i in range(min(1, len(e["x"]))):
        x, y, s = float(e["x"][i]), int(e["y"][i]), int(e["s"][i])
        for d in distances:
            px = x if prev_x is None else prev_x(x, y, s, d)
            p = _probe(f"{i}_{d}", frame, x, y, s, d, code, px)
            if 0 <= p["q"] < W:
                out.append(p)
    return out


@lru_cache(maxsize=None)
def _fixtures(sign):
    return fixture(sign, near=11.0), fixture(sign, near=14.0)


@lru_cache(maxsize=None)
def _anchor_pair(sign):
    f0, f1 = _fixtures(sign)
    a = Anchor()
    sp0, mo0, st0 = a.process(f0["now"], f0["code"], f0["e"], 0)
    sp1, mo1, st1 = a.process(f1["now"], f1["code"], f1["e"], 1)
    return f0, f1, sp0, mo0, st0, sp1, mo1, st1


class PersonGates(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)

    def checked(self, fn, probes, fields, prefix):
        old = [dict(p) for p in probes]
        ids = [id(p) for p in probes]
        fn(probes)
        self.assertEqual([id(p) for p in probes], ids)
        for p, o in zip(probes, old):
            self.assertTrue(set(o) <= set(p))
            for k, v in o.items():
                self.assertEqual(p[k], v)
            new = set(p) - set(o)
            self.assertTrue(set(fields).issubset(new))
            for k in new:
                self.assertTrue(k.startswith(prefix))
                v = p[k]
                self.assertTrue(v is None or isinstance(
                    v, (str, int, float, np.generic)))
        return probes

    def test_motion_subset_reset_and_edits(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                f0, f1, sp0, mo0, st0, sp1, mo1, st1 = _anchor_pair(sign)
                code0, code1 = f0["code"], f1["code"]
                self.assertGreater(st0["spatial_pixels"], 0)
                np.testing.assert_array_equal(mo0, code0)
                self.assertGreater(st1["spatial_pixels"], 0)
                self.assertGreater(st1["temporal_pixels"], 0)
                moved, spatial = mo1 != code1, sp1 != code1
                self.assertTrue(moved.any())
                self.assertFalse((moved & ~spatial).any())
                self.assertEqual(int(moved.sum()), st1["temporal_pixels"])

                probes = _edge_probes(f1, 1)
                if all(sp1[p["y"], p["eye"] * W + p["q"]] !=
                       code1[p["y"], p["eye"] * W + p["q"]] for p in probes):
                    x0 = float(f1["e"]["x"][0])
                    y0 = int(f1["e"]["y"][0])
                    s0 = int(f1["e"]["s"][0])
                    q_far = 100 if sign > 0 else W - 100
                    d = int(round(s0 * (x0 - q_far) + f1["far"]))
                    probes.append(_probe("far", 1, x0, y0, s0, d, code1, None))
                self.checked(lambda ps: trace_motion(
                    ps, f1["now"], f0["now"], code1, sp1, mo1,
                    code0, mo0, f1["e"]), probes, ("m_stop",), "m_")
                edited = [p for p in probes if
                          mo1[p["y"], p["eye"] * W + p["q"]] !=
                          code1[p["y"], p["eye"] * W + p["q"]]]
                self.assertTrue(edited)
                for p in edited:
                    self.assertEqual(p["m_stop"], "edited")
                no_spatial = [p for p in probes if
                              sp1[p["y"], p["eye"] * W + p["q"]] ==
                              code1[p["y"], p["eye"] * W + p["q"]]]
                self.assertTrue(no_spatial)
                for p in no_spatial:
                    self.assertEqual(p["m_stop"], "no_spatial")

                active = [p for p in _edge_probes(f0, 0) if
                          sp0[p["y"], p["eye"] * W + p["q"]] !=
                          code0[p["y"], p["eye"] * W + p["q"]]]
                self.assertTrue(active)
                self.checked(lambda ps: trace_motion(
                    ps, f0["now"], None, code0, sp0, mo0,
                    None, None, f0["e"]), active, ("m_stop",), "m_")
                for p in active:
                    self.assertEqual(p["m_stop"], "reset")

    def test_walking_nonpositive_residual(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                f0, f1 = _fixtures(sign)[::-1]
                a = Anchor()
                _, mo0, _ = a.process(f0["now"], f0["code"], f0["e"], 0)
                sp1, mo1, _ = a.process(f1["now"], f1["code"], f1["e"], 1)
                probes = _edge_probes(f0, 1)
                self.checked(lambda ps: trace_motion(
                    ps, f1["now"], f0["now"], f1["code"], sp1, mo1,
                    f0["code"], mo0, f1["e"]), probes, ("m_stop",), "m_")
                self.assertTrue(any(
                    p["m_stop"] == "nonpositive" and
                    p["m_residual"] is not None and p["m_residual"] < 0
                    for p in probes))
                self.assertFalse(any(p["m_edited"] for p in probes))
                np.testing.assert_array_equal(mo1, f1["code"])

    def test_spatial_active_and_no_edge(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                _, f1, _, _, _, sp1, _, _ = _anchor_pair(sign)
                code, e = f1["code"], f1["e"]
                probes = _edge_probes(f1, 1)
                self.checked(lambda ps: trace_spatial(
                    ps, f1["now"], code, sp1, e), probes, ("s_stop",), "s_")
                active = [p for p in probes if
                          sp1[p["y"], p["eye"] * W + p["q"]] !=
                          code[p["y"], p["eye"] * W + p["q"]]]
                self.assertTrue(active)
                for p in active:
                    self.assertEqual(p["s_stop"], "spatial")

                x, y, s = float(e["x"][0]), int(e["y"][0]), int(e["s"][0])
                missing = [
                    _probe("wrong_sign", 1, x, y, -s, 10, code, x),
                    _probe("wrong_row", 1, x, y + 100, s, 10, code, x),
                ]
                self.checked(lambda ps: trace_spatial(
                    ps, f1["now"], code, sp1, e),
                    missing, ("s_stop",), "s_")
                for p in missing:
                    self.assertEqual(p["s_stop"], "no_edge")

    def test_empty_probes_are_noop(self):
        f = fixture(1, near=11.0)
        probes = []
        trace_spatial(probes, f["now"], f["code"], f["code"], f["e"])
        trace_history(probes, f["now"], f["now"])
        trace_motion(probes, f["now"], None, f["code"], f["code"],
                     f["code"], None, None, f["e"])
        self.assertEqual(probes, [])

    def test_history_reset_flow_orientation_and_uncovered(self):
        movement = 12
        for sign in (1, -1):
            with self.subTest(sign=sign):
                f0, f1 = _fixtures(sign)
                code, e = f1["code"], f1["e"]
                x, y, s = float(e["x"][0]), int(e["y"][0]), int(e["s"][0])
                still = [_probe(f"still_{d}", 1, x, y, s, d, code, x)
                         for d in (6, 32)]
                uncover = [
                    _probe(f"uncover_{d}", 1, x, y, s, d, code,
                           x - s * movement)
                    for d in (6, 32)
                ]
                self.checked(lambda ps: trace_history(
                    ps, f1["now"], f0["now"]), still,
                    ("h_status", "h_static_distance"), "h_")
                prev = fixture(
                    sign, x0=int(f1["x0"] - sign * movement),
                    near=11.0)["now"]
                self.checked(lambda ps: trace_history(
                    ps, f1["now"], prev), uncover,
                    ("h_status", "h_static_distance"), "h_")
                for p in still + uncover:
                    self.assertAlmostEqual(
                        p["h_static_distance"],
                        p["s"] * (p["prev_x"] - p["u"]))
                for p in still:
                    self.assertEqual(p["h_status"], "visible")
                by_d = {p["distance"]: p for p in uncover}
                self.assertLess(by_d[6]["h_static_distance"], 0)
                self.assertEqual(by_d[6]["h_status"], "occluded")
                self.assertGreater(by_d[32]["h_static_distance"], 0)
                self.assertEqual(by_d[32]["h_status"], "visible")

                reset = [
                    _probe("reset", 1, x, y, s, 6, code, x),
                    _probe("reset_none", 1, x, y, s, 6, code, None),
                ]
                self.checked(lambda ps: trace_history(
                    ps, f1["now"], None), reset,
                    ("h_status", "h_static_distance"), "h_")
                for p in reset:
                    self.assertEqual(p["h_status"], "reset")

                reset_flow = [
                    _probe("reset_flow", 1, x, y, s, 6, code, None)]
                self.checked(lambda ps: trace_history(
                    ps, f1["now"], f0["now"]), reset_flow,
                    ("h_status", "h_static_distance"), "h_")
                self.assertEqual(reset_flow[0]["h_status"], "reset")


if __name__ == "__main__":
    unittest.main()
