"""Run with py -3 -B tests/landmarks_check.py (NumPy only)."""

from pathlib import Path
from runpy import run_path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "character_fit"
detect = run_path(str(PLUGIN / "landmarks.py"))["detect"]


class LandmarksCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(PLUGIN / "hm08.npz") as mesh:
            cls.xyz = mesh["coords"].astype(float)
            cls.bones = dict(zip(mesh["names"], mesh["bones"]))

    def test_joint_error(self):
        p = detect(self.xyz)
        self.assertEqual(len(p), 25)
        h = np.ptp(self.xyz[:, 2])
        corresponding = dict(shoulder="upperarm01", elbow="lowerarm01",
                             wrist="wrist", hip="upperleg01",
                             knee="lowerleg01", ankle="foot")
        errors = []
        for side in (".L", ".R"):
            for joint, bone in corresponding.items():
                d = np.linalg.norm(p[joint + side] - self.bones[bone + side][0]) / h
                self.assertLess(d, .01, joint + side)
                errors.append(d)
            self.assertLess(p["toe" + side][1], p["ball" + side][1])
            self.assertLess(p["ball" + side][1], p["heel" + side][1])
        print(f"HM08 / 12 limb joints, error as fraction of body height "
              f"(mean {np.mean(errors):.3%}, max {max(errors):.3%})")

    def test_scale_and_offset(self):
        reference = detect(self.xyz)
        offset = np.array([3.2, -5., 7.])
        for factor in (.001, 23., 1000.):
            model = self.xyz * factor + offset
            before = model.copy()
            p = detect(model)
            np.testing.assert_array_equal(model, before)
            for name, v in reference.items():
                np.testing.assert_allclose((p[name] - offset) / factor, v, atol=1e-8)

    def test_proportions(self):
        h = np.ptp(self.xyz[:, 2])
        for breadth, legs in ((.82, 1.2), (1.18, .83)):
            model = self.xyz.copy()
            model[:, 0] *= breadth
            model[:, 2] += np.minimum(model[:, 2], .47 * h) * (legs - 1.)
            p = detect(model)
            shoulder = self.bones["upperarm01.L"][0].copy()
            shoulder[0] *= breadth
            shoulder[2] += .47 * h * (legs - 1.)
            self.assertLess(np.linalg.norm(p["shoulder.L"] - shoulder), .02 * h)
            self.assertLess(abs(p["knee.L"][2] - self.bones["lowerleg01.L"][0, 2] * legs),
                            .025 * h)

    def test_unsuitable(self):
        for model in (np.ones((100, 3)), np.zeros((80, 2)), self.xyz[:12],
                      self.xyz[:, [0, 2, 1]], np.full((100, 3), np.nan)):
            with self.assertRaises(ValueError):
                detect(model)

    def test_studio_pose_guides(self):
        # Two poses of an independent body mesh. These are manually estimated
        # test guides in metres, not reference armature annotations.
        poses = {
            "A": [[.19, .01, 1.36], [.32, .04, 1.14], [.40, 0., .91]],
            "T": [[.19, .01, 1.36], [.445, .04, 1.36], [.67, 0., 1.36]],
        }
        for pose, markers in poses.items():
            path = ROOT / "work" / "external" / f"studio_{pose}.obj"
            if not path.exists():
                self.skipTest("Independent Blender Studio mesh is optional")
            with path.open(encoding="utf8") as source:
                model = np.array([line.split()[1:4] for line in source
                                  if line.startswith("v ")], dtype=float)
            p = detect(model)
            for key, marker in zip(("shoulder", "elbow", "wrist"), markers):
                for side, sign in ((".L", 1), (".R", -1)):
                    target = np.multiply(marker, [sign, 1, 1])
                    self.assertLess(np.linalg.norm(p[key + side] - target), .035,
                                    pose + " " + key + side)


if __name__ == "__main__":
    unittest.main()
