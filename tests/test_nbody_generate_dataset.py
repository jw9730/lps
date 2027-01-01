"""End-to-end CPU regressions for both n-body dataset generation modes."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


SCRIPT = (Path(__file__).resolve().parents[1] / "src_synthetic" / "nbody" /
          "dataset" / "nbody" / "generate_dataset.py")
SPLITS = (("train", 2, 9), ("valid", 1, 9), ("test", 3, 7))


class NBodyGenerationTests(unittest.TestCase):
    def generate(self, mode):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        output = Path(directory.name)
        command = [
            sys.executable, str(SCRIPT), "--simulation", mode,
            "--num-train", "2", "--num-valid", "1", "--num-test", "3",
            "--length", "10", "--length_test", "8", "--sample-freq", "1",
            "--n_balls", "3", "--seed", "42", "--sufix", "_regression",
        ]
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(output / "mpl"))
        result = subprocess.run(
            command, cwd=output, env=env, capture_output=True, text=True,
            encoding="utf-8", timeout=30, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return output

    def read_split(self, output, mode, split, count, frames, fields):
        suffix = f"{split}_{mode}3_initvel1_regression.npy"
        arrays = [np.load(output / (field + "_" + suffix), allow_pickle=False)
                  for field in fields]
        self.assertEqual(arrays[0].shape, (count, frames, 3, 3))
        self.assertEqual(arrays[1].shape, (count, frames, 3, 3))
        self.assertEqual(arrays[2].shape, (count, 3, 3))
        for a in arrays:
            self.assertTrue(np.isfinite(a).all())
        return arrays

    def test_springs_writes_three_physical_arrays_per_split(self):
        output = self.generate("springs")
        self.assertEqual(len(list(output.glob("*.npy"))), 9)
        self.assertEqual(list(output.glob("charges_*.npy")), [])
        for split, count, frames in SPLITS:
            with self.subTest(split=split):
                loc, vel, edges = self.read_split(
                    output, "springs", split, count, frames, ("loc", "vel", "edges"),
                )
                np.testing.assert_array_equal(edges, edges.swapaxes(-1, -2))
                self.assertTrue(np.all(np.diagonal(edges, axis1=-2, axis2=-1) == 0))
                # Verify the force law directly on adjacent full-resolution
                # samples. No clipping is expected for these short trajectories.
                relative = loc[:, :-1, :, :, None] - loc[:, :-1, :, None, :]
                force = -0.1 * np.sum(relative * edges[:, None, None], axis=-1)
                self.assertLess(float(np.max(np.abs(force))), 100.)
                np.testing.assert_allclose(np.diff(vel, axis=1), 0.001 * force,
                                           atol=2e-15, rtol=0)
                np.testing.assert_allclose(np.diff(loc, axis=1), 0.001 * vel[:, 1:],
                                           atol=2e-15, rtol=0)

    def test_charged_keeps_charge_arrays_and_edge_contract(self):
        output = self.generate("charged")
        self.assertEqual(len(list(output.glob("*.npy"))), 12)
        for split, count, frames in SPLITS:
            with self.subTest(split=split):
                _, _, edges, charges = self.read_split(
                    output, "charged", split, count, frames,
                    ("loc", "vel", "edges", "charges"),
                )
                self.assertEqual(charges.shape, (count, 3, 1))
                self.assertTrue(np.isin(charges, [-1., 1.]).all())
                np.testing.assert_array_equal(edges, charges @ charges.swapaxes(-1, -2))


if __name__ == "__main__":
    unittest.main()
