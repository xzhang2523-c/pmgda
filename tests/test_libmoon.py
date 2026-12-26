"""Regression checks for the LibMOON experiments in this repository."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from pmgda.batched import weights
from pmgda.morl.direction import direction
from pmgda.morl.environment import environment_contract
from pmgda.morl.ppo import vector_gae
from pmgda.morl.rays import RAYS
from pmgda.morl.replay import replay
from pmgda.morl.train import train
from scripts.verify_morl import hv, verify


class LibMoonTests(unittest.TestCase):
    def test_return_direction(self):
        ray = [1.0, 1.0]
        prediction, decrease = direction(np.eye(2), [1, 1], ray, 0.1)
        np.testing.assert_allclose(prediction, [0.5, 0.5])
        self.assertIsNone(decrease)
        correction, decrease = direction(np.eye(2), [1, 2], ray, 0.1)
        self.assertAlmostEqual(decrease, 0.1)
        self.assertAlmostEqual((correction[0] - correction[1]) / np.sqrt(2), decrease)
        # A return behind the ray should move toward its origin.
        back, decrease = direction(np.eye(2), [-1, -1], ray, 0.1)
        np.testing.assert_allclose(back, np.ones(2) / np.sqrt(2))
        self.assertAlmostEqual(decrease, 1.0)
        with self.assertRaises(ValueError):
            direction(np.eye(2), [1, 1], [0, 0], 0.1)

    def test_time_limit_bootstraps_without_crossing_resets(self):
        r = torch.ones(2, 2, 2)
        ended = torch.ones(2, 2, dtype=torch.bool)
        terminated = torch.tensor([[True, False], [True, False]])
        advantages, _ = vector_gae(r, r * 0, r * 2, terminated, ended, 0.5, 1.0)
        torch.testing.assert_close(advantages[0], torch.tensor([[1.0, 1.0], [2.0, 2.0]]))

    def test_archive(self):
        self.assertAlmostEqual(hv([(1, 4), (3, 2), (3, 2), (1, 1), (-1, 9)]), 8)
        scores = verify()
        ant = scores["test", "Ant", "pmgda", 0.1]
        self.assertEqual(set(ant), set(range(6)))
        mean = np.mean(list(ant.values()), axis=0)
        self.assertAlmostEqual(mean[0] / 1e6, 4.833, places=3)
        self.assertAlmostEqual(mean[1], 1.64, places=2)

    def test_ant_contract(self):
        contract = environment_contract("MO-Ant-v2")
        self.assertEqual(
            contract["xml_sha256"],
            "36bce8aadccb58d3561311868a5a1e52b49d30052532395a8ba5f0ee44f72196",
        )
        np.testing.assert_allclose(RAYS["Ant"][0], [0.2390511598852581, 0.760948840114742])
        self.assertEqual(len(RAYS["Ant"]), 6)

    def test_loss_weights_and_shared_parameters(self):
        losses = torch.tensor([[1.0, 1.0], [1.0, 2.0]], dtype=torch.float64, requires_grad=True)
        prefs = torch.ones_like(losses)
        j = torch.diag(losses.new_tensor([1.0, 2.0])).repeat(2, 1, 1)
        alpha = weights(j, losses, prefs)
        self.assertFalse(alpha.requires_grad)
        torch.testing.assert_close(alpha[0], losses.new_tensor([0.8, 0.2]))
        self.assertLess(alpha[1, 0], 0)
        # Private head gradients must not affect PMGDA's two shared weights.
        full = torch.cat((j, j * 100), dim=2)
        torch.testing.assert_close(weights(full, losses, prefs, shared_size=2), alpha)
        self.assertIsNone(losses.grad)

    @unittest.skipUnless(
        importlib.util.find_spec("gymnasium") and importlib.util.find_spec("mujoco"),
        "Install the morl extra for MuJoCo simulation",
    )
    def test_ant_training_and_replay(self):
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            path = train("Ant", 0, 0, Path(tmp), updates=1)
            record = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(record["steps"], 2048)
            self.assertEqual(record["sigma"], 0.1)
            self.assertEqual(record["selection"][0][-1], 500)
            observed = replay(path)
            self.assertEqual(observed["length"], 500)
            np.testing.assert_allclose(
                observed["returns"], record["evaluations"][-1]["returns"], rtol=1e-8, atol=1e-6
            )
            with self.assertRaises(FileExistsError):
                train("Ant", 0, 0, Path(tmp), updates=1)
