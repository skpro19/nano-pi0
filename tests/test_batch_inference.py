"""Compare batched rollout inference with independently seeded single rollouts."""

import unittest

import torch

from nano_pi0.batch_inference import predict_batch
from nano_pi0.constants import ACTION_DIM, ROBOT_STATE_DIM
from nano_pi0.inference import predict_action_chunk
from nano_pi0.normalizer import Normalizer


class FakeModel:
    action_chunk_size = 3

    def __init__(self):
        self.initial_noise = []
        self.encodings = 0

    def encode_observations(self, *, instructions, cam_obs):
        """Give each row a distinct signal from both images and the prompt."""
        self.encodings += 1
        lengths = torch.tensor([len(text) for text in instructions])
        tokens = lengths + sum(camera[:, 0, 0, 0] for camera in cam_obs)
        return tokens[:, None, None], None

    def action_expert(self, *, noisy_actions, robot_states, tau, vlm_tokens, **kwargs):
        """Capture each initial draw and mix in row-specific observations."""
        if (tau == 0).all():
            self.initial_noise.append(noisy_actions.clone())
        return vlm_tokens + robot_states[:, None, :ACTION_DIM] - tau[:, None, None] * noisy_actions


class BatchInferenceTests(unittest.TestCase):
    def test_matches_single_rollouts(self):
        """Compare two planning rounds, reversing the active row order on the second."""
        model = FakeModel()
        normalizer = Normalizer(
            actions_mean=torch.ones(ACTION_DIM),
            actions_std=torch.full((ACTION_DIM,), 2.0),
            robot_states_mean=torch.ones(ROBOT_STATE_DIM),
            robot_states_std=torch.full((ROBOT_STATE_DIM,), 3.0),
        )
        policy = {"model": model, "normalizer": normalizer, "device": torch.device("cpu")}
        prompts = ["pick", "place it"]
        states = torch.arange(2 * ROBOT_STATE_DIM).float().reshape(2, -1)
        cameras = tuple(torch.tensor([i, i + 1]).reshape(2, 1, 1, 1) for i in (1, 4))
        seeds = [23, 81]
        generators = [torch.Generator().manual_seed(seed) for seed in seeds]

        # Ordinary inference draws from the global CPU stream, so isolate each reference.
        expected = {}
        with torch.random.fork_rng(devices=[]):
            for row, seed in enumerate(seeds):
                torch.default_generator.manual_seed(seed)
                for step in range(2):
                    actions = predict_action_chunk(
                        policy=policy,
                        instructions=[prompts[row]],
                        robot_states=states[[row]],
                        cam_obs=tuple(cam[[row]] for cam in cameras),
                        num_action_steps=2,
                    )
                    expected[step, row] = (model.initial_noise.pop(), actions)

        model.encodings = 0
        for step, rows in enumerate(([0, 1], [1, 0])):
            actions = predict_batch(
                policy=policy,
                instructions=[prompts[row] for row in rows],
                robot_states=states[rows],
                cam_obs=tuple(cam[rows] for cam in cameras),
                generators=[generators[row] for row in rows],
                num_action_steps=2,
            )
            noise, chunks = zip(*(expected[step, row] for row in rows))
            self.assertEqual(model.encodings, step + 1)
            self.assertTrue(torch.equal(model.initial_noise.pop(), torch.cat(noise)))
            torch.testing.assert_close(actions, torch.cat(chunks))

    def test_missing_generator(self):
        """Reject an incomplete stream assignment before drawing any noise."""
        with self.assertRaisesRegex(ValueError, "one generator per row"):
            predict_batch(
                policy={},
                instructions=["pick", "place"],
                robot_states=torch.zeros(2, ROBOT_STATE_DIM),
                cam_obs=(),
                generators=[torch.Generator()],
                num_action_steps=1,
            )
