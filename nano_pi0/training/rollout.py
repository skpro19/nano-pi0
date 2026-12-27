"""Closed-loop evaluation on held-out LIBERO initial states."""

from contextlib import contextmanager
import random
from statistics import mean

import numpy as np
import torch

from nano_pi0.normalizer import Normalizer


@contextmanager
def _evaluation_mode(model):
    """Keep simulator and policy sampling out of the training random streams."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    training = model.training
    with torch.random.fork_rng(), torch.no_grad():
        try:
            model.eval()
            yield
        finally:
            model.train(training)
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def evaluate_rollouts(*, model, normalizer, device, subset, settings):
    """Cycle over validation demos with a repeatable, distinct seed per trial."""
    # Episode names repeat across tasks, so open the validation subset's own file.
    demo_file = subset.dataset.hdf5_file
    episodes = list(dict.fromkeys(subset.dataset.episode[i] for i in subset.indices))
    lengths = []
    successes = []
    with _evaluation_mode(model):
        from nano_pi0.rollout import open_episode, run_episode

        policy = {
            "model": model,
            "normalizer": Normalizer.from_state_dict(normalizer.state_dict()).to(device),
            "device": device,
        }
        for trial in range(settings["num_episodes"]):
            seed = (settings["seed"] + trial) % (2**32)
            random.seed(seed)
            np.random.seed(seed)
            episode = episodes[trial % len(episodes)]
            with open_episode(demo_file=demo_file, episode_name=episode) as (env, instruction, obs):
                torch.manual_seed(seed)
                success, steps, _ = run_episode(
                    env=env,
                    instruction=instruction,
                    obs=obs,
                    policy=policy,
                    execute_action_steps=settings["execute_action_steps"],
                    max_env_steps=settings["max_env_steps"],
                )
            lengths.append(steps)
            if success:
                successes.append(steps)

    metrics = {
        "success_rate": len(successes) / len(lengths),
        "mean_episode_length": mean(lengths),
    }
    if successes:
        metrics["mean_steps_to_success"] = mean(successes)
    return metrics
