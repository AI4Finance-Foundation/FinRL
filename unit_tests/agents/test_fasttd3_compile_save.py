"""Regression test for saving and loading torch.compile-wrapped FastTD3 models."""

from __future__ import annotations

from functools import partial

import gymnasium as gym
import numpy as np
import torch

from finrl.agents.fasttd3 import FastTD3


def test_fasttd3_save_and_load_round_trips_compiled_model(tmp_path, monkeypatch):
    # The eager backend wraps modules the same way without needing a C++ compiler.
    monkeypatch.setattr(torch, "compile", partial(torch.compile, backend="eager"))
    vector_env = gym.make_vec("Pendulum-v1", num_envs=2)
    try:
        model = FastTD3(
            vector_env,
            actor_net_arch=(16,),
            critic_net_arch=(16,),
            buffer_size=64,
            learning_starts=4,
            batch_size=4,
            n_atoms=11,
            use_compile=True,
            seed=0,
        )
        model.learn(total_timesteps=8)

        path = tmp_path / "fasttd3_compiled.pt"
        model.save(path)
        loaded = FastTD3.load(path)

        obs, _ = vector_env.reset(seed=[5, 6])
        action_before, _ = model.predict(obs[0], deterministic=True)
        action_after, _ = loaded.predict(obs[0], deterministic=True)
        assert np.allclose(action_before, action_after, atol=1e-6)

        obs_t = torch.as_tensor(obs[0:1], dtype=torch.float32)
        act_t = torch.as_tensor(action_before[None, :], dtype=torch.float32)
        with torch.no_grad():
            assert torch.allclose(
                model.critic1(obs_t, act_t), loaded.critic1(obs_t, act_t)
            )
            assert torch.allclose(
                model.critic2(obs_t, act_t), loaded.critic2(obs_t, act_t)
            )
    finally:
        vector_env.close()
