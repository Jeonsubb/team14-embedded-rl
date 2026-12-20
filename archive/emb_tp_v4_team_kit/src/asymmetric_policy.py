"""Asymmetric Actor-Critic policies for SB3 (Actor sees real sensors only; Critic sees privileged sim state)."""
from __future__ import annotations

import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.sac.policies import MultiInputPolicy


class SingleKeyExtractor(BaseFeaturesExtractor):
    """Selects a single vector key ('actor' or 'critic') from a Dict observation space."""

    def __init__(self, observation_space: gym.spaces.Dict, key: str):
        subspace = observation_space.spaces[key]
        assert isinstance(subspace, gym.spaces.Box) and len(subspace.shape) == 1
        super().__init__(observation_space, features_dim=int(subspace.shape[0]))
        self.key = key

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        return observations[self.key].float()


class AsymmetricSACPolicy(MultiInputPolicy):
    """SAC policy where Actor reads only obs['actor'] (Jetson sensors) and Critics read obs['critic'].

    At deployment time on Jetson, only self.actor (operating purely on obs['actor']) is exported.
    """

    def __init__(self, *args, **kwargs):
        kwargs["share_features_extractor"] = False
        super().__init__(*args, **kwargs)

    def make_actor(self, features_extractor: BaseFeaturesExtractor | None = None):
        actor_extractor = SingleKeyExtractor(self.observation_space, key="actor")
        actor_kwargs = self._update_features_extractor(self.actor_kwargs, actor_extractor)
        from stable_baselines3.sac.policies import Actor
        return Actor(**actor_kwargs).to(self.device)

    def make_critic(self, features_extractor: BaseFeaturesExtractor | None = None):
        critic_extractor = SingleKeyExtractor(self.observation_space, key="critic")
        critic_kwargs = self._update_features_extractor(self.critic_kwargs, critic_extractor)
        from stable_baselines3.common.policies import ContinuousCritic
        return ContinuousCritic(**critic_kwargs).to(self.device)
