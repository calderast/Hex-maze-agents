"""
agent.py

Actor-critic for the hex maze, in the meta-RL style of Wang et al. 2018: weights are
trained slowly across thousands of sessions, and within a session the agent adapts
using only its recurrent state.

Two timescales of memory:

  * trial memory  z  - a GRU that ticks ONCE PER TRIAL, when the agent arrives at a
                       goal port. Its input is the agent's ordinary observation
                       at that moment: which hex it's on, the reward, etc. Nothing is
                       pre-digested; it has to learn what's worth remembering. This is
                       where knowledge about the session's port values has to live.
  * step memory  h,c - an LSTM that ticks every hex step, for navigation. It sees the
                       observation plus z.

Why two: a single step-level LSTM learned to navigate but stayed 50/50 between ports
(see EXPERIMENTS.md). A reward has to survive ~20 navigation steps before the next
choice, and gradient descent didn't find that solution.

The auxiliary head predicts P(reward) at each port from the trial memory. It's trained
only on outcomes the agent experiences (no privileged info), and doubles as a direct
readout of the agent's port values.
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical

class MazeAgent(nn.Module):
    def __init__(self, obs_dim, n_actions=6, hidden=128, embed=128, trial_hidden=64):
        super().__init__()
        self.hidden, self.trial_hidden = hidden, trial_hidden
        self.encoder = nn.Sequential(nn.Linear(obs_dim, embed), nn.ReLU())
        self.lstm = nn.LSTMCell(embed + trial_hidden, hidden)
        self.trial_gru = nn.GRUCell(obs_dim, trial_hidden)
        self.policy = nn.Linear(hidden + trial_hidden, n_actions)
        self.value = nn.Linear(hidden + trial_hidden, 1)
        self.reward_pred = nn.Linear(trial_hidden, 3)
        nn.init.orthogonal_(self.policy.weight, 0.01)
        nn.init.zeros_(self.policy.bias)

    def initial_state(self, batch, device="cpu"):
        z = lambda d: torch.zeros(batch, d, device=device)
        return (z(self.hidden), z(self.hidden), z(self.trial_hidden))

    def forward(self, obs, mask, state):
        """
        obs: (B, obs_dim)  mask: (B, 6) bool of allowed actions  state: (h, c, z)
        Returns a masked action distribution, value (B,), and the new state.
        Reward-prediction logits (B, 3) from this call are left in self.last_reward_logits.
        """
        h, c, z = state
        h, c = self.lstm(torch.cat([self.encoder(obs), z], -1), (h, c))
        feat = torch.cat([h, z], -1)
        logits = self.policy(feat).masked_fill(~mask, -1e9)
        self.last_reward_logits = self.reward_pred(z)
        return Categorical(logits=logits), self.value(feat).squeeze(-1), (h, c, z)

    def end_trials(self, state, obs, trial_ends):
        """
        Tick the trial memory for every env whose trial just ended, feeding it the
        observation the agent sees right then (obs returned by env.step).
        trial_ends is env info["trial_end"]; only which envs ended is used.
        """
        if not trial_ends:
            return state
        h, c, z = state
        ended = torch.zeros(z.shape[0], 1, device=z.device)
        ended[[i for i, _ in trial_ends]] = 1.0
        z = ended * self.trial_gru(obs, z) + (1 - ended) * z
        return (h, c, z)
