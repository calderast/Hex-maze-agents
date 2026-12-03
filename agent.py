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
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical

class MazeAgent(nn.Module):
    def __init__(self, obs_dim, n_actions=6, hidden=128, embed=128, trial_hidden=64):
        super().__init__()
        self.hidden, self.trial_hidden = hidden, trial_hidden
        # Sizes below use the defaults: obs_dim 63, embed 128, hidden 128, trial_hidden 64

        # Observation -> features for the step LSTM
        self.encoder = nn.Sequential(nn.Linear(obs_dim, embed), nn.ReLU())  # 63 -> 128
        # Step memory: input is encoded observation + trial memory z
        self.lstm = nn.LSTMCell(embed + trial_hidden, hidden)  # 128+64 = 192 -> h, c: 128 each
        # Trial memory: reads the raw observation, only at port arrival
        self.trial_gru = nn.GRUCell(obs_dim, trial_hidden)     # 63 -> z: 64

        # Policy (actor) and value (critic) heads both read [h, z]
        self.policy = nn.Linear(hidden + trial_hidden, n_actions)  # 128+64 = 192 -> 6 action logits
        self.value = nn.Linear(hidden + trial_hidden, 1)           # 128+64 = 192 -> 1 value
        # Tiny initial policy weights -> near-uniform action probabilities at the start,
        # so early behavior is unbiased exploration
        nn.init.orthogonal_(self.policy.weight, 0.01)
        nn.init.zeros_(self.policy.bias)

    def initial_state(self, batch, device="cpu"):
        # All-zero (h, c, z): the agent starts each session knowing nothing about it
        # h: (B, 128), c: (B, 128), z: (B, 64)
        zeros = lambda size: torch.zeros(batch, size, device=device)
        return (zeros(self.hidden), zeros(self.hidden), zeros(self.trial_hidden))

    def forward(self, obs, mask, state):
        """
        obs: (B, obs_dim)  mask: (B, 6) bool of allowed actions  state: (h, c, z)
        Returns a masked action distribution, value (B,), and the new state.
        """
        h, c, z = state                                 # (B, 128), (B, 128), (B, 64)

        # One step of the step memory. z is an input here but is not changed
        encoded = self.encoder(obs)                     # (B, 63) -> (B, 128)
        lstm_input = torch.cat([encoded, z], -1)        # (B, 128+64) = (B, 192)
        h, c = self.lstm(lstm_input, (h, c))            # (B, 192) -> h, c: (B, 128) each
        features = torch.cat([h, z], -1)                # (B, 128+64) = (B, 192)

        # Blocked directions get logit -1e9, i.e. probability ~0
        logits = self.policy(features)                  # (B, 192) -> (B, 6)
        logits = logits.masked_fill(~mask, -1e9)        # (B, 6), mask: (B, 6)
        value = self.value(features).squeeze(-1)        # (B, 192) -> (B, 1) -> (B,)
        return Categorical(logits=logits), value, (h, c, z)

    def update_trial_memory(self, state, obs, trial_ends):
        """
        Tick the trial memory for every env whose trial just ended, feeding it the
        observation the agent sees right then (obs returned by env.step).
        trial_ends is env info["trial_end"]; only which envs ended is used.
        """
        if not trial_ends:
            return state
        h, c, z = state
        # ended[i] = 1 for envs that just reached a port, else 0
        ended = torch.zeros(z.shape[0], 1, device=z.device)  # (B, 1), broadcasts over z's 64
        ended[[i for i, _ in trial_ends]] = 1.0
        # Run the GRU on the whole batch, but keep the new z only where a trial ended
        new_z = self.trial_gru(obs, z)                       # (B, 63), (B, 64) -> (B, 64)
        z = ended * new_z + (1 - ended) * z                  # (B, 64)
        return (h, c, z)
