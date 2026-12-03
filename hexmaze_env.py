"""
hexmaze_env.py

A vectorized hex maze environment for training neural RL agents on the
Berke Lab hex maze task, built on the `hexmaze` package.

One episode = one SESSION, made of several BLOCKS of trials:
  - probability-shift session: the maze stays fixed; the reward
    probabilities of ports A/B/C are reshuffled at each block change.
  - barrier-shift session: the reward probabilities stay fixed; one barrier
    moves at each block change (sequences from barrier_sequence_database).

Within a session, each TRIAL starts at the port where the last one ended.
The agent moves hex by hex (6 hex directions, masked to open neighbors) until
it reaches one of the two OTHER ports, which pays 1 with that port's reward
probability. Then the next trial starts from there, exactly like the rat
(and like BaseHexLearner.simulate).

The agent is never told the session type, the block boundaries, or the reward
probabilities: it has to infer them from experience. That's what makes a
recurrent agent necessary, and what makes its hidden state worth probing.
"""

from dataclasses import dataclass, field
import random

import networkx as nx
import numpy as np
import pandas as pd

import hexmaze as hm
from hexmaze.core import get_standard_hex_centroids

PORTS = [1, 2, 3]  # hex ids of ports A, B, C
N_DIRS = 6         # hex directions, 60 degrees apart (any one hex uses at most 3 of them)
STUCK_LIMIT = 2000  # emergency only: steps in one trial before the session is abandoned

# Fixed hex indexing: hex ids (1..49) <-> indices 0..48, used for one-hots and arrays
_CENTROIDS = get_standard_hex_centroids()         # hex id -> (x, y)
HEXES = sorted(_CENTROIDS)                        # index -> hex id, (49,)
N_HEX = len(HEXES)                                # 49
HEX_TO_IDX = {h: i for i, h in enumerate(HEXES)}  # hex id -> index
PORT_IDX = [HEX_TO_IDX[p] for p in PORTS]         # port 0/1/2 (A/B/C) -> index


def _direction(from_hex, to_hex):
    """Which of the 6 hex directions (0..5, 60 degrees apart) to_hex is from from_hex."""
    (x0, y0), (x1, y1) = _CENTROIDS[from_hex], _CENTROIDS[to_hex]
    angle = np.degrees(np.arctan2(y1 - y0, x1 - x0))
    # Neighbors sit at 30, 90, ..., 330 degrees: 30 -> 0, 90 -> 1, ..., 330 -> 5
    return int(round((angle - 30) / 60)) % N_DIRS


# Startup check that _direction is one-to-one: no hex has two neighbors in the same
# direction. EMPTY_NEXT (49, 6) is the neighbor index in each direction on the empty
# maze (-1 = maze edge); nothing else uses it.
_EMPTY = hm.create_empty_hex_maze()
EMPTY_NEXT = -np.ones((N_HEX, N_DIRS), dtype=np.int64)
for _hex in _EMPTY.nodes:
    for _neighbor in _EMPTY.neighbors(_hex):
        _dir = _direction(_hex, _neighbor)
        assert EMPTY_NEXT[HEX_TO_IDX[_hex], _dir] == -1, "two neighbors in one direction"
        EMPTY_NEXT[HEX_TO_IDX[_hex], _dir] = HEX_TO_IDX[_neighbor]


@dataclass
class MazeInfo:
    """Everything the env needs about one maze configuration, precomputed."""
    barriers: frozenset
    next_idx: np.ndarray   # (49, 6) index of the hex in each direction, -1 if blocked
    port_dist: np.ndarray  # (3, 49) shortest-path distance to each port (-1 for barrier hexes)


_MAZE_CACHE = {}  # barriers -> MazeInfo, so each maze is only computed once


def maze_info(barriers):
    """MazeInfo for a set of barrier hex ids (cached)."""
    barriers = frozenset(int(b) for b in barriers)
    if barriers in _MAZE_CACHE:
        return _MAZE_CACHE[barriers]
    graph = hm.maze_to_graph(set(barriers))  # open hexes as nodes, adjacent open hexes as edges
    next_idx = -np.ones((N_HEX, N_DIRS), dtype=np.int64)  # (49, 6), -1 = blocked / edge
    for hex_id in graph.nodes:
        for neighbor in graph.neighbors(hex_id):
            next_idx[HEX_TO_IDX[hex_id], _direction(hex_id, neighbor)] = HEX_TO_IDX[neighbor]
    port_dist = -np.ones((3, N_HEX), dtype=np.int64)  # (3, 49)
    # Breadth-first search from each port gives the distance from every reachable hex
    for port_num, port_hex in enumerate(PORTS):
        for hex_id, dist in nx.single_source_shortest_path_length(graph, port_hex).items():
            port_dist[port_num, HEX_TO_IDX[hex_id]] = dist
    info = MazeInfo(barriers, next_idx, port_dist)
    _MAZE_CACHE[barriers] = info
    return info


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

@dataclass
class SessionConfig:
    maze_source: str = "full"                 # "full" (barrier_sequence_database) or "training"
    n_blocks: int = 3
    trials_per_block: tuple = (30, 50)        # sampled uniformly per block
    reward_prob_sets: tuple = ((0.9, 0.5, 0.1),)  # add e.g. (0.8, 0.4, 0.1) for variety
    p_barrier_session: float = 0.5            # fraction of sessions that are barrier shift


@dataclass
class Session:
    kind: str                     # "prob" or "barrier"
    mazes: list                   # one MazeInfo per block
    probs: list                   # one (pA, pB, pC) per block
    block_lengths: list           # number of trials in each block
    start_port: int = field(default_factory=lambda: random.randrange(3))


class SessionSampler:
    """
    Builds sessions from the barrier sequence database. Sequences are split into
    train/test by index, and no maze from a test sequence is ever used in
    training, so evaluation is on unseen mazes.

    If training_db_path is given (training_maze_database.pkl), it also holds a pool
    of early-training mazes (all three paths the same length, 15 by default) for
    sessions with config.maze_source == "training". Those are always
    probability-type sessions on a fixed maze.

    `config` can be swapped out between curriculum stages; sessions already
    running finish under the config they started with.
    """

    def __init__(self, db_path, config=SessionConfig(), test_frac=0.05, seed=0,
                 training_db_path=None, training_path_len=15):
        self.config = config
        # Own RNG for the train/test split, so the split depends only on `seed`
        rng = random.Random(seed)
        self.training = None
        if training_db_path is not None:
            training_db = pd.read_pickle(training_db_path)
            # Curriculum mazes: all three port-to-port paths have length training_path_len
            training_pool = [frozenset(int(b) for b in m)
                             for m, lens in zip(training_db["barriers"], training_db["reward_path_lengths"])
                             if list(lens) == [training_path_len] * 3]
            training_pool.sort(key=sorted)  # fixed order before shuffling, for reproducibility
            rng.shuffle(training_pool)
            n_test = int(len(training_pool) * test_frac)
            self.training = {"test": training_pool[:n_test], "train": training_pool[n_test:]}
        db = pd.read_pickle(db_path)
        # Each sequence is a list of mazes, each one barrier move from the last
        seqs = [[frozenset(int(b) for b in m) for m in s] for s in db["barrier_sequence"]]
        seqs = [s for s in seqs if len(s) >= config.n_blocks]  # long enough for one session
        rng.shuffle(seqs)
        n_test = int(len(seqs) * test_frac)
        test_seqs, train_seqs = seqs[:n_test], seqs[n_test:]
        # Train sequences that share any maze with a test sequence are dropped, so no
        # test maze is ever trained on
        test_mazes = {m for s in test_seqs for m in s}
        self.splits = {
            "train": {
                "seqs": [s for s in train_seqs if not set(s) & test_mazes],
                "mazes": sorted({m for s in train_seqs for m in s} - test_mazes, key=sorted),
            },
            "test": {"seqs": test_seqs, "mazes": sorted(test_mazes, key=sorted)},
        }

    def sample(self, split="train", kind=None):
        """A new Session from the given split. kind: "prob", "barrier" or None (random)."""
        config, split_data = self.config, self.splits[split]
        if kind is None:
            kind = "barrier" if random.random() < config.p_barrier_session else "prob"
        block_lengths = [random.randint(*config.trials_per_block) for _ in range(config.n_blocks)]
        base_probs = list(random.choice(config.reward_prob_sets))
        if config.maze_source == "training":
            kind = "prob"  # curriculum sessions are always probability-type

        # Barrier shift: consecutive mazes from one sequence, probabilities fixed
        if kind == "barrier":
            barrier_seq = random.choice(split_data["seqs"])
            start_idx = random.randint(0, len(barrier_seq) - config.n_blocks)
            mazes = [maze_info(m) for m in barrier_seq[start_idx:start_idx + config.n_blocks]]
            random.shuffle(base_probs)
            probs = [tuple(base_probs)] * config.n_blocks
        # Probability shift: one maze, probabilities reshuffled each block
        else:
            maze_pool = self.training[split] if config.maze_source == "training" else split_data["mazes"]
            maze = maze_info(random.choice(maze_pool))
            mazes = [maze] * config.n_blocks
            probs = []
            for _ in range(config.n_blocks):
                # Reshuffle until the best port actually moves (if the ports differ at all)
                while True:
                    random.shuffle(base_probs)
                    if not probs or len(set(base_probs)) == 1 or int(np.argmax(base_probs)) != int(np.argmax(probs[-1])):
                        break
                probs.append(tuple(base_probs))
        return Session(kind, mazes, probs, block_lengths)


# ---------------------------------------------------------------------------
# Vectorized environment
# ---------------------------------------------------------------------------

class HexMazeVecEnv:
    """
    n_envs independent sessions stepped together. Sessions auto-reset when they
    end; `done` marks the last step of a session so the agent can reset its memory.

    Observation (float32 vector):
        one-hot current hex                     (49)
        open-direction mask                     (6)
        one-hot previous action                 (6)
        previous reward                         (1)
        trial-start flag (just arrived at port) (1)

    The agent never sees the maze layout: only which directions are open from the
    hex it's on. It has to learn each maze (and each barrier move) by exploring.
    """

    def __init__(self, sampler, n_envs=32, split="train",
                 kind=None):
        self.sampler, self.n_envs, self.split, self.kind = sampler, n_envs, split, kind
        self.obs_dim = N_HEX + N_DIRS + N_DIRS + 2  # 49 + 6 + 6 + 2 = 63
        # Per-env state, each (n_envs,)
        self.sessions = [None] * n_envs
        self.current_hex = np.zeros(n_envs, dtype=np.int64)       # hex index 0..48
        self.trial_start_port = np.zeros(n_envs, dtype=np.int64)  # 0..2
        self.block = np.zeros(n_envs, dtype=np.int64)
        self.trial_in_block = np.zeros(n_envs, dtype=np.int64)
        self.trial = np.zeros(n_envs, dtype=np.int64)             # trial number in the session
        self.steps_in_trial = np.zeros(n_envs, dtype=np.int64)
        self.prev_action = -np.ones(n_envs, dtype=np.int64)       # -1 = no action yet
        self.prev_reward = np.zeros(n_envs, dtype=np.float32)
        self.at_trial_start = np.ones(n_envs, dtype=np.float32)   # 1 = just arrived at a port

    # -- helpers ------------------------------------------------------------
    def maze(self, i):
        # MazeInfo of env i's current block
        return self.sessions[i].mazes[self.block[i]]

    def probs(self, i):
        # (pA, pB, pC) of env i's current block
        return self.sessions[i].probs[self.block[i]]

    def _reset_one(self, i):
        # Start a new session in slot i, at its start port with everything zeroed
        session = self.sampler.sample(self.split, self.kind)
        self.sessions[i] = session
        self.trial_start_port[i] = session.start_port
        self.current_hex[i] = PORT_IDX[session.start_port]
        self.block[i] = self.trial_in_block[i] = self.trial[i] = self.steps_in_trial[i] = 0
        self.prev_action[i], self.prev_reward[i], self.at_trial_start[i] = -1, 0.0, 1.0

    def action_mask(self):
        """Which of the 6 directions are open from each agent's current hex."""
        # n_envs rows of (6,) -> (n_envs, 6) bool
        return np.stack([self.maze(i).next_idx[self.current_hex[i]] >= 0 for i in range(self.n_envs)])

    def obs(self):
        """Observation for every env: (n_envs, 63) float32. Layout in the class docstring."""
        obs = np.zeros((self.n_envs, self.obs_dim), dtype=np.float32)  # (n_envs, 63)
        obs[np.arange(self.n_envs), self.current_hex] = 1.0            # [0:49] current hex one-hot
        obs[:, N_HEX:N_HEX + N_DIRS] = self.action_mask()              # [49:55] open directions
        # [55:61] previous action one-hot (all zeros at a session's first step)
        has_prev = self.prev_action >= 0
        obs[np.where(has_prev)[0], N_HEX + N_DIRS + self.prev_action[has_prev]] = 1.0
        offset = N_HEX + 2 * N_DIRS                                    # 61
        obs[:, offset] = self.prev_reward                              # [61] reward just received
        obs[:, offset + 1] = self.at_trial_start                       # [62] port-arrival flag
        return obs

    def reset(self):
        """Start a new session in every slot. Returns obs (n_envs, 63), mask (n_envs, 6)."""
        for i in range(self.n_envs):
            self._reset_one(i)
        return self.obs(), self.action_mask()

    # -- step ---------------------------------------------------------------
    def step(self, actions):
        """
        actions: (n_envs,) direction in 0..5 (must be an open direction).
        Returns obs (n_envs, 63), mask (n_envs, 6), reward (n_envs,), done (n_envs,), info
        where info["trial_end"] lists (env, trial record) for every trial that finished
        this step and info["stuck"] lists emergency-stopped envs.
        """
        reward = np.zeros(self.n_envs, dtype=np.float32)  # (n_envs,)
        done = np.zeros(self.n_envs, dtype=bool)          # (n_envs,)
        trial_ends, stuck = [], []

        for i, action in enumerate(actions):
            # Move one hex
            maze = self.maze(i)
            next_hex = maze.next_idx[self.current_hex[i], action]
            assert next_hex >= 0, "agent chose a blocked direction"
            self.current_hex[i] = next_hex
            self.steps_in_trial[i] += 1
            self.prev_action[i] = action
            self.at_trial_start[i] = 0.0
            self.prev_reward[i] = 0.0

            # Did it reach one of the two other ports? (The start port doesn't count.)
            start_port = self.trial_start_port[i]
            arrived = [k for k in range(3) if k != start_port and PORT_IDX[k] == next_hex]
            if not arrived:
                # No timeouts: a trial lasts until the agent reaches a goal port. The only
                # exception is an emergency stop for an agent that's truly stuck, which
                # abandons the whole session (reported in info["stuck"]); it should never
                # happen in a working agent.
                if self.steps_in_trial[i] >= STUCK_LIMIT:
                    stuck.append(i)
                    done[i] = True
                    self._reset_one(i)
                continue

            # --- trial ends at a goal port ---
            probs = self.probs(i)
            end_port = arrived[0]
            trial_reward = float(random.random() < probs[end_port])  # 1 with that port's probability
            reward[i] += trial_reward
            self.prev_reward[i] = trial_reward
            trial_ends.append((i, dict(
                kind=self.sessions[i].kind, trial=int(self.trial[i]), block=int(self.block[i]),
                trial_in_block=int(self.trial_in_block[i]), start_port=int(start_port),
                end_port=end_port, reward=trial_reward, steps=int(self.steps_in_trial[i]),
                # shortest possible path to the port it actually reached
                optimal_steps=int(maze.port_dist[end_port, PORT_IDX[start_port]]),
                # reward probabilities and shortest distances (from the start port) of A/B/C
                pA=probs[0], pB=probs[1], pC=probs[2],
                dA=int(maze.port_dist[0, PORT_IDX[start_port]]), dB=int(maze.port_dist[1, PORT_IDX[start_port]]),
                dC=int(maze.port_dist[2, PORT_IDX[start_port]]),
                # the available port with the higher reward probability, or None if they tie
                # (e.g. all ports at 100%), when "better port" isn't defined
                best_available=(None if len({probs[k] for k in range(3) if k != start_port}) == 1 else
                                int(max((k for k in range(3) if k != start_port), key=lambda k: probs[k]))),
            )))

            # Next trial starts from this port
            self.trial[i] += 1
            self.trial_in_block[i] += 1
            self.steps_in_trial[i] = 0
            self.trial_start_port[i] = end_port
            self.at_trial_start[i] = 1.0

            # Block over -> next block; last block over -> session over, start a new one
            session = self.sessions[i]
            if self.trial_in_block[i] >= session.block_lengths[self.block[i]]:
                self.block[i] += 1
                self.trial_in_block[i] = 0
                if self.block[i] >= len(session.block_lengths):
                    done[i] = True
                    self._reset_one(i)

        return self.obs(), self.action_mask(), reward, done, {"trial_end": trial_ends, "stuck": stuck}
