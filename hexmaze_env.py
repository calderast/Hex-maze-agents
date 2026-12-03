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

PORTS = [1, 2, 3]
N_DIRS = 6
STUCK_LIMIT = 2000  # emergency only: steps in one trial before the session is abandoned

# Fixed hex indexing (hex id -> 0..48) and the neighbor in each of the 6
# directions on the empty maze (-1 where the maze edge is).
_CENTROIDS = get_standard_hex_centroids()
HEXES = sorted(_CENTROIDS)
N_HEX = len(HEXES)
HEX_TO_IDX = {h: i for i, h in enumerate(HEXES)}
PORT_IDX = [HEX_TO_IDX[p] for p in PORTS]


def _direction(from_hex, to_hex):
    """Which of the 6 hex directions (0..5, 60 degrees apart) to_hex is from from_hex."""
    (x0, y0), (x1, y1) = _CENTROIDS[from_hex], _CENTROIDS[to_hex]
    angle = np.degrees(np.arctan2(y1 - y0, x1 - x0))
    return int(round((angle - 30) / 60)) % N_DIRS


_EMPTY = hm.create_empty_hex_maze()
EMPTY_NEXT = -np.ones((N_HEX, N_DIRS), dtype=np.int64)
for _h in _EMPTY.nodes:
    for _n in _EMPTY.neighbors(_h):
        _d = _direction(_h, _n)
        assert EMPTY_NEXT[HEX_TO_IDX[_h], _d] == -1, "two neighbors in one direction"
        EMPTY_NEXT[HEX_TO_IDX[_h], _d] = HEX_TO_IDX[_n]


@dataclass
class MazeInfo:
    """Everything the env needs about one maze configuration, precomputed."""
    barriers: frozenset
    next_idx: np.ndarray   # (N_HEX, 6) index of the hex in each direction, -1 if blocked
    port_dist: np.ndarray  # (3, N_HEX) shortest-path distance to each port (-1 for barrier hexes)


_MAZE_CACHE = {}


def maze_info(barriers):
    barriers = frozenset(int(b) for b in barriers)
    if barriers in _MAZE_CACHE:
        return _MAZE_CACHE[barriers]
    graph = hm.maze_to_graph(set(barriers))
    next_idx = -np.ones((N_HEX, N_DIRS), dtype=np.int64)
    for h in graph.nodes:
        for n in graph.neighbors(h):
            next_idx[HEX_TO_IDX[h], _direction(h, n)] = HEX_TO_IDX[n]
    port_dist = -np.ones((3, N_HEX), dtype=np.int64)
    for k, p in enumerate(PORTS):
        for h, d in nx.single_source_shortest_path_length(graph, p).items():
            port_dist[k, HEX_TO_IDX[h]] = d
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
    block_lengths: list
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
        rng = random.Random(seed)
        self.training = None
        if training_db_path is not None:
            tdb = pd.read_pickle(training_db_path)
            pool = [frozenset(int(b) for b in m) for m, lens in zip(tdb["barriers"], tdb["reward_path_lengths"])
                    if list(lens) == [training_path_len] * 3]
            pool.sort(key=sorted)
            rng.shuffle(pool)
            n_test = int(len(pool) * test_frac)
            self.training = {"test": pool[:n_test], "train": pool[n_test:]}
        db = pd.read_pickle(db_path)
        seqs = [[frozenset(int(b) for b in m) for m in s] for s in db["barrier_sequence"]]
        seqs = [s for s in seqs if len(s) >= config.n_blocks]
        rng.shuffle(seqs)
        n_test = int(len(seqs) * test_frac)
        test_seqs, train_seqs = seqs[:n_test], seqs[n_test:]
        test_mazes = {m for s in test_seqs for m in s}
        self.splits = {
            "train": {
                "seqs": [s for s in train_seqs if not set(s) & test_mazes],
                "mazes": sorted({m for s in train_seqs for m in s} - test_mazes, key=sorted),
            },
            "test": {"seqs": test_seqs, "mazes": sorted(test_mazes, key=sorted)},
        }

    def sample(self, split="train", kind=None):
        cfg, data = self.config, self.splits[split]
        if kind is None:
            kind = "barrier" if random.random() < cfg.p_barrier_session else "prob"
        lengths = [random.randint(*cfg.trials_per_block) for _ in range(cfg.n_blocks)]
        base = list(random.choice(cfg.reward_prob_sets))
        if cfg.maze_source == "training":
            kind = "prob"

        if kind == "barrier":
            seq = random.choice(data["seqs"])
            start = random.randint(0, len(seq) - cfg.n_blocks)
            mazes = [maze_info(m) for m in seq[start:start + cfg.n_blocks]]
            random.shuffle(base)
            probs = [tuple(base)] * cfg.n_blocks
        else:
            pool = self.training[split] if cfg.maze_source == "training" else data["mazes"]
            maze = maze_info(random.choice(pool))
            mazes = [maze] * cfg.n_blocks
            probs = []
            for _ in range(cfg.n_blocks):
                # Reshuffle until the best port actually moves (if the ports differ at all)
                while True:
                    random.shuffle(base)
                    if not probs or len(set(base)) == 1 or int(np.argmax(base)) != int(np.argmax(probs[-1])):
                        break
                probs.append(tuple(base))
        return Session(kind, mazes, probs, lengths)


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
        self.sampler, self.n, self.split, self.kind = sampler, n_envs, split, kind
        self.obs_dim = N_HEX + N_DIRS + N_DIRS + 2
        self.sessions = [None] * n_envs
        self.cur = np.zeros(n_envs, dtype=np.int64)
        self.trial_start_port = np.zeros(n_envs, dtype=np.int64)  # 0..2
        self.block = np.zeros(n_envs, dtype=np.int64)
        self.trial_in_block = np.zeros(n_envs, dtype=np.int64)
        self.trial = np.zeros(n_envs, dtype=np.int64)
        self.steps_in_trial = np.zeros(n_envs, dtype=np.int64)
        self.prev_action = -np.ones(n_envs, dtype=np.int64)
        self.prev_reward = np.zeros(n_envs, dtype=np.float32)
        self.at_trial_start = np.ones(n_envs, dtype=np.float32)

    # -- helpers ------------------------------------------------------------
    def maze(self, i):
        return self.sessions[i].mazes[self.block[i]]

    def probs(self, i):
        return self.sessions[i].probs[self.block[i]]

    def _reset_one(self, i):
        s = self.sampler.sample(self.split, self.kind)
        self.sessions[i] = s
        self.trial_start_port[i] = s.start_port
        self.cur[i] = PORT_IDX[s.start_port]
        self.block[i] = self.trial_in_block[i] = self.trial[i] = self.steps_in_trial[i] = 0
        self.prev_action[i], self.prev_reward[i], self.at_trial_start[i] = -1, 0.0, 1.0

    def action_mask(self):
        """Which of the 6 directions are open from each agent's current hex."""
        return np.stack([self.maze(i).next_idx[self.cur[i]] >= 0 for i in range(self.n)])

    def obs(self):
        o = np.zeros((self.n, self.obs_dim), dtype=np.float32)
        o[np.arange(self.n), self.cur] = 1.0
        o[:, N_HEX:N_HEX + N_DIRS] = self.action_mask()
        has_prev = self.prev_action >= 0
        o[np.where(has_prev)[0], N_HEX + N_DIRS + self.prev_action[has_prev]] = 1.0
        k = N_HEX + 2 * N_DIRS
        o[:, k] = self.prev_reward
        o[:, k + 1] = self.at_trial_start
        return o

    def reset(self):
        for i in range(self.n):
            self._reset_one(i)
        return self.obs(), self.action_mask()

    # -- step ---------------------------------------------------------------
    def step(self, actions):
        """
        actions: (n_envs,) direction in 0..5 (must be an open direction).
        Returns obs, mask, reward, done, info where info["trial_end"] lists
        (env, trial record) for every trial that finished this step.
        """
        reward = np.zeros(self.n, dtype=np.float32)
        done = np.zeros(self.n, dtype=bool)
        trial_ends, stuck = [], []

        for i, a in enumerate(actions):
            m = self.maze(i)
            nxt = m.next_idx[self.cur[i], a]
            assert nxt >= 0, "agent chose a blocked direction"
            self.cur[i] = nxt
            self.steps_in_trial[i] += 1
            self.prev_action[i] = a
            self.at_trial_start[i] = 0.0
            self.prev_reward[i] = 0.0

            start = self.trial_start_port[i]
            arrived = [k for k in range(3) if k != start and PORT_IDX[k] == nxt]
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
            end = arrived[0]
            r = float(random.random() < probs[end])
            reward[i] += r
            self.prev_reward[i] = r
            trial_ends.append((i, dict(
                kind=self.sessions[i].kind, trial=int(self.trial[i]), block=int(self.block[i]),
                trial_in_block=int(self.trial_in_block[i]), start_port=int(start),
                end_port=end, reward=r, steps=int(self.steps_in_trial[i]),
                # shortest possible path to the port it actually reached
                optimal_steps=int(m.port_dist[end, PORT_IDX[start]]),
                # reward probabilities and shortest distances (from the start port) of A/B/C
                pA=probs[0], pB=probs[1], pC=probs[2],
                dA=int(m.port_dist[0, PORT_IDX[start]]), dB=int(m.port_dist[1, PORT_IDX[start]]),
                dC=int(m.port_dist[2, PORT_IDX[start]]),
                # the available port with the higher reward probability, or None if they tie
                # (e.g. all ports at 100%), when "better port" isn't defined
                best_available=(None if len({probs[k] for k in range(3) if k != start}) == 1 else
                                int(max((k for k in range(3) if k != start), key=lambda k: probs[k]))),
            )))

            self.trial[i] += 1
            self.trial_in_block[i] += 1
            self.steps_in_trial[i] = 0
            self.trial_start_port[i] = end
            self.at_trial_start[i] = 1.0

            s = self.sessions[i]
            if self.trial_in_block[i] >= s.block_lengths[self.block[i]]:
                self.block[i] += 1
                self.trial_in_block[i] = 0
                if self.block[i] >= len(s.block_lengths):
                    done[i] = True
                    self._reset_one(i)

        return self.obs(), self.action_mask(), reward, done, {"trial_end": trial_ends, "stuck": stuck}
