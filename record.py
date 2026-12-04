"""
record.py

Run a trained agent through held-out sessions and save, for every step, its LSTM
hidden state plus everything you might want to probe for. Works for both agents:
for a transformer checkpoint (train_transformer.py), h.npy holds the final-layer
residual stream at the newest token (N, d_model), and there is no c.npy or z.npy.

    h, c                     step-level LSTM hidden / cell state        (N, 128)
    z                        trial-level GRU state                      (N, 64)
    hex                      hex id the agent is on
    session, kind            session index, "prob"/"barrier"
    block, trial, trial_in_block, start_port (0-2)
    pA, pB, pC               true reward probability of ports A/B/C
    distA, distB, distC      shortest-path distance to A/B/C from the current hex
    steps_since_block_change
    reward, at_trial_start

N = total recorded steps across all sessions. h.npy, c.npy, z.npy and steps.csv are
row-aligned: row k of each is the same step. Each row is one moment: the agent is on
`hex`, has just read that step's observation (which includes `reward`, received on
arriving there), and is about to choose its move. Its labels describe that moment, and
h, c, z are the states right after reading the observation, before the move. Also saves one row per trial
(trials.csv) for behavior plots.

    python record.py --run runs/agent --db .../barrier_sequence_database.pkl --sessions 200
    python record.py ... --untrained     # same thing with random weights: the probe baseline
"""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from agent import MazeAgent
from transformer_agent import TransformerAgent
from hexmaze_env import HEXES, HexMazeVecEnv, SessionConfig, SessionSampler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--db", required=True)
    parser.add_argument("--sessions", type=int, default=200)
    parser.add_argument("--split", default="test")
    parser.add_argument("--kind", default=None, help="'prob' or 'barrier' to record only one session type")
    parser.add_argument("--untrained", action="store_true",
                   help="record a freshly initialized agent instead (the probe baseline)")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for sessions, rewards, actions and the untrained weights")
    args = parser.parse_args()
    # Same seed -> same recording. Python's random picks sessions and draws rewards;
    # torch samples actions (and sets the weights of an --untrained agent).
    random.seed(args.seed); torch.manual_seed(args.seed)

    checkpoint = torch.load(Path(args.run) / "agent.pt", map_location="cpu")
    train_args = checkpoint["args"]  # the settings the agent was trained with
    is_transformer = "window" in train_args
    if is_transformer:
        agent = TransformerAgent(checkpoint["obs_dim"], d_model=train_args["d_model"], n_layers=train_args["n_layers"],
                                 n_heads=train_args["n_heads"], window=train_args["window"], d_mlp=train_args["d_mlp"])
    else:
        agent = MazeAgent(checkpoint["obs_dim"], hidden=train_args["hidden"], trial_hidden=train_args["trial_hidden"])
    if not args.untrained:
        agent.load_state_dict(checkpoint["model"])
    agent.eval()
    # (--untrained keeps the random initial weights: same architecture, no learning)

    # Always records the full task (stage 3), on held-out mazes by default. The sampler
    # gets the TRAINING seed, because that seed sets the train/test maze split.
    sampler = SessionSampler(args.db, SessionConfig(p_barrier_session=train_args["p_barrier"]), seed=train_args["seed"])
    n_sessions = args.sessions
    env = HexMazeVecEnv(sampler, n_envs=n_sessions, split=args.split,
                        kind=args.kind)
    # One env slot per session; only each slot's first session is recorded
    obs, mask = env.reset()                              # (n_sessions, 63), (n_sessions, 6)
    if is_transformer:
        # Empty key/value cache (session id -1 = nothing to attend to) and a session id per slot
        cache = agent.empty_cache(n_sessions)
        sess = torch.zeros(n_sessions, dtype=torch.long)
    else:
        state = agent.initial_state(n_sessions)          # h, c: (n_sessions, 128), z: (n_sessions, 64)
    finished = np.zeros(n_sessions, dtype=bool)          # slot has finished its first session
    since_change = np.zeros(n_sessions, dtype=np.int64)  # steps since the last block change
    prev_block = env.block.copy()                        # (n_sessions,), to detect block changes
    # rows: one dict per recorded step (-> steps.csv). h/c/z_steps: one (n_live, dim)
    # array per env step, stacked at the end into (N, dim).
    rows, h_steps, c_steps, z_steps, trials = [], [], [], [], []
    n_stuck = 0  # sessions abandoned by the emergency limit (see hexmaze_env.STUCK_LIMIT)

    with torch.no_grad():
        while not finished.all():
            live = ~finished  # (n_sessions,) bool: slots still in their first session
            since_change = np.where(env.block != prev_block, 0, since_change + 1)
            prev_block = env.block.copy()
            # Labels: where the agent is now, before this step's move (matches obs)
            for i in np.where(live)[0]:
                maze = env.maze(i)
                rows.append(dict(
                    session=i, kind=env.sessions[i].kind, hex=HEXES[env.current_hex[i]],
                    block=int(env.block[i]), trial=int(env.trial[i]),
                    trial_in_block=int(env.trial_in_block[i]),
                    start_port=int(env.trial_start_port[i]),
                    pA=env.probs(i)[0], pB=env.probs(i)[1], pC=env.probs(i)[2],
                    distA=int(maze.port_dist[0, env.current_hex[i]]), distB=int(maze.port_dist[1, env.current_hex[i]]),
                    distC=int(maze.port_dist[2, env.current_hex[i]]),
                    steps_since_block_change=int(since_change[i]),
                    reward=float(env.prev_reward[i]), at_trial_start=float(env.at_trial_start[i]),
                ))
            # Read obs; record the states right after reading it, in the same order as the rows
            if is_transformer:
                dist, _, cache = agent.step(torch.as_tensor(obs), sess, torch.as_tensor(mask), cache)
                h_steps.append(agent.last_features.numpy()[live])                          # (n_live, d_model)
            else:
                dist, _, state = agent(torch.as_tensor(obs), torch.as_tensor(mask), state)
                h_steps.append(state[0].numpy()[live]); c_steps.append(state[1].numpy()[live])  # (n_live, 128) each
                z_steps.append(state[2].numpy()[live])                                          # (n_live, 64)
            # Move
            obs, mask, _, done, info = env.step(dist.sample().numpy())
            if is_transformer:
                sess += torch.as_tensor(done)              # new session -> old tokens masked out
            else:
                state = agent.update_trial_memory(state, torch.as_tensor(obs), info["trial_end"])
            trials += [dict(session=i, **t) for i, t in info["trial_end"] if not finished[i]]
            n_stuck += sum(1 for i in info["stuck"] if not finished[i])
            finished |= done

    out_dir = Path(args.run) / f"recording_{args.split}{'_untrained' if args.untrained else ''}"
    out_dir.mkdir(exist_ok=True)
    np.save(out_dir / "h.npy", np.concatenate(h_steps))                                                    # (N, 128)
    if not is_transformer:
        np.save(out_dir / "c.npy", np.concatenate(c_steps)); np.save(out_dir / "z.npy", np.concatenate(z_steps))  # (N, 128), (N, 64)
    pd.DataFrame(rows).to_csv(out_dir / "steps.csv", index=False)
    pd.DataFrame(trials).to_csv(out_dir / "trials.csv", index=False)
    print(f"saved {len(rows)} steps / {len(trials)} trials from {n_sessions} sessions to {out_dir}"
          f" ({n_stuck} sessions abandoned as stuck)")


if __name__ == "__main__":
    main()
