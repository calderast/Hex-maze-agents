"""
record.py

Run a trained agent through held-out sessions and save, for every step, its LSTM
hidden state plus everything you might want to probe for:

    h, c                     step-level LSTM hidden / cell state        (N, hidden)
    z                        trial-level GRU state                      (N, trial_hidden)
    predA/B/C                predicted P(reward) at each port. Only meaningful for agents
                             trained with --aux_coef > 0; otherwise that head is untrained
    hex                      hex id the agent is on
    session, kind            session index, "prob"/"barrier"
    block, trial, trial_in_block, start_port (0-2)
    probs                    true reward probability of ports A/B/C     (N, 3)
    dist_to_port             shortest-path distance to A/B/C           (N, 3)
    steps_since_block_change
    reward, at_trial_start

Also saves one row per trial (trials.csv) for behavior plots.

    python record.py --run runs/lstm_both --db .../barrier_sequence_database.pkl --sessions 200
    python record.py ... --untrained     # same thing with random weights: the probe baseline
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from agent import MazeAgent
from hexmaze_env import HEXES, HexMazeVecEnv, SessionConfig, SessionSampler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--db", required=True)
    p.add_argument("--sessions", type=int, default=200)
    p.add_argument("--split", default="test")
    p.add_argument("--kind", default=None, help="'prob' or 'barrier' to record only one session type")
    p.add_argument("--untrained", action="store_true",
                   help="record a freshly initialized agent instead (the probe baseline)")
    args = p.parse_args()

    ckpt = torch.load(Path(args.run) / "agent.pt", map_location="cpu")
    targs = ckpt["args"]
    agent = MazeAgent(ckpt["obs_dim"], hidden=targs["hidden"], trial_hidden=targs["trial_hidden"])
    if not args.untrained:
        agent.load_state_dict(ckpt["model"])
    agent.eval()

    # Always records the full task (stage 3), on held-out mazes by default
    sampler = SessionSampler(args.db, SessionConfig(p_barrier_session=targs["p_barrier"]), seed=targs["seed"])
    n = args.sessions
    env = HexMazeVecEnv(sampler, n_envs=n, split=args.split,
                        kind=args.kind)
    obs, mask = env.reset()
    state = agent.initial_state(n)
    finished = np.zeros(n, dtype=bool)
    since_change = np.zeros(n, dtype=np.int64)
    rows, hs, cs, zs, trials = [], [], [], [], []
    n_stuck = 0  # sessions abandoned by the emergency limit (see hexmaze_env.STUCK_LIMIT)

    with torch.no_grad():
        while not finished.all():
            block_before = env.block.copy()
            dist, _, state = agent(torch.as_tensor(obs), torch.as_tensor(mask), state)
            # labels describe the state the agent is in AFTER this step, matching h
            obs, mask, r, done, info = env.step(dist.sample().numpy())
            state = agent.end_trials(state, torch.as_tensor(obs), info["trial_end"])
            port_pred = torch.sigmoid(agent.last_reward_logits).numpy()
            trials += [dict(session=i, **t) for i, t in info["trial_end"] if not finished[i]]
            n_stuck += sum(1 for i in info["stuck"] if not finished[i])
            live = ~finished & ~done  # sessions that just ended were reset; skip that step
            since_change = np.where(env.block != block_before, 0, since_change + 1)
            for i in np.where(live)[0]:
                m = env.maze(i)
                rows.append(dict(
                    session=i, kind=env.sessions[i].kind, hex=HEXES[env.cur[i]],
                    block=int(env.block[i]), trial=int(env.trial[i]),
                    trial_in_block=int(env.trial_in_block[i]),
                    start_port=int(env.trial_start_port[i]),
                    pA=env.probs(i)[0], pB=env.probs(i)[1], pC=env.probs(i)[2],
                    distA=int(m.port_dist[0, env.cur[i]]), distB=int(m.port_dist[1, env.cur[i]]),
                    distC=int(m.port_dist[2, env.cur[i]]),
                    steps_since_block_change=int(since_change[i]),
                    reward=float(r[i]), at_trial_start=float(env.at_trial_start[i]),
                    predA=port_pred[i, 0], predB=port_pred[i, 1], predC=port_pred[i, 2],
                ))
            hs.append(state[0].numpy()[live]); cs.append(state[1].numpy()[live])
            zs.append(state[2].numpy()[live])
            finished |= done

    out = Path(args.run) / f"recording_{args.split}{'_untrained' if args.untrained else ''}"
    out.mkdir(exist_ok=True)
    np.save(out / "h.npy", np.concatenate(hs)); np.save(out / "c.npy", np.concatenate(cs))
    np.save(out / "z.npy", np.concatenate(zs))
    pd.DataFrame(rows).to_csv(out / "steps.csv", index=False)
    pd.DataFrame(trials).to_csv(out / "trials.csv", index=False)
    print(f"saved {len(rows)} steps / {len(trials)} trials from {n} sessions to {out}"
          f" ({n_stuck} sessions abandoned as stuck)")


if __name__ == "__main__":
    main()
