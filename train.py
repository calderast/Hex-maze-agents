"""
train.py

Train the agent on hex maze sessions (probability shift + barrier shift) with
A2C + GAE and truncated backprop through time.

    python train.py --db .../barrier_sequence_database.pkl --training_db .../training_maze_database.pkl

The recurrent state is carried across rollouts within a session (so memory spans the
whole session) and is zeroed when a session ends. Gradients only flow back
`--rollout` steps; that's the usual truncated-BPTT trade-off.

Curriculum (like rat training):
  1. "ports"        early-training mazes (all paths 15 hexes), every port pays 100%,
                    Learn that ports are worth reaching, and how.
                    -> advance when paths are < 1.5x the shortest route
  2. "probability"  same mazes, ports pay 0.9/0.5/0.1 and reshuffle each block.
                    -> advance when P(choose better port) > 0.65 in prob sessions
  3. "full"         the real task: 9-barrier mazes, probability AND barrier shifts.
Each stage must pass its criterion on 2 consecutive logs. A checkpoint is saved at
each stage change (agent_stage<k>.pt).

Objective: discounted reward with gamma = 0.9. A reward k steps away is worth 0.9^k,
so distance competes with reward probability: the agent should prefer a 0.9 port over a
0.5 port only if it's at most ~5.6 steps farther, which puts the trade-off right in the
range of path differences in the real mazes (0-8 hexes, median 4).

Logs go to runs/<name>/log.jsonl, checkpoints to runs/<name>/agent.pt.

One training update (the loop in main()):
  1. Rollout: run all n_envs sessions for `rollout` steps, storing action
     log-probabilities, values, entropies, rewards and session ends.
  2. Advantages: walking backwards, GAE estimates how much better each action turned
     out than the value network expected.
  3. Loss: make better-than-expected actions more likely (policy), pull values toward
     what happened (value), and keep some randomness (entropy bonus).
  4. One Adam step. The next rollout continues the same sessions.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from agent import MazeAgent
from hexmaze_env import HexMazeVecEnv, SessionConfig, SessionSampler


def format_metric(x):
    # Two decimals, or "  - " if the metric wasn't computed
    return "  - " if x is None else f"{x:.2f}"


def summarize_trials(trials):
    """Behavioral metrics from a list of trial records (see HexMazeVecEnv.step)."""
    if not trials:
        return {}
    out = {}
    # Each metric over all trials, prob-shift sessions and barrier-shift sessions
    # (keys like "all/reward", "prob/p_best")
    groups = {"all": trials, **{k: [t for t in trials if t["kind"] == k] for k in ("prob", "barrier")}}
    for name, ts in groups.items():
        if not ts:
            continue
        # Mean reward per trial (0 or 1 each)
        out[f"{name}/reward"] = float(np.mean([t["reward"] for t in ts]))
        # Steps taken / shortest path to the port reached (1.0 = perfect)
        out[f"{name}/path_ratio"] = float(np.mean([t["steps"] / t["optimal_steps"] for t in ts]))
        # Fraction of trials choosing the better of the two available ports. Trials
        # where they tie (best_available = None, e.g. stage 1) have no right answer.
        scored = [t for t in ts if t["best_available"] is not None]
        if scored:
            out[f"{name}/p_best"] = float(np.mean([t["end_port"] == t["best_available"] for t in scored]))
    return out


def evaluate_held_out(agent, sampler, n_sessions=64, split="test", device="cpu"):
    """Run complete sessions, sampling from the policy, on held-out mazes."""
    env = HexMazeVecEnv(sampler, n_envs=n_sessions, split=split)
    obs, mask = env.reset()
    state = agent.initial_state(n_sessions, device)
    # finished[i]: slot i has completed its first session
    finished = np.zeros(n_sessions, dtype=bool)
    trials = []
    with torch.no_grad():
        while not finished.all():
            dist, _, state = agent(torch.as_tensor(obs, device=device),
                                   torch.as_tensor(mask, device=device), state)
            # Sample (not argmax), as in training
            obs, mask, _, done, info = env.step(dist.sample().cpu().numpy())
            state = agent.end_trials(state, torch.as_tensor(obs, device=device), info["trial_end"])
            # Only count each slot's first session; finished slots auto-start a new one.
            # (Their memory isn't wiped, but their trials are no longer counted.)
            trials += [t for i, t in info["trial_end"] if not finished[i]]
            finished |= done
    return summarize_trials(trials)


def make_curriculum_stages(args):
    # Each stage: session config + an "advance" test on a log record. The last stage is
    # the full task, so it has no test.
    return [
        # Navigation only: every port pays. Missing metric (99) counts as failing.
        {"name": "ports",
         "config": SessionConfig(maze_source="training", reward_prob_sets=((1.0, 1.0, 1.0),)),
         "advance": lambda r: r.get("all/path_ratio", 99) < 1.5},
        # Port choice: 0.9/0.5/0.1, reshuffled each block
        {"name": "probability",
         "config": SessionConfig(maze_source="training", reward_prob_sets=((0.9, 0.5, 0.1),)),
         "advance": lambda r: r.get("prob/p_best", 0) > 0.65},
        {"name": "full",
         "config": SessionConfig(maze_source="full", p_barrier_session=args.p_barrier)},
    ]


def main():
    # Defaults are the main agent's settings
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True, help="barrier_sequence_database.pkl from the hexmaze repo")
    p.add_argument("--training_db", required=True,
                   help="training_maze_database.pkl from the hexmaze repo (Maze_Databases/), for the curriculum")
    p.add_argument("--name", default="agent")
    p.add_argument("--steps", type=float, default=20e6, help="total env steps")
    p.add_argument("--n_envs", type=int, default=32, help="sessions run in parallel")
    p.add_argument("--rollout", type=int, default=160, help="truncated BPTT length (~8 trials; must span several trials so memory of rewards can be learned)")
    p.add_argument("--hidden", type=int, default=128, help="step memory (LSTM) size")
    p.add_argument("--trial_hidden", type=int, default=64, help="trial memory (GRU) size")
    p.add_argument("--lr", type=float, default=7e-4, help="decays linearly to 10%% of this")
    p.add_argument("--gamma", type=float, default=0.9,
                   help="discount per step; sets how distance trades off against reward probability")
    # How far ahead GAE uses actual rewards vs. the value net's guesses
    # (1 = all actual rewards, 0 = one step, then the guess)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    # Entropy bonus weight, decaying linearly: explore early, commit late
    p.add_argument("--ent_start", type=float, default=0.05)
    p.add_argument("--ent_end", type=float, default=0.005)
    p.add_argument("--vf_coef", type=float, default=0.5, help="value loss weight")
    p.add_argument("--p_barrier", type=float, default=0.5, help="fraction of barrier-shift sessions")
    p.add_argument("--log_every", type=int, default=100, help="updates between logs")
    p.add_argument("--eval_every", type=int, default=500, help="updates between test evals")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    run_dir = Path("runs") / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(run_dir / "config.json", "w"), indent=2)

    stages = make_curriculum_stages(args)
    stage = 0
    passed = 0  # consecutive logs meeting the current stage's criterion
    # Draws a new session (mazes, probabilities, block lengths) whenever an env needs one
    sampler = SessionSampler(args.db, stages[0]["config"], seed=args.seed,
                             training_db_path=args.training_db)
    # n_envs sessions stepped together; a slot whose session ends starts a new one
    env = HexMazeVecEnv(sampler, n_envs=args.n_envs)
    print(f"stage 1/{len(stages)}: {stages[0]['name']}", flush=True)
    dev = args.device
    agent = MazeAgent(env.obs_dim, hidden=args.hidden, trial_hidden=args.trial_hidden).to(dev)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr)

    # state = (h, c, z): LSTM hidden, LSTM cell, trial memory
    obs, mask = env.reset()
    state = agent.initial_state(args.n_envs, dev)
    # Each update uses n_envs * rollout env steps
    n_updates = int(args.steps // (args.n_envs * args.rollout))
    # Behavior collected between logs
    recent_trials, n_stuck, t0 = [], 0, time.time()
    log = open(run_dir / "log.jsonl", "a")

    for update in range(1, n_updates + 1):
        # Linear schedules: entropy weight ent_start -> ent_end, lr -> 0.1 * lr
        frac = update / n_updates
        ent_coef = args.ent_start + frac * (args.ent_end - args.ent_start)
        for g in opt.param_groups:
            g["lr"] = args.lr * (1 - 0.9 * frac)

        # ---- 1. Rollout ----
        # One (n_envs,) tensor per step in each list. logps, values and ents keep their
        # gradients for the losses below.
        logps, values, ents, rewards, dones = [], [], [], [], []
        # Truncated BPTT: memory carries over from the last rollout (the agent still
        # remembers the whole session so far), but detach() stops gradients there, so
        # learning only flows back through these `rollout` steps.
        state = tuple(s.detach() for s in state)
        for _ in range(args.rollout):
            o = torch.as_tensor(obs, device=dev)
            m = torch.as_tensor(mask, device=dev)
            # Masked action distribution, value, and updated step memory (h, c)
            dist, v, state = agent(o, m, state)
            a = dist.sample()
            # r: reward, d: session ended. info["trial_end"]: (env, trial record) for
            # trials that just ended at a port; info["stuck"]: emergency-stopped envs.
            obs, mask, r, d, info = env.step(a.cpu().numpy())
            # Trial memory z ticks for envs that just reached a port (obs includes the reward)
            state = agent.end_trials(state, torch.as_tensor(obs, device=dev), info["trial_end"])
            recent_trials += [t for _, t in info["trial_end"]]
            n_stuck += len(info["stuck"])

            logps.append(dist.log_prob(a)); values.append(v); ents.append(dist.entropy())
            rewards.append(torch.as_tensor(r, device=dev))
            dones.append(torch.as_tensor(d, device=dev, dtype=torch.float32))
            # New session -> wipe memory (keep = 0 where a session just ended)
            keep = (1 - dones[-1]).unsqueeze(-1)
            state = tuple(s * keep for s in state)

        # ---- 2. Generalized advantage estimation ----
        # The rollout stops mid-session; next_v stands in for the rewards beyond it.
        with torch.no_grad():
            _, next_v, _ = agent(torch.as_tensor(obs, device=dev), torch.as_tensor(mask, device=dev), state)
        values_t = torch.stack(values)        # (rollout, n_envs)
        adv = torch.zeros_like(values_t)
        gae = torch.zeros(args.n_envs, device=dev)
        for t in reversed(range(args.rollout)):
            nv = next_v if t == args.rollout - 1 else values_t[t + 1]  # value after step t
            # 0 if step t ended a session: what follows belongs to a different session,
            # so it must not count toward step t.
            nonterm = 1 - dones[t]
            # TD error: reward + discounted value of where we landed, minus the value of
            # where we were. Positive = better than expected. Detached: fixed targets.
            delta = rewards[t] + args.gamma * nv.detach() * nonterm - values_t[t].detach()
            # GAE: the advantage is a discounted sum of future TD errors, each one further
            # ahead weighted by another factor of gamma * lambda (0.9 * 0.95). This blends
            # short-horizon estimates (low variance, biased by the value net's errors)
            # with long-horizon ones (unbiased, but noisy).
            gae = delta + args.gamma * args.gae_lambda * nonterm * gae
            adv[t] = gae
        # Value target: own estimate plus how much better things went
        returns = adv + values_t.detach()

        # ---- 3. Losses ----
        # Policy gradient: raise the log-probability of actions with positive advantage,
        # lower it for negative (minus sign because the optimizer minimizes)
        pg_loss = -(torch.stack(logps) * adv).mean()
        v_loss = (returns - values_t).pow(2).mean()
        ent = torch.stack(ents).mean()
        # Entropy is subtracted, so minimizing the loss increases it (more exploration)
        loss = pg_loss + args.vf_coef * v_loss - ent_coef * ent
        # ---- 4. Gradient step ----
        opt.zero_grad()
        loss.backward()
        # Cap the gradient norm at 0.5 so a rare huge gradient (common in recurrent
        # nets) can't wreck the weights in one step
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
        opt.step()

        # ---- Logging, evaluation, checkpoints, curriculum ----
        if update % args.log_every == 0:
            steps = update * args.n_envs * args.rollout
            rec = {"update": update, "env_steps": steps, "sps": steps / (time.time() - t0),
                   "stage": stages[stage]["name"],
                   "entropy": ent.item(), "v_loss": v_loss.item(), **summarize_trials(recent_trials)}
            rec["stuck"] = n_stuck  # sessions abandoned by the emergency limit (should stay 0)
            recent_trials, n_stuck = [], 0
            if update % args.eval_every == 0:
                rec.update({f"test_{k}": v for k, v in evaluate_held_out(
                    agent, sampler, device=dev).items()})
                torch.save({"model": agent.state_dict(), "obs_dim": env.obs_dim,
                            "args": vars(args)}, run_dir / "agent.pt")
            log.write(json.dumps(rec) + "\n"); log.flush()
            # Curriculum: advance after 2 consecutive logs that meet the criterion
            # (judged on training trials, not the test eval)
            if stage < len(stages) - 1:
                passed = passed + 1 if stages[stage]["advance"](rec) else 0
                if passed >= 2:
                    torch.save({"model": agent.state_dict(), "obs_dim": env.obs_dim, "args": vars(args)},
                               run_dir / f"agent_stage{stage + 1}.pt")
                    stage, passed = stage + 1, 0
                    # Only new sessions use it; running ones finish under the old config
                    sampler.config = stages[stage]["config"]
                    print(f"=== {steps/1e6:.2f}M steps: advancing to stage {stage + 1}/{len(stages)}: "
                          f"{stages[stage]['name']} ===", flush=True)
            print(f"[{steps/1e6:6.2f}M] [{rec['stage']}] reward {rec.get('all/reward', 0):.3f}  "
                  f"p_best prob/barrier {format_metric(rec.get('prob/p_best'))}/{format_metric(rec.get('barrier/p_best'))}  "
                  f"path_ratio {rec.get('all/path_ratio', 0):.2f}  stuck {rec['stuck']}  "
                  f"ent {rec['entropy']:.2f}  {rec['sps']:.0f} sps"
                  + (f"  | TEST reward {rec['test_all/reward']:.3f}" if "test_all/reward" in rec else ""),
                  flush=True)

    torch.save({"model": agent.state_dict(), "obs_dim": env.obs_dim, "args": vars(args)},
               run_dir / "agent.pt")


if __name__ == "__main__":
    main()
