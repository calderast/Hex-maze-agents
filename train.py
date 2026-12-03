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


def fmt(x):
    return "  - " if x is None else f"{x:.2f}"


def summarize(trials):
    """Behavioral metrics from a list of trial records (see HexMazeVecEnv.step)."""
    if not trials:
        return {}
    out = {}
    groups = {"all": trials, **{k: [t for t in trials if t["kind"] == k] for k in ("prob", "barrier")}}
    for name, ts in groups.items():
        if not ts:
            continue
        done = [t for t in ts if t["end_port"] is not None]
        out[f"{name}/reward"] = float(np.mean([t["reward"] for t in ts]))
        if done:
            out[f"{name}/path_ratio"] = float(np.mean([t["steps"] / t["optimal_steps"] for t in done]))
            scored = [t for t in done if t["best_available"] is not None]  # skip ties
            if scored:
                out[f"{name}/p_best"] = float(np.mean([t["end_port"] == t["best_available"] for t in scored]))
    return out


def evaluate(agent, sampler, n_sessions=64, split="test", device="cpu"):
    """Run complete sessions, sampling from the policy, on held-out mazes."""
    env = HexMazeVecEnv(sampler, n_envs=n_sessions, split=split)
    obs, mask = env.reset()
    state = agent.initial_state(n_sessions, device)
    finished = np.zeros(n_sessions, dtype=bool)
    trials = []
    with torch.no_grad():
        while not finished.all():
            dist, _, state = agent(torch.as_tensor(obs, device=device),
                                   torch.as_tensor(mask, device=device), state)
            obs, mask, _, done, info = env.step(dist.sample().cpu().numpy())
            state = agent.end_trials(state, torch.as_tensor(obs, device=device), info["trial_end"])
            trials += [t for i, t in info["trial_end"] if not finished[i]]
            finished |= done
    return summarize(trials)


def make_stages(args):
    return [
        {"name": "ports",
         "config": SessionConfig(maze_source="training", reward_prob_sets=((1.0, 1.0, 1.0),)),
         "advance": lambda r: r.get("all/path_ratio", 99) < 1.5},
        {"name": "probability",
         "config": SessionConfig(maze_source="training", reward_prob_sets=((0.9, 0.5, 0.1),)),
         "advance": lambda r: r.get("prob/p_best", 0) > 0.65},
        {"name": "full",
         "config": SessionConfig(maze_source="full", p_barrier_session=args.p_barrier)},
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True, help="barrier_sequence_database.pkl from the hexmaze repo")
    p.add_argument("--training_db", required=True,
                   help="training_maze_database.pkl from the hexmaze repo (Maze_Databases/), for the curriculum")
    p.add_argument("--name", default="agent")
    p.add_argument("--steps", type=float, default=20e6, help="total env steps")
    p.add_argument("--n_envs", type=int, default=32)
    p.add_argument("--rollout", type=int, default=160, help="truncated BPTT length (~8 trials; must span several trials so memory of rewards can be learned)")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--trial_hidden", type=int, default=64)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--gamma", type=float, default=0.9,
                   help="discount per step; sets how distance trades off against reward probability")
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--ent_start", type=float, default=0.05)
    p.add_argument("--ent_end", type=float, default=0.005)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--aux_coef", type=float, default=0.0,
                   help="extension: weight of an auxiliary loss for predicting port rewards "
                        "(off by default; 1.0 makes port values sharper, see README)")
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

    stages = make_stages(args)
    stage = 0
    passed = 0  # consecutive logs meeting the current stage's criterion
    sampler = SessionSampler(args.db, stages[0]["config"], seed=args.seed,
                             training_db_path=args.training_db)
    env = HexMazeVecEnv(sampler, n_envs=args.n_envs)
    print(f"stage 1/{len(stages)}: {stages[0]['name']}", flush=True)
    dev = args.device
    agent = MazeAgent(env.obs_dim, hidden=args.hidden, trial_hidden=args.trial_hidden).to(dev)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr)

    obs, mask = env.reset()
    state = agent.initial_state(args.n_envs, dev)
    n_updates = int(args.steps // (args.n_envs * args.rollout))
    recent_trials, n_stuck, t0 = [], 0, time.time()
    log = open(run_dir / "log.jsonl", "a")

    for update in range(1, n_updates + 1):
        frac = update / n_updates
        ent_coef = args.ent_start + frac * (args.ent_end - args.ent_start)
        for g in opt.param_groups:
            g["lr"] = args.lr * (1 - 0.9 * frac)

        logps, values, ents, rewards, dones = [], [], [], [], []
        aux_logits, aux_targets = [], []
        state = tuple(s.detach() for s in state)
        for _ in range(args.rollout):
            o = torch.as_tensor(obs, device=dev)
            m = torch.as_tensor(mask, device=dev)
            dist, v, state = agent(o, m, state)
            a = dist.sample()
            obs, mask, r, d, info = env.step(a.cpu().numpy())
            state = agent.end_trials(state, torch.as_tensor(obs, device=dev), info["trial_end"])
            recent_trials += [t for _, t in info["trial_end"]]
            n_stuck += len(info["stuck"])
            # Auxiliary target: for each env whose trial just ended at a port, the
            # prediction made on the step INTO that port (before seeing the outcome)
            for i, t in info["trial_end"]:
                if t["end_port"] is not None:
                    aux_logits.append(agent.last_reward_logits[i, t["end_port"]])
                    aux_targets.append(t["reward"])

            logps.append(dist.log_prob(a)); values.append(v); ents.append(dist.entropy())
            rewards.append(torch.as_tensor(r, device=dev))
            dones.append(torch.as_tensor(d, device=dev, dtype=torch.float32))
            # New session -> wipe memory
            keep = (1 - dones[-1]).unsqueeze(-1)
            state = tuple(s * keep for s in state)

        # Generalized advantage estimation
        with torch.no_grad():
            _, next_v, _ = agent(torch.as_tensor(obs, device=dev), torch.as_tensor(mask, device=dev), state)
        values_t = torch.stack(values)
        adv = torch.zeros_like(values_t)
        gae = torch.zeros(args.n_envs, device=dev)
        for t in reversed(range(args.rollout)):
            nv = next_v if t == args.rollout - 1 else values_t[t + 1]
            nonterm = 1 - dones[t]
            delta = rewards[t] + args.gamma * nv.detach() * nonterm - values_t[t].detach()
            gae = delta + args.gamma * args.gae_lambda * nonterm * gae
            adv[t] = gae
        returns = adv + values_t.detach()

        pg_loss = -(torch.stack(logps) * adv).mean()
        v_loss = (returns - values_t).pow(2).mean()
        ent = torch.stack(ents).mean()
        if aux_logits:
            aux_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                torch.stack(aux_logits), torch.tensor(aux_targets, device=dev))
        else:
            aux_loss = torch.zeros((), device=dev)
        loss = pg_loss + args.vf_coef * v_loss - ent_coef * ent + args.aux_coef * aux_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
        opt.step()

        if update % args.log_every == 0:
            steps = update * args.n_envs * args.rollout
            rec = {"update": update, "env_steps": steps, "sps": steps / (time.time() - t0),
                   "stage": stages[stage]["name"],
                   "entropy": ent.item(), "v_loss": v_loss.item(), "aux_loss": aux_loss.item(), **summarize(recent_trials)}
            rec["stuck"] = n_stuck  # sessions abandoned by the emergency limit (should stay 0)
            recent_trials, n_stuck = [], 0
            if update % args.eval_every == 0:
                rec.update({f"test_{k}": v for k, v in evaluate(
                    agent, sampler, device=dev).items()})
                torch.save({"model": agent.state_dict(), "obs_dim": env.obs_dim,
                            "args": vars(args)}, run_dir / "agent.pt")
            log.write(json.dumps(rec) + "\n"); log.flush()
            # Curriculum: advance after 2 consecutive logs that meet the criterion
            if stage < len(stages) - 1:
                passed = passed + 1 if stages[stage]["advance"](rec) else 0
                if passed >= 2:
                    torch.save({"model": agent.state_dict(), "obs_dim": env.obs_dim, "args": vars(args)},
                               run_dir / f"agent_stage{stage + 1}.pt")
                    stage, passed = stage + 1, 0
                    sampler.config = stages[stage]["config"]
                    print(f"=== {steps/1e6:.2f}M steps: advancing to stage {stage + 1}/{len(stages)}: "
                          f"{stages[stage]['name']} ===", flush=True)
            print(f"[{steps/1e6:6.2f}M] [{rec['stage']}] reward {rec.get('all/reward', 0):.3f}  "
                  f"p_best prob/barrier {fmt(rec.get('prob/p_best'))}/{fmt(rec.get('barrier/p_best'))}  "
                  f"path_ratio {rec.get('all/path_ratio', 0):.2f}  stuck {rec['stuck']}  "
                  f"ent {rec['entropy']:.2f}  {rec['sps']:.0f} sps"
                  + (f"  | TEST reward {rec['test_all/reward']:.3f}" if "test_all/reward" in rec else ""),
                  flush=True)

    torch.save({"model": agent.state_dict(), "obs_dim": env.obs_dim, "args": vars(args)},
               run_dir / "agent.pt")


if __name__ == "__main__":
    main()
