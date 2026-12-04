"""
train_transformer.py

Train the transformer agent (transformer_agent.py) with the same task, curriculum,
A2C + GAE objective and logging as train.py, so the two are directly comparable.

    python train_transformer.py --db .../barrier_sequence_database.pkl --training_db .../training_maze_database.pkl

What differs from train.py is only how memory works:
  * Acting: each env keeps a key/value cache of its last window-1 tokens; one new token
    per step. The cache carries over from rollout to rollout, like the LSTM state.
  * Update: the rollout's T tokens are run through the transformer again, with
    gradients, attending to the cache as it was at the start of the rollout. Outputs
    are identical to acting, so the policy being updated is exactly the one that acted.
    Gradients stop at the rollout boundary, and the cached keys/values of older tokens
    were computed with earlier weights: both the counterpart of truncated BPTT, where
    the carried LSTM state is detached and was also computed with earlier weights.
  * Memory never crosses sessions: tokens carry a session id and attention is masked
    to the current session (the counterpart of zeroing the LSTM state).
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from hexmaze_env import HexMazeVecEnv, SessionSampler
from train import format_metric, make_curriculum_stages, summarize_trials
from transformer_agent import TransformerAgent


def evaluate_held_out(agent, sampler, n_sessions=64, split="test", device="cpu"):
    """Run complete sessions, sampling from the policy, on held-out mazes."""
    env = HexMazeVecEnv(sampler, n_envs=n_sessions, split=split)
    obs, mask = env.reset()
    sess = torch.zeros(n_sessions, dtype=torch.long, device=device)  # session id per slot
    cache = agent.empty_cache(n_sessions, device)
    finished = np.zeros(n_sessions, dtype=bool)
    trials = []
    with torch.no_grad():
        while not finished.all():
            dist, _, cache = agent.step(torch.as_tensor(obs, device=device), sess,
                                        torch.as_tensor(mask, device=device), cache)
            obs, mask, _, done, info = env.step(dist.sample().cpu().numpy())
            trials += [t for i, t in info["trial_end"] if not finished[i]]
            finished |= done
            sess += torch.as_tensor(done, device=device)  # new session -> new id, old tokens masked
    return summarize_trials(trials)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True, help="barrier_sequence_database.pkl from the hexmaze repo")
    parser.add_argument("--training_db", required=True,
                        help="training_maze_database.pkl from the hexmaze repo (Maze_Databases/), for the curriculum")
    parser.add_argument("--name", default="transformer")
    parser.add_argument("--steps", type=float, default=25e6, help="total env steps")
    parser.add_argument("--n_envs", type=int, default=32, help="sessions run in parallel")
    parser.add_argument("--rollout", type=int, default=160, help="steps per update")
    parser.add_argument("--window", type=int, default=128, help="steps each layer attends back")
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--d_mlp", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4, help="decays linearly to 10%% of this")
    parser.add_argument("--gamma", type=float, default=0.9,
                        help="discount per step; sets how distance trades off against reward probability")
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--ent_start", type=float, default=0.05)
    parser.add_argument("--ent_end", type=float, default=0.005)
    parser.add_argument("--vf_coef", type=float, default=0.5, help="value loss weight")
    parser.add_argument("--p_barrier", type=float, default=0.5, help="fraction of barrier-shift sessions")
    parser.add_argument("--log_every", type=int, default=100, help="updates between logs")
    parser.add_argument("--eval_every", type=int, default=500, help="updates between test evals")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    run_dir = Path("runs") / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(run_dir / "config.json", "w"), indent=2)

    stages = make_curriculum_stages(args)
    stage = 0
    consecutive_passes = 0
    sampler = SessionSampler(args.db, stages[0]["config"], seed=args.seed,
                             training_db_path=args.training_db)
    env = HexMazeVecEnv(sampler, n_envs=args.n_envs)
    print(f"stage 1/{len(stages)}: {stages[0]['name']}", flush=True)
    device = args.device
    agent = TransformerAgent(env.obs_dim, d_model=args.d_model, n_layers=args.n_layers,
                             n_heads=args.n_heads, window=args.window, d_mlp=args.d_mlp).to(device)
    print(f"{sum(p.numel() for p in agent.parameters()):,} parameters, "
          f"receptive field {agent.context_len} steps", flush=True)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr)

    # Shapes: B = n_envs, T = rollout
    obs, mask = env.reset()                                              # (B, 63), (B, 6)
    sess = torch.zeros(args.n_envs, dtype=torch.long, device=device)     # (B,) session id per env
    cache = agent.empty_cache(args.n_envs, device)                       # carried across rollouts
    n_updates = int(args.steps // (args.n_envs * args.rollout))
    recent_trials, n_stuck, start_time = [], 0, time.time()
    log_file = open(run_dir / "log.jsonl", "a")

    def save(path):
        torch.save({"model": agent.state_dict(), "obs_dim": env.obs_dim, "args": vars(args)}, path)

    for update in range(1, n_updates + 1):
        progress = update / n_updates
        entropy_coef = args.ent_start + progress * (args.ent_end - args.ent_start)
        for param_group in optimizer.param_groups:
            param_group["lr"] = args.lr * (1 - 0.9 * progress)

        # ---- 1. Rollout (no gradients; the update recomputes everything) ----
        cache.reserve(args.rollout + 1)      # room for the rollout (+1 for the bootstrap value)
        start_cache = cache.snapshot()       # the window before the rollout, kept for the update
        roll_obs, roll_sess, roll_mask, actions, rewards, dones = [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(args.rollout):
                obs_tensor = torch.as_tensor(obs, device=device)
                mask_tensor = torch.as_tensor(mask, device=device)
                dist, _, cache = agent.step(obs_tensor, sess, mask_tensor, cache)
                action = dist.sample()                                       # (B,)
                roll_obs.append(obs_tensor); roll_sess.append(sess.clone()); roll_mask.append(mask_tensor)
                actions.append(action)
                obs, mask, reward, done, info = env.step(action.cpu().numpy())
                recent_trials += [t for _, t in info["trial_end"]]
                n_stuck += len(info["stuck"])
                rewards.append(torch.as_tensor(reward, device=device))
                dones.append(torch.as_tensor(done, device=device, dtype=torch.float32))
                sess = sess + torch.as_tensor(done, device=device)          # new session -> new id
            # Value of where the rollout stopped, for bootstrapping
            _, last_value, _ = agent.step(torch.as_tensor(obs, device=device), sess,
                                          torch.as_tensor(mask, device=device), cache)

        # ---- 2. Recompute the rollout with gradients, attending to the start cache ----
        roll_obs, roll_sess = torch.stack(roll_obs, 1), torch.stack(roll_sess, 1)  # (B, T, 63), (B, T)
        dist, values = agent.forward_seq(roll_obs, roll_sess, torch.stack(roll_mask, 1), cache=start_cache)
        log_probs = dist.log_prob(torch.stack(actions, 1)).T                 # (B, T) -> (T, B)
        entropies = dist.entropy().T                                         # (T, B)
        stacked_values = values.T                                            # (T, B)

        # ---- 3. GAE (same as train.py) ----
        advantages = torch.zeros_like(stacked_values)
        running_gae = torch.zeros(args.n_envs, device=device)
        for step in reversed(range(args.rollout)):
            next_value = last_value if step == args.rollout - 1 else stacked_values[step + 1]
            not_done = 1 - dones[step]
            td_error = rewards[step] + args.gamma * next_value.detach() * not_done - stacked_values[step].detach()
            running_gae = td_error + args.gamma * args.gae_lambda * not_done * running_gae
            advantages[step] = running_gae
        returns = advantages + stacked_values.detach()

        # ---- 4. Losses and gradient step (same as train.py) ----
        policy_loss = -(log_probs * advantages).mean()
        value_loss = (returns - stacked_values).pow(2).mean()
        entropy = entropies.mean()
        loss = policy_loss + args.vf_coef * value_loss - entropy_coef * entropy
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
        optimizer.step()

        # ---- Logging, evaluation, checkpoints, curriculum (same as train.py) ----
        if update % args.log_every == 0:
            steps = update * args.n_envs * args.rollout
            log_record = {"update": update, "env_steps": steps, "sps": steps / (time.time() - start_time),
                          "stage": stages[stage]["name"],
                          "entropy": entropy.item(), "v_loss": value_loss.item(), **summarize_trials(recent_trials)}
            log_record["stuck"] = n_stuck
            recent_trials, n_stuck = [], 0
            if update % args.eval_every == 0:
                log_record.update({f"test_{k}": value for k, value in evaluate_held_out(
                    agent, sampler, device=device).items()})
                save(run_dir / "agent.pt")
            log_file.write(json.dumps(log_record) + "\n"); log_file.flush()
            if stage < len(stages) - 1:
                consecutive_passes = consecutive_passes + 1 if stages[stage]["advance"](log_record) else 0
                if consecutive_passes >= 2:
                    save(run_dir / f"agent_stage{stage + 1}.pt")
                    stage, consecutive_passes = stage + 1, 0
                    sampler.config = stages[stage]["config"]
                    print(f"=== {steps/1e6:.2f}M steps: advancing to stage {stage + 1}/{len(stages)}: "
                          f"{stages[stage]['name']} ===", flush=True)
            print(f"[{steps/1e6:6.2f}M] [{log_record['stage']}] reward {log_record.get('all/reward', 0):.3f}  "
                  f"p_best prob/barrier {format_metric(log_record.get('prob/p_best'))}/{format_metric(log_record.get('barrier/p_best'))}  "
                  f"path_ratio {log_record.get('all/path_ratio', 0):.2f}  stuck {log_record['stuck']}  "
                  f"ent {log_record['entropy']:.2f}  {log_record['sps']:.0f} sps"
                  + (f"  | TEST reward {log_record['test_all/reward']:.3f}" if "test_all/reward" in log_record else ""),
                  flush=True)

    save(run_dir / "agent.pt")


if __name__ == "__main__":
    main()
