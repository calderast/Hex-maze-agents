"""
attention.py

Where does the transformer agent look? Runs a trained transformer (train_transformer.py)
through held-out sessions and summarizes each head's attention:

  * port-arrival attention: the share of attention on tokens where the agent had just
    arrived at a port (the only steps that carry a reward outcome), compared with the
    share it would get by chance (attending evenly to every key it was allowed to see).
  * attention by age: how far back each head looks.

    python attention.py --run runs/transformer --db .../barrier_sequence_database.pkl

Makes runs/<name>/figures/attention.png. --untrained runs the same thing with random
weights (the ALiBi-style starting biases alone), as a baseline.
"""

import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from hexmaze_env import HexMazeVecEnv, SessionConfig, SessionSampler
from transformer_agent import TransformerAgent

PORT_FLAG = -1  # last observation entry: 1 when the agent has just arrived at a port


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--db", required=True)
    parser.add_argument("--sessions", type=int, default=50)
    parser.add_argument("--untrained", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)

    checkpoint = torch.load(Path(args.run) / "agent.pt", map_location="cpu")
    train_args = checkpoint["args"]
    agent = TransformerAgent(checkpoint["obs_dim"], d_model=train_args["d_model"], n_layers=train_args["n_layers"],
                             n_heads=train_args["n_heads"], window=train_args["window"], d_mlp=train_args["d_mlp"])
    if not args.untrained:
        agent.load_state_dict(checkpoint["model"])
    agent.eval()
    for block in agent.blocks:
        block.record_attention = True
    W, L, H = agent.window, agent.n_layers, train_args["n_heads"]

    sampler = SessionSampler(args.db, SessionConfig(p_barrier_session=train_args["p_barrier"]), seed=train_args["seed"])
    n = args.sessions
    env = HexMazeVecEnv(sampler, n_envs=n, split="test")
    obs, mask = env.reset()
    sess = torch.zeros(n, dtype=torch.long)
    cache = agent.empty_cache(n)
    # Port-arrival flag of each token in the window, aligned with the keys (oldest first)
    key_is_port = torch.zeros(n, W)
    finished = np.zeros(n, dtype=bool)

    on_port = torch.zeros(L, H)        # summed attention on port-arrival tokens
    chance = torch.zeros(L)            # summed share of allowed keys that are port arrivals
    by_age = torch.zeros(L, H, W)      # summed attention at each age (index 0 = oldest)
    n_queries = 0

    with torch.no_grad():
        while not finished.all():
            obs_t = torch.as_tensor(obs)
            key_is_port = torch.cat([key_is_port[:, 1:], obs_t[:, PORT_FLAG:]], dim=1)  # (n, W)
            # Keys it may attend to: same-session tokens in the cache, plus itself (n, W)
            allowed = torch.cat([cache.snapshot()[2] == sess[:, None], torch.ones(n, 1, dtype=torch.bool)], dim=1)
            dist, _, cache = agent.step(obs_t, sess, torch.as_tensor(mask), cache)
            live = torch.as_tensor(~finished)
            for layer, block in enumerate(agent.blocks):
                attention = block.last_attention[live]                          # (n_live, H, W)
                on_port[layer] += (attention * key_is_port[live, None, :]).sum((0, 2))
                by_age[layer] += attention.sum(0)
                chance[layer] += ((key_is_port[live] * allowed[live]).sum(1) / allowed[live].sum(1)).sum()
            n_queries += int(live.sum())
            obs, mask, _, done, _ = env.step(dist.sample().numpy())
            finished |= done
            sess += torch.as_tensor(done)

    on_port, chance, by_age = on_port / n_queries, chance / n_queries, by_age / n_queries
    label = "untrained" if args.untrained else "trained"
    print(f"{label}: {n_queries} steps from {n} sessions")
    for layer in range(L):
        for head in range(H):
            mean_age = (by_age[layer, head] * torch.arange(W - 1, -1, -1)).sum().item()
            print(f"  layer {layer} head {head}: port-arrival attention {on_port[layer, head]:.3f} "
                  f"(chance {chance[layer]:.3f}), mean age {mean_age:.1f} steps")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    names = [f"L{layer}H{head}" for layer in range(L) for head in range(H)]
    axes[0].bar(names, on_port.flatten(), color="C0", label="attention on port-arrival tokens")
    axes[0].plot(names, chance.repeat_interleave(H), "k_", ms=20, mew=2, label="chance")
    axes[0].set(ylabel="share of attention", title=f"Port-arrival attention ({label})")
    axes[0].legend(frameon=False)
    ages = np.arange(W - 1, -1, -1)
    for layer in range(L):
        for head in range(H):
            axes[1].plot(ages, by_age[layer, head], label=f"L{layer}H{head}", ls="-" if layer == 0 else "--")
    axes[1].set(xlabel="steps back", ylabel="mean attention", yscale="log", title="Attention by age")
    axes[1].legend(frameon=False, ncol=2, fontsize=7)
    fig.tight_layout()
    figs = Path(args.run) / "figures"; figs.mkdir(exist_ok=True)
    out = figs / f"attention{'_untrained' if args.untrained else ''}.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
