"""
analyze.py

Behavior + probing for a recorded agent (run record.py first).

    python analyze.py --run runs/lstm_both [--baseline runs/lstm_both/untrained]

Makes, in runs/<name>/figures/:
  behavior.png  - path length around a barrier move, and P(choose better port)
                  around a probability change
  tradeoff.png  - P(choose better port) vs. how much farther away it is
  probes.png    - linear probe scores for what the hidden state encodes

Probe hygiene (so the numbers mean what they say):
  * Cross-validation is GROUPED BY SESSION: steps from one session are never in
    both train and test, so the probe can't just memorize neighboring timesteps.
  * Every probe is also run on a baseline: the same recording made with an
    UNTRAINED agent (record.py --untrained). A probe only counts as evidence of
    learning to the extent the trained network beats that baseline.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load(rec_dir):
    rec_dir = Path(rec_dir)
    return np.load(rec_dir / "h.npy"), pd.read_csv(rec_dir / "steps.csv"), pd.read_csv(rec_dir / "trials.csv")


def behavior_plot(trials, out, before=5, after=25):
    """
    Behavior around block changes, from `before` trials before to `after` trials after:
      left:  path length / optimal around a barrier move (barrier-shift sessions)
      right: P(choose better available port) around a probability change (prob-shift sessions)
    """
    t = trials.copy()
    t["path_ratio"] = t["steps"] / t["optimal_steps"]
    windows = []
    for (s, b), g in t[t["block"] > 0].groupby(["session", "block"]):
        change = g["trial"].min()
        w = t[(t["session"] == s) & (t["trial"] >= change - before) & (t["trial"] < change + after)].copy()
        w["rel"] = w["trial"] - change
        windows.append(w)
    w = pd.concat(windows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bar = w[w["kind"] == "barrier"].dropna(subset=["end_port"]).groupby("rel")["path_ratio"].mean()
    axes[0].plot(bar.index, bar.values, "o-", ms=3)
    axes[0].axhline(1.0, ls="--", c="gray", lw=0.8)
    axes[0].set(title="Barrier shift: path length", xlabel="trials relative to barrier move",
                ylabel="path length / optimal")
    pr = w[w["kind"] == "prob"].dropna(subset=["end_port", "best_available"])
    pr = (pr["end_port"] == pr["best_available"]).groupby(pr["rel"]).mean()
    axes[1].plot(pr.index, pr.values, "o-", ms=3)
    axes[1].axhline(0.5, ls="--", c="gray", lw=0.8)
    axes[1].set(title="Probability shift: port choice", xlabel="trials relative to probability change",
                ylabel="P(choose better available port)")
    for a in axes:
        a.axvline(-0.5, color="k", lw=0.8, ls=":")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    return bar, pr


def tradeoff_plot(trials, out, settled_after=15):
    """
    Distance vs. probability: on trials where the two available ports differ in reward
    probability, P(choose the better port) as a function of how many more steps away
    it is than the other one (negative = the better port is closer). Only trials at
    least `settled_after` trials into a block, so the agent has had time to learn the
    current probabilities.
    """
    t = trials.dropna(subset=["end_port", "best_available"]).copy()
    t = t[t["trial_in_block"] >= settled_after]
    d = t[["dA", "dB", "dC"]].values
    best = t["best_available"].astype(int).values
    other = 3 - t["start_port"].values - best          # ports are 0, 1, 2
    t["extra"] = d[np.arange(len(t)), best] - d[np.arange(len(t)), other]
    t["chose_best"] = t["end_port"] == t["best_available"]
    p = np.array([t[["pA", "pB", "pC"]].values[i] for i in range(len(t))])
    t["pair"] = [f"{p[i, b]:.1f} vs {p[i, o]:.1f}" for i, (b, o) in enumerate(zip(best, other))]
    fig, ax = plt.subplots(figsize=(6, 4))
    for pair, g in t.groupby("pair"):
        r = g.groupby("extra")["chose_best"].agg(["mean", "size"])
        r = r[r["size"] >= 30]
        ax.plot(r.index, r["mean"], "o-", label=pair)
    ax.axhline(0.5, ls="--", c="gray", lw=0.8); ax.axvline(0, c="k", lw=0.8, ls=":")
    ax.set(xlabel="extra steps to the better port (negative = it's closer)",
           ylabel="P(choose better port)", title="Distance vs. reward probability", ylim=(0, 1))
    ax.legend(frameon=False, title="better vs. other")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    return t.groupby(["pair", "extra"])["chose_best"].agg(["mean", "size"])


def probe_targets(steps):
    """What we ask the hidden state about. Returns {name: (y, kind)}."""
    probs = steps[["pA", "pB", "pC"]].values
    return {
        # Which port is currently best (only meaningful in prob-shift sessions,
        # but labels exist for all)
        "best port": (probs.argmax(1), "clf"),
        # Reward probability of each port
        "p(A)": (steps["pA"].values, "reg"),
        # Distance to each port from the current hex (a map-like variable)
        "dist to A": (steps["distA"].values, "reg"),
        # How recently the block changed (does it 'notice' the switch?)
        "block changed <5 trials ago": ((steps["trial_in_block"].values < 5) & (steps["block"].values > 0), "clf"),
        # Session type (it is never told this)
        "barrier vs prob session": ((steps["kind"] == "barrier").values, "clf"),
    }


def run_probes(h, steps, n_splits=5, max_rows=40_000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(steps), size=min(max_rows, len(steps)), replace=False)
    h, steps = h[idx], steps.iloc[idx].reset_index(drop=True)
    groups = steps["session"].values
    cv = GroupKFold(n_splits=n_splits)
    scores = {}
    for name, (y, kind) in probe_targets(steps).items():
        if kind == "clf":
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
            s = cross_val_score(model, h, y, groups=groups, cv=cv, scoring="balanced_accuracy")
        else:
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            s = cross_val_score(model, h, y, groups=groups, cv=cv, scoring="r2")
        scores[name] = (s.mean(), s.std(), "balanced acc" if kind == "clf" else "R²")
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--split", default="test")
    args = p.parse_args()
    run = Path(args.run)
    figs = run / "figures"; figs.mkdir(exist_ok=True)

    h, steps, trials = load(run / f"recording_{args.split}")
    bar, pr = behavior_plot(trials, figs / "behavior.png")
    print(f"barrier shift, path/optimal: before {bar.loc[:-1].mean():.2f}, first trial after {bar.loc[0]:.2f}, "
          f"trials 1-4 {bar.loc[1:4].mean():.2f}, trials 10+ {bar.loc[10:].mean():.2f}")
    print(f"prob shift, P(better port): before {pr.loc[:-1].mean():.2f}, trials 0-2 {pr.loc[0:2].mean():.2f}, "
          f"trials 15+ {pr.loc[15:].mean():.2f}")
    if "dA" in trials:
        print(tradeoff_plot(trials, figs / "tradeoff.png").round(2).to_string())
    d = trials.dropna(subset=["end_port"]); s = d.dropna(subset=["best_available"])
    print(f"overall: reward {trials['reward'].mean():.3f}, "
          f"path/optimal {(d['steps'] / d['optimal_steps']).mean():.2f}, P(better port) "
          + str((s['end_port'] == s['best_available']).groupby(s['kind']).mean().round(2).to_dict()))

    results = {"trained": run_probes(h, steps)}
    base_dir = run / f"recording_{args.split}_untrained"
    if base_dir.exists():
        hb, sb, _ = load(base_dir)
        results["untrained"] = run_probes(hb, sb)

    names = list(results["trained"])
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.38
    for j, (label, res) in enumerate(results.items()):
        ax.bar(np.arange(len(names)) + j * w, [res[n][0] for n in names], w,
               yerr=[res[n][1] for n in names], label=label, color=["C0", "0.7"][j])
    ax.set_xticks(np.arange(len(names)) + w / 2)
    ax.set_xticklabels([f"{n}\n({results['trained'][n][2]})" for n in names], fontsize=8)
    ax.set_ylabel("cross-validated score (grouped by session)")
    ax.set_title("What can a linear probe read out of the LSTM hidden state?")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(figs / "probes.png", dpi=150); plt.close(fig)

    for label, res in results.items():
        print(f"\n{label}:")
        for n, (m, s, metric) in res.items():
            print(f"  {n:32s} {metric:12s} {m:.3f} ± {s:.3f}")
    print(f"\nfigures in {figs}")


if __name__ == "__main__":
    main()
