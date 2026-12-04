"""
analyze.py

Behavior + probing for a recorded agent (run record.py first).

    python analyze.py --run runs/agent

If runs/<name>/recording_test_untrained exists (record.py --untrained), the probes are
also run on it as the baseline.

Prints performance on the training objective (reward per step and discounted reward,
since the agent is trained on discounted reward, not reward per trial), port choice on
settled trials, and port choice when both ports are equally far (value knowledge
without the distance trade-off).

Makes, in runs/<name>/figures/:
  behavior.png  - path length around a barrier move, and P(choose better port)
                  around a probability change
  tradeoff.png  - P(choose better port) vs. how much farther away it is
  probes.png    - linear probe scores for what the hidden state encodes

Probe hygiene (so the numbers mean what they say):
  * Cross-validation is GROUPED BY SESSION: steps from one session are never in
    both train and test, so the probe can't just memorize neighboring timesteps.
  * Every probe is also run on baselines: the same recording made with an UNTRAINED
    agent (record.py --untrained), and a one-hot of the current hex alone ("hex only":
    what you get from just knowing where the agent is). A probe only counts as evidence
    of learning to the extent the trained network beats them.
"""

import argparse
import json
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


def load_recording(rec_dir):
    """h (N, 128), steps (N rows, one per step), trials (one row per trial), from record.py."""
    rec_dir = Path(rec_dir)
    return np.load(rec_dir / "h.npy"), pd.read_csv(rec_dir / "steps.csv"), pd.read_csv(rec_dir / "trials.csv")


def behavior_plot(trials, out, before=5, after=25):
    """
    Behavior around block changes, from `before` trials before to `after` trials after:
      left:  path length / optimal around a barrier move (barrier-shift sessions)
      right: P(choose better available port) around a probability change (prob-shift sessions)
    """
    all_trials = trials.copy()
    all_trials["path_ratio"] = all_trials["steps"] / all_trials["optimal_steps"]
    # For every block change (blocks 1 and 2 of each session), cut out the trials around
    # it and number them relative to the change: rel = 0 is the first trial of the new block
    windows = []
    for (session, block), block_trials in all_trials[all_trials["block"] > 0].groupby(["session", "block"]):
        change_trial = block_trials["trial"].min()
        in_window = ((all_trials["session"] == session) & (all_trials["trial"] >= change_trial - before)
                     & (all_trials["trial"] < change_trial + after))
        window = all_trials[in_window].copy()
        window["rel"] = window["trial"] - change_trial
        windows.append(window)
    aligned = pd.concat(windows)  # all windows stacked; average over them by "rel"


    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    # Series indexed by rel: mean path ratio in barrier-shift sessions
    barrier_paths = aligned[aligned["kind"] == "barrier"].groupby("rel")["path_ratio"].mean()
    axes[0].plot(barrier_paths.index, barrier_paths.values, "o-", ms=3)
    axes[0].axhline(1.0, ls="--", c="gray", lw=0.8)
    axes[0].set(title="Barrier shift: path length", xlabel="trials relative to barrier move",
                ylabel="path length / optimal")
    # Series indexed by rel: P(chose better port) in prob-shift sessions (ties excluded)
    prob_trials = aligned[aligned["kind"] == "prob"].dropna(subset=["best_available"])
    prob_choice = (prob_trials["end_port"] == prob_trials["best_available"]).groupby(prob_trials["rel"]).mean()
    axes[1].plot(prob_choice.index, prob_choice.values, "o-", ms=3)
    axes[1].axhline(0.5, ls="--", c="gray", lw=0.8)
    axes[1].set(title="Probability shift: port choice", xlabel="trials relative to probability change",
                ylabel="P(choose better available port)")
    for ax in axes:  # dotted line at the block change
        ax.axvline(-0.5, color="k", lw=0.8, ls=":")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    return barrier_paths, prob_choice


def tradeoff_plot(trials, out, settled_after=15):
    """
    Distance vs. probability: on trials where the two available ports differ in reward
    probability, P(choose the better port) as a function of how many more steps away
    it is than the other one (negative = the better port is closer). Only trials at
    least `settled_after` trials into a block, so the agent has had time to learn the
    current probabilities.
    """
    settled = trials.dropna(subset=["best_available"]).copy()  # ties have no better port
    settled = settled[settled["trial_in_block"] >= settled_after]
    port_dists = settled[["dA", "dB", "dC"]].values           # (n_trials, 3), from the start port
    best_port = settled["best_available"].astype(int).values  # (n_trials,)
    other_port = 3 - settled["start_port"].values - best_port  # (n_trials,); ports are 0+1+2 = 3
    # How many more steps the better port is than the other one
    settled["extra"] = port_dists[np.arange(len(settled)), best_port] - port_dists[np.arange(len(settled)), other_port]
    settled["chose_best"] = settled["end_port"] == settled["best_available"]
    port_probs = settled[["pA", "pB", "pC"]].values  # (n_trials, 3)
    # Which probabilities were on offer, e.g. "0.9 vs 0.5"; one curve per pair
    settled["pair"] = [f"{port_probs[i, b]:.1f} vs {port_probs[i, o]:.1f}" for i, (b, o) in enumerate(zip(best_port, other_port))]
    fig, ax = plt.subplots(figsize=(6, 4))
    for pair, pair_trials in settled.groupby("pair"):
        by_extra = pair_trials.groupby("extra")["chose_best"].agg(["mean", "size"])
        by_extra = by_extra[by_extra["size"] >= 30]  # drop points with too few trials
        ax.plot(by_extra.index, by_extra["mean"], "o-", label=pair)
    ax.axhline(0.5, ls="--", c="gray", lw=0.8); ax.axvline(0, c="k", lw=0.8, ls=":")
    ax.set(xlabel="extra steps to the better port (negative = it's closer)",
           ylabel="P(choose better port)", title="Distance vs. reward probability", ylim=(0, 1))
    ax.legend(frameon=False, title="better vs. other")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    return settled.groupby(["pair", "extra"])["chose_best"].agg(["mean", "size"])


def performance(trials, gamma, settled_after=15):
    """
    Numbers that separate how well the agent forages from how well it knows port values.
    The training objective is discounted reward, so walking time counts: reward per step
    and reward discounted by trial length measure that. Port choice is split out on
    settled trials (>= settled_after into a block), and on trials where both ports are
    equally far, where only knowing the probabilities matters.
    """
    out = {
        "reward/trial": trials["reward"].mean(),
        "reward/100 steps": 100 * trials["reward"].sum() / trials["steps"].sum(),
        f"reward * {gamma}^steps per trial": (trials["reward"] * gamma ** trials["steps"]).mean(),
        "steps/trial": trials["steps"].mean(),
        "detour steps/trial": (trials["steps"] - trials["optimal_steps"]).mean(),
    }
    settled = trials[trials["trial_in_block"] >= settled_after].dropna(subset=["best_available"])
    chose_best = (settled["end_port"] == settled["best_available"]).values
    for kind in ("prob", "barrier"):
        out[f"better port, {kind}, settled"] = chose_best[(settled["kind"] == kind).values].mean()
    # Distances and probabilities of the better and the other available port
    n = np.arange(len(settled))
    best = settled["best_available"].astype(int).values
    other = 3 - settled["start_port"].values - best                # ports are 0+1+2 = 3
    dists, probs = settled[["dA", "dB", "dC"]].values, settled[["pA", "pB", "pC"]].values
    extra = dists[n, best] - dists[n, other]                       # steps farther the better port is
    for p_best, p_other in [(0.9, 0.5), (0.9, 0.1), (0.5, 0.1)]:
        same = (extra == 0) & np.isclose(probs[n, best], p_best) & np.isclose(probs[n, other], p_other)
        out[f"better port, same distance, {p_best} vs {p_other}"] = chose_best[same].mean()
    out["better port, 2-4 steps farther"] = chose_best[(extra >= 2) & (extra <= 4)].mean()
    return out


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
    """
    Linear probe of each target from h (N, 128). Returns {name: (mean, std, metric)}
    over the cross-validation folds.
    """
    # Subsample steps to keep fitting fast
    rng = np.random.default_rng(seed)
    sample_rows = rng.choice(len(steps), size=min(max_rows, len(steps)), replace=False)
    h, steps = h[sample_rows], steps.iloc[sample_rows].reset_index(drop=True)  # (n, 128), n rows
    # Folds split by session, so no session is in both the fit and the test set
    groups = steps["session"].values
    cv = GroupKFold(n_splits=n_splits)
    scores = {}
    for name, (y, kind) in probe_targets(steps).items():
        # Standardize each unit, then a linear model: logistic for classes, ridge for numbers
        if kind == "clf":
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
            fold_scores = cross_val_score(model, h, y, groups=groups, cv=cv, scoring="balanced_accuracy")
        else:
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            fold_scores = cross_val_score(model, h, y, groups=groups, cv=cv, scoring="r2")
        scores[name] = (fold_scores.mean(), fold_scores.std(), "balanced acc" if kind == "clf" else "R²")
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    run_dir = Path(args.run)
    fig_dir = run_dir / "figures"; fig_dir.mkdir(exist_ok=True)
    config_path = run_dir / "config.json"
    gamma = json.load(open(config_path))["gamma"] if config_path.exists() else 0.9

    h, steps, trials = load_recording(run_dir / f"recording_{args.split}")  # h: (N, 128)

    # ---- Behavior ----
    barrier_paths, prob_choice = behavior_plot(trials, fig_dir / "behavior.png")
    print(f"barrier shift, path/optimal: before {barrier_paths.loc[:-1].mean():.2f}, first trial after {barrier_paths.loc[0]:.2f}, "
          f"trials 1-4 {barrier_paths.loc[1:4].mean():.2f}, trials 10+ {barrier_paths.loc[10:].mean():.2f}")
    print(f"prob shift, P(better port): before {prob_choice.loc[:-1].mean():.2f}, trials 0-2 {prob_choice.loc[0:2].mean():.2f}, "
          f"trials 15+ {prob_choice.loc[15:].mean():.2f}")
    if "dA" in trials:  # distance columns (older recordings lack them)
        print(tradeoff_plot(trials, fig_dir / "tradeoff.png").round(2).to_string())
    scored = trials.dropna(subset=["best_available"])
    print(f"overall: reward {trials['reward'].mean():.3f}, "
          f"path/optimal {(trials['steps'] / trials['optimal_steps']).mean():.2f}, P(better port) "
          + str((scored['end_port'] == scored['best_available']).groupby(scored['kind']).mean().round(2).to_dict()))
    print("\nperformance:")
    for name, value in performance(trials, gamma).items():
        print(f"  {name:40s} {value:.3f}")

    # ---- Probes: trained agent, the untrained baseline if it was recorded, and hex only ----
    results = {"trained": run_probes(h, steps)}
    untrained_dir = run_dir / f"recording_{args.split}_untrained"
    if untrained_dir.exists():
        h_untrained, steps_untrained, _ = load_recording(untrained_dir)
        results["untrained"] = run_probes(h_untrained, steps_untrained)
    hex_onehot = pd.get_dummies(steps["hex"]).values.astype(np.float32)    # (N, 49)
    results["hex only"] = run_probes(hex_onehot, steps)

    # Grouped bars for each probe target: trained (blue), untrained (gray), hex only (dark gray)
    names = list(results["trained"])
    colors = {"trained": "C0", "untrained": "0.7", "hex only": "0.4"}
    fig, ax = plt.subplots(figsize=(9, 4))
    bar_width = 0.8 / len(results)
    for j, (label, result) in enumerate(results.items()):
        ax.bar(np.arange(len(names)) + j * bar_width, [result[n][0] for n in names], bar_width,
               yerr=[result[n][1] for n in names], label=label, color=colors[label])
    ax.set_xticks(np.arange(len(names)) + bar_width * (len(results) - 1) / 2)
    ax.set_xticklabels([f"{n}\n({results['trained'][n][2]})" for n in names], fontsize=8)
    ax.set_ylabel("cross-validated score (grouped by session)")
    ax.set_title("What can a linear probe read out of the hidden state?")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(fig_dir / "probes.png", dpi=150); plt.close(fig)

    for label, result in results.items():
        print(f"\n{label}:")
        for name, (mean, std, metric) in result.items():
            print(f"  {name:32s} {metric:12s} {mean:.3f} ± {std:.3f}")
    print(f"\nfigures in {fig_dir}")


if __name__ == "__main__":
    main()
