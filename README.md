# Hex-maze-agents

Training a recurrent neural network agent on the Berke Lab hex maze task, then looking inside it.

The rat's task: run between three reward ports (A, B, C) through a maze of hexes. Each trial starts at the port where the last one ended and ends at one of the other two. Each port pays off with its own probability. Within a session, either the **probabilities get reshuffled** (probability shift) or **a barrier moves** and the paths change (barrier shift), and the rat has to adapt.

The agent gets the same deal. It's a recurrent neural network trained with reinforcement learning across thousands of sessions (meta-RL), and **within a session it can only adapt through its recurrent state**. Its weights are fixed, and it's never told the maze layout, the reward probabilities, the session type, or when a block changes. Whatever it knows about the current session has to be in its activations, so the activations are what we probe and compare with the tabular models in [`hexmaze`](https://github.com/calderast/Hex-maze) (TD(λ), Rescorla-Wagner, hidden-state learners, …).

## Setup

```bash
pip install -r requirements.txt          # includes the hexmaze package
# Intel Mac: pip has no recent torch for x86_64, so first: conda install -c conda-forge pytorch
git clone https://github.com/calderast/Hex-maze   # for the maze databases
DB=path/to/Hex-maze/Barrier_Sequence_Databases/barrier_sequence_database.pkl
TDB=path/to/Hex-maze/Maze_Databases/training_maze_database.pkl
```

## Usage

```bash
# 1. train with the curriculum (CPU: ~14k env steps/s, 25M steps ≈ 30 min)
python train.py --db $DB --training_db $TDB --name my_run --steps 25e6

# 2. record hidden states on held-out mazes (full task), plus an untrained baseline
python record.py --run runs/my_run --db $DB --sessions 200
python record.py --run runs/my_run --db $DB --sessions 25 --untrained   # untrained agents wander a lot: keep it small

# 3. behavior, distance trade-off, and probe figures -> runs/my_run/figures/
python analyze.py --run runs/my_run
```

The trained agent is included, so you can skip step 1: `runs/agent/`, 25M steps. It also has the checkpoints from the end of curriculum stages 1 and 2.

## The task as an environment (`hexmaze_env.py`)

| | |
|---|---|
| **Episode** | One session: 3 blocks of 30–50 trials |
| **Trial** | Starts at the port where the last one ended, and lasts until the agent reaches either other port, which pays 1 with that port's probability. No timeouts |
| **Session types** | Probability shift: fixed maze, probabilities reshuffled each block so the best port moves. Barrier shift: fixed probabilities, consecutive mazes from `barrier_sequence_database` |
| **Actions** | 6 hex directions, masked to open neighbors. U-turns are allowed |
| **Observation** | Current hex, which directions are open from there, previous action, previous reward, port-arrival flag. It never sees the maze layout, so it has to learn each maze, and each barrier move, by exploring |
| **Train/test** | Mazes are split so no test maze is ever seen in training |

Nothing tells the agent which hexes are ports. It has to discover that arriving at hexes 1–3 sometimes pays, and that returning to the port it just left never does.

**Emergency stop:** if a single trial reaches 2000 steps, the whole session is abandoned and counted as "stuck" in the logs. It's only there so a broken agent can't run forever. During training it happened in 9 of ~10,000 sessions, and in 0 of 200 held-out sessions.

## Curriculum (like rat training)

| Stage | Mazes | Reward probabilities | Advance when |
|---|---|---|---|
| 1. ports | training mazes, all paths 15 hexes (`training_maze_database`) | 100% / 100% / 100% | paths < 1.5× the shortest route |
| 2. probability | same | 0.9 / 0.5 / 0.1, reshuffled each block | picks the better port > 65% of the time |
| 3. full | real 9-barrier mazes | 0.9 / 0.5 / 0.1, probability **and** barrier shifts | (final) |

Each criterion has to hold on 2 consecutive log lines.

Why the curriculum: on a real maze, a random walker rarely reaches a port quickly, so reward is too rare to learn from. On the easier training mazes with every port paying, it gets enough reward to get started.

## Objective and loss

The agent maximizes discounted reward, Σ γᵗ rₜ. Reward is 1 on a rewarded port arrival and 0 otherwise. **The discount γ = 0.9 is the only time pressure**: a reward k steps away is worth 0.9ᵏ.

γ was chosen so distance and reward probability genuinely compete. In the real mazes, the two available ports are either equally far or differ by 2, 4, 6 or 8 hexes (median 4). With γ = 0.9, an ideal agent would take a 0.9 port over a 0.5 port only if it's at most 5.6 steps farther, so that trade-off falls right in the middle of the mazes' range. (Rats also sometimes take the shorter path over the higher probability.) A more principled choice would be the γ fitted to rat behavior with `hexmaze`'s TD learners.

Training is A2C with three loss terms, over 32 parallel sessions and 160-step windows:

- **Policy gradient:** −log π(a) × advantage, with advantages from GAE (λ = 0.95)
- **Value loss:** 0.5 × (predicted return − actual return)²
- **Entropy bonus:** 0.05, decaying to 0.005, to keep it exploring

The only learning signal is reward. Adam with a decaying learning rate (7e-4), gradient clipping at 0.5. Gradients flow back 160 steps; memory carries further than that without gradient.

## Architecture (`agent.py`)

```
every step:
  obs (63) → Linear+ReLU (128) ─┐
                                ├→ LSTM (128) → h ─┬→ policy (6 directions, blocked ones masked)
  trial memory z (64) ──────────┘                  └→ value
                                         (policy and value read both h and z)
when a trial ends (port arrival):
  obs (63) at that moment → GRU (64) → updated z
```

About 199k parameters. Two recurrent memories:

- **Trial memory:** a GRU that updates once per trial, when the agent arrives at a goal port. Its input is the agent's ordinary observation at that moment (current hex, reward, port-arrival flag, …), not a pre-digested summary. It has to learn what's worth remembering.
- **Step memory:** an LSTM that updates every hex step. It sees the observation plus the trial memory.

**Why two timescales.** A single LSTM learns to navigate but never learns port choice. A reward has to survive about 20 steps of navigation before the next choice, and gradient descent didn't find that solution (see `EXPERIMENTS.md`, runs 1–6).

**Built-in structure, stated plainly.** (1) A memory that updates on port arrivals. Port arrival is a fair signal (rats can see the spouts), and the memory reads the raw observation, so this sets *when* it updates, not *what* it stores. (2) The curriculum, deliberately the same one the rats get. (3) The discount γ = 0.9, chosen by hand. Nothing tells the agent to track port values; it learns that because it earns more reward. What the architecture doesn't decide is the *form* of the learning: gradual Rescorla-Wagner-style updates, or sudden hidden-state-style switches. That's the question for mechanistic interpretability.

## Results (`runs/agent`, 200 sessions on held-out mazes)

| | reward/trial | reward/100 steps | better port (settled), prob / barrier sessions | path length / shortest path to the port reached |
|---|---|---|---|---|
| **agent** | **0.62** | **3.42** | **0.83 / 0.87** | **1.12** |
| always picking the better port | ~0.70 | | 1.0 / 1.0 | 1.0 |

The agent is trained on discounted reward, so walking time counts: **reward per step** measures what it optimizes, while reward per trial ignores how long trials take. "Settled" = at least 15 trials into a block, after it has adapted to the current probabilities. `analyze.py` prints these and a few more (discounted reward per trial, port choice when both ports are equally far). From `record.py --seed 0`; an earlier unseeded recording gave 0.61 reward/trial, so differences of a few hundredths are sampling noise.

### Adapting to block changes

![behavior](figures/behavior.png)

**Barrier shift (left):** paths sit at about 1.12× the shortest route, jump to 1.34× on the first trial after the barrier moves, stay around 1.17× for a few trials, and are back to about 1.1× by trial 8. The agent runs into the new barrier, learns the new layout, and re-routes, all within the session and without weight changes.

**Probability shift (right):** the agent perseverates. Better-port choice drops from about 0.84 to 0.34 right after the change (still going to the old best port), crosses chance around trial 9–10, and is back to about 0.75 by trial 20.

### Distance vs. reward probability

![tradeoff](figures/tradeoff.png)

On trials late in a block (≥ 15 trials in, so it has had time to learn the probabilities), how often the agent takes the better port as a function of how many extra steps it is:

| Better port is… | 0.9 vs 0.5 | 0.9 vs 0.1 | 0.5 vs 0.1 |
|---|---|---|---|
| same distance | 0.88 | 0.98 | 0.78 |
| 2 steps farther | 0.84 | 0.95 | 0.71 |
| 4 steps farther | 0.63 | 0.86 | 0.53 |
| 6 steps farther | 0.37 | 0.71 | 0.29 |

It trades distance against probability. For 0.9 vs 0.5, it switches over between 4 and 6 extra steps, close to the ideal break-even of 5.6 for γ = 0.9. But it leans toward the nearer port more than an ideal agent would: an ideal γ = 0.9 agent would always take the 0.5 port over a 0.1 port in these mazes (break-even 15 steps), yet this agent does so only 29% of the time at +6.

### Probes

![probes](figures/probes.png)

Linear probes on the step-level LSTM state, 5-fold CV grouped by session, vs. two baselines: the same agent with random weights, and a one-hot of the current hex alone (what you get from just knowing where the agent is):

| Target | Trained | Untrained | Hex only |
|---|---|---|---|
| Which port is best (balanced acc, chance 0.33) | 0.84 | 0.60 | 0.45 |
| p(A) (R²) | 0.64 | −0.03 | 0.05 |
| Distance to port A (R²) | 0.82 | 0.78 | 0.82 |
| Block changed < 5 trials ago (balanced acc) | 0.54 | 0.54 | 0.50 |
| Barrier vs probability session (balanced acc) | 0.56 | 0.46 | 0.53 |

- **Port values are learned from reward alone.**
- **Distance to a port is not evidence of a learned map:** the hex alone decodes it exactly as well (0.82). Distance is mostly a function of where you are; the ~20% that barriers change from maze to maze is what a map would have to explain, and the probe doesn't capture it.
- **No clear "something changed" or session-type signal.**

(The untrained baseline is only 25 sessions, because untrained agents wander so much. Treat it as rough.)

## Transformer variant (`transformer_agent.py`, `runs/transformer`)

The same task, curriculum, objective (A2C, γ = 0.9, reward only) and inputs, with both recurrent memories replaced by a **causal transformer over the raw step history**. Each step's 63-number observation is one token. At every step the agent attends over the last 128 steps of the current session and reads its policy and value from the newest token. There is no trial-level memory and no special port token: to know what a port paid, it has to learn to look back at the step where it arrived there.

```
obs (63) per step → Linear (128) → 2 × [attention over the last 128 steps (4 heads) + MLP] → policy (6), value
```

- About 275k parameters. With the default 128-step window, one layer sees about 8 trials back and two layers about 16 (254 steps; trials average ~16 steps once it navigates well). `--window` sets it.
- No position embeddings. Each head has a learned bias per age (steps back), initialized like ALiBi so heads start out at different time scales.
- Attention never crosses sessions (the counterpart of zeroing the LSTM state).
- Acting uses a key/value cache, one token per step, carried over from rollout to rollout like the LSTM state. The update recomputes the rollout's 160 tokens with gradients, attending to the cache as it was at the start of the rollout, so the policy being updated is exactly the one that acted. Gradients stop at the rollout boundary, and older tokens' cached keys/values were computed with earlier weights, both just like the LSTM's detached, carried-over state. `python transformer_agent.py` checks that both ways give identical outputs.
- `runs/transformer` was trained with an earlier version that rebuilt the cache with the current weights before every rollout (exact, but too slow for long windows). Re-recording it with the current code reproduces every step and trial.

```bash
python train_transformer.py --db $DB --training_db $TDB --name my_transformer   # ~4k steps/s on CPU, 25M ≈ 1.7 h
python record.py --run runs/my_transformer --db $DB --sessions 200               # h.npy = final-layer residual stream
python analyze.py --run runs/my_transformer
python attention.py --run runs/my_transformer --db $DB                           # where the heads look
```

**It learns the task.** It passed the curriculum faster than the LSTM agent (stage 1 at 2.0M steps vs 3.1M, stage 2 at 5.1M vs 6.1M). Held-out, 200 sessions:

| | reward/trial | reward/100 steps | reward × 0.9^steps per trial | steps/trial (detours) | better port settled, prob / barrier | better port, same distance, 0.9 vs 0.5 | better port when 2–4 steps farther |
|---|---|---|---|---|---|---|---|
| LSTM + trial GRU (`runs/agent`) | 0.62 | 3.42 | 0.103 | 18.2 (2.1) | 0.83 / 0.87 | 0.87 | 0.78 |
| transformer (`runs/transformer`) | 0.58 | **3.59** | **0.110** | **16.2 (0.6)** | 0.69 / 0.77 | 0.70 | 0.48 |

Both on the same 200 held-out sessions (`record.py --seed 0`).

**It forages better by the objective both agents were trained on.** Per trial it collects less, but its trials are 2 steps shorter, so it earns about 5% more reward per step and 7% more discounted reward. Of the 2 steps, 1.4 come from tighter navigation (0.6 detour steps per trial vs 2.1) and 0.6 from choosing nearer ports. It also recovers from a barrier move quickly (1.02× → 1.49× on the first trial after the move → 1.08× over the next 4 → 1.03×).

**It weights distance more, and knows port values somewhat less well.** When the better port is 2–4 steps farther it goes there about half the time (LSTM 78%); at 6 steps farther it almost never does. When both ports are equally far, so only knowing the probabilities matters, it tells 0.9 from 0.1 nearly as well as the LSTM (0.93 vs 0.97) but 0.9 from 0.5 clearly worse (0.70 vs 0.87), matching its weaker port-value probes. The two may be linked: an agent that mostly takes the nearer port gets fewer comparisons between the two. After a probability change, better-port choice drops from about 0.70 to 0.41 (the LSTM drops just as far, to ~0.48 over the first 10 trials vs 0.46 here), then climbs back gradually, crossing chance around trial 9–10, to a lower plateau (0.69 settled vs 0.83). Its policy ended up much less random (entropy 0.07 at the end of training).

**Attention reads past outcomes.** Two layer-0 heads put 44% and 42% of their attention on port-arrival tokens, the only steps that carry a reward outcome, against 6% by chance. One looks back about 15 steps (roughly the previous trial), the other about 43 (the last 2–3 trials). With random weights every head sits at chance. The flat LSTM never learned to carry a reward across ~20 navigation steps (`EXPERIMENTS.md`, runs 1–6); attention can look straight back at it.

![attention](runs/transformer/figures/attention.png)

**Context window.** The same agent trained with different windows (`--window`, same seed and settings; `runs/transformer_w*`). One layer sees `window` steps back, two layers about twice that. Trials average ~16 steps. Held-out, the same 200 sessions:

| window | ≈ trials back (1 / 2 layers) | reward/100 steps | better port settled, prob / barrier | same distance, 0.9 vs 0.5 | best-port probe | stage 2 passed |
|---|---|---|---|---|---|---|
| 32 | 2 / 4 | 3.47 | 0.65 / 0.67 | 0.73 | 0.68 | 13.3M |
| 128 | 8 / 16 | 3.60 | 0.73 / 0.77 | 0.79 | 0.81 | 5.1M |
| 512 | 32 / 64 | 3.57 | 0.69 / 0.78 | 0.67 | 0.79 | 5.1M |
| 1024 | 64 / 128 (whole session) | 3.58 | 0.68 / 0.77 | 0.71 | 0.79 | 6.1M |

A couple of trials of history is enough to learn port choice, but slowly (stage 2 took 2.6× longer) and weakly, especially in barrier sessions, where the probabilities stay fixed all session and a longer memory should pay off. Beyond ~8 trials, more history doesn't help: 512 and 1024 match 128. Windows 128, 512 and 1024 all learned the same two port-outcome heads (layer 0, heads 1 and 2, 40–49% of attention on port arrivals vs ~6% by chance). The short one looks back ~14 steps (about one trial); the long one looks back ~42 steps at 128 and ~62 at 512 and 1024, so even with the whole session available it settles on the last ~4 trials. At window 32 there is one strong port-outcome head (48%, ~12 steps back). The window-128 rerun reproduces `runs/transformer` (3.60 vs 3.59 reward/100 steps, settled better port 0.73 / 0.77 vs 0.69 / 0.77; same two heads at the same ages). Differences of ~0.04 between windows 128–1024 are within what one seed can tell apart.

**Probes** on the final-layer residual stream (same setup as above): best port 0.81 vs 0.36 untrained and 0.42 hex only, p(A) R² 0.55 vs −0.37 and 0.04, distance to A 0.86 vs 0.75 and 0.83, block changed 0.56 vs 0.50 and 0.50, session type 0.57 vs 0.52 and 0.52.

Caveats: single seed, like everything here. A run with learning rate 1e-4 was stopped at 5M steps (still at chance in stage 2); lr 3e-4 is the one reported. The 128-step window means it can't remember more than about 16 trials back (two layers), so anything older than that has to be re-learned; the window sweep below suggests it doesn't need more.

## Next

- **How does it learn?** Fit Rescorla-Wagner / HiddenStatePortLearner from `hexmaze` to the agent's choices. Does a Rescorla-Wagner learning rate capture it, or does it look like hidden-state inference (sudden switches)?
- **Where are port values stored?** Probe the trial memory `z` (saved as `z.npy`) as well as the step LSTM. Ablate the units that carry port value and check that choice drops to 50/50 while navigation survives.
- **Where does the map live?** The barrier-shift recovery means the agent holds some layout memory. Probe the step LSTM for "is hex X blocked" on hexes it has and hasn't visited this session.
- **Fit γ to the rats** and retrain with it, so the agent trades distance against probability the way they do.
- **Transformer:** which tokens do the port-outcome heads pick out (the arrival port? the reward bit?), and does ablating them drop port choice to chance while navigation survives? Is its gradual recovery after a probability change Rescorla-Wagner-like?
