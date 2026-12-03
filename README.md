# Hex-maze-agents

Training a recurrent neural network agent on the Berke Lab hex maze task, then looking inside it.

The rat's task: run between three reward ports (A, B, C) through a maze of hexes. Each trial starts at the port where the last one ended and ends at one of the other two. Each port pays off with its own probability. Within a session, either the **probabilities get reshuffled** (probability shift) or **a barrier moves** and the paths change (barrier shift), and the rat has to adapt.

The agent gets the same deal. It's a recurrent neural network trained with reinforcement learning across thousands of sessions (meta-RL), and **within a session it can only adapt through its recurrent state**. Its weights are fixed, and it's never told the maze layout, the reward probabilities, the session type, or when a block changes. Whatever it knows about the current session has to be in its activations, so the activations are what we probe and compare with the tabular models in [`hexmaze`](https://github.com/calderast/Hex-maze) (TD(λ), Rescorla-Wagner, hidden-state learners, …).

## Setup

```bash
pip install -r requirements.txt          # includes the hexmaze package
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

Trained agents are included, so you can skip step 1:
- `runs/agent/`: **the main agent.** 25M steps.
- `runs/agent_aux/`: the auxiliary-loss extension, trained under older settings (see below).

Each also has the checkpoints from the end of curriculum stages 1 and 2.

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

About 189k parameters. Two recurrent memories:

- **Trial memory:** a GRU that updates once per trial, when the agent arrives at a goal port. Its input is the agent's ordinary observation at that moment (current hex, reward, port-arrival flag, …), not a pre-digested summary. It has to learn what's worth remembering.
- **Step memory:** an LSTM that updates every hex step. It sees the observation plus the trial memory.
- There's also a reward-prediction head reading the trial memory. It's only trained in the extension (auxiliary loss); in the main agent it's unused.

**Why two timescales.** A single LSTM learns to navigate but never learns port choice. A reward has to survive about 20 steps of navigation before the next choice, and gradient descent didn't find that solution (see `EXPERIMENTS.md`, runs 1–6).

**Built-in structure, stated plainly.** (1) A memory that updates on port arrivals. Port arrival is a fair signal (rats can see the spouts), and the memory reads the raw observation, so this sets *when* it updates, not *what* it stores. (2) The curriculum, deliberately the same one the rats get. (3) The discount γ = 0.9, chosen by hand. Nothing tells the agent to track port values; it learns that because it earns more reward. What the architecture doesn't decide is the *form* of the learning: gradual Rescorla-Wagner-style updates, or sudden hidden-state-style switches. That's the question for mechanistic interpretability.

## Results (`runs/agent`, 200 sessions on held-out mazes)

| | reward/trial | better port, prob / barrier sessions | path length / shortest path to the port reached |
|---|---|---|---|
| **agent** | **0.61** | **0.71 / 0.83** | **1.12** |
| always picking the better port | ~0.70 | 1.0 / 1.0 | 1.0 |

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

Linear probes on the step-level LSTM state, 5-fold CV grouped by session, vs. the same agent with random weights:

| Target | Trained | Untrained |
|---|---|---|
| Which port is best (balanced acc, chance 0.33) | 0.83 | 0.52 |
| p(A) (R²) | 0.62 | −0.10 |
| Distance to port A (R²) | 0.82 | 0.77 |
| Block changed < 5 trials ago (balanced acc) | 0.54 | 0.53 |
| Barrier vs probability session (balanced acc) | 0.53 | 0.53 |

- **Port values are learned from reward alone.**
- **Distance to a port is not evidence of a learned map:** an untrained network decodes it almost as well, because it mostly follows from which hex you're on.
- **No clear "something changed" or session-type signal.**

(The untrained baseline is only 25 sessions, because untrained agents wander so much. Treat it as rough.)

## Extension: auxiliary loss (`runs/agent_aux`)

Adding one training signal, predicting whether the port it's arriving at will pay (`--aux_coef 1`), made port values sharper in an earlier comparison. The loss is binary cross-entropy on the reward-prediction head, trained only on outcomes the agent experiences, so it uses no hidden information. It is extra structure, though: it tells the agent that tracking port payoffs is worth doing.

**This comparison was run under older settings** (γ = 0.97, with trial timeouts), against a reward-only agent trained the same way:

| (older settings) | reward only | + auxiliary loss |
|---|---|---|
| Reward per trial | 0.56 | 0.60 |
| Better port (prob / barrier sessions) | 0.59 / 0.70 | 0.68 / 0.82 |
| "Which port is best" probe | 0.73 | 0.82 |

Navigation didn't depend on it. `runs/agent_aux` still runs with the current code, but it was trained under those older settings, so it isn't directly comparable to the main agent. Retraining it with the current settings would take one run.

## Next

- **How does it learn?** Fit Rescorla-Wagner / HiddenStatePortLearner from `hexmaze` to the agent's choices. Does a Rescorla-Wagner learning rate capture it, or does it look like hidden-state inference (sudden switches)?
- **Where are port values stored?** Probe the trial memory `z` (saved as `z.npy`) as well as the step LSTM. Ablate the units that carry port value and check that choice drops to 50/50 while navigation survives.
- **Where does the map live?** The barrier-shift recovery means the agent holds some layout memory. Probe the step LSTM for "is hex X blocked" on hexes it has and hasn't visited this session.
- **Fit γ to the rats** and retrain with it, so the agent trades distance against probability the way they do.
- A transformer over raw step history could replace the trial memory entirely and show, through its attention, which past moments it uses.
