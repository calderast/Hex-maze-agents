# Experiment log

What was tried, in order, and what it showed. Numbers are rolling training metrics unless marked *held-out*. "Better port" = fraction of trials ending at the available port with the higher reward probability (chance 0.50, ties excluded). Reference points on real mazes: random play ≈ 0.46 reward/trial (with the U-turn rule), always picking the better port ≈ 0.70.

## Summary

| # | Setup | Result | Takeaway |
|---|---|---|---|
| 0 | Random walker, U-turns allowed, 100-step timeout | 89% of trials time out, 0.05 reward/trial | Reward too sparse to learn from on real mazes |
| 0b | Random walker, no U-turns | 11% time out, 0.46 reward/trial, 49 steps/trial | U-turn rule makes reward common, so it was added (later removed, see #8–9) |
| 1 | Flat LSTM, BPTT 40 steps (~2 trials), U-turn rule | Paths 2.8× → 1.44× optimal by 2.3M steps; better port stays at 0.50 | Navigation is easy; port choice not learned |
| 2 | Flat LSTM, BPTT 160 steps (~8 trials) | Paths 1.21× at 7.2M; better port 0.51 | A longer gradient window alone doesn't fix it |
| 3 | **Oracle:** flat LSTM given the true probabilities as input | Better port 0.49 → 0.81 by 5.1M | The choice is learnable, so **memory is the bottleneck** |
| 4 | Flat LSTM + auxiliary reward-prediction loss | Aux loss stuck at 0.687 (chance = ln 2 = 0.693) at 9.7M; better port 0.51 | Even a direct supervised signal doesn't make the LSTM remember |
| 5 | Supervised test, no RL: LSTM predicts port reward from a random walker's observation stream | Loss ≈ 0.69 with 160- **and** 640-step windows | Failure isn't specific to RL |
| 6 | Environment check | Empirical reward rates 0.103 / 0.506 / 0.904; Rescorla-Wagner on trial records reaches only 0.646 | Env is correct. Memory signal is real but small (few visits per port per block), and buried under ~20 navigation steps per trial |
| 7 | **Two-timescale agent:** trial-level GRU + step-level LSTM, U-turn rule, no curriculum | Better port 0.54/0.60 by 1M. *Held-out* at 7.7M: reward 0.60, better port 0.71 (prob) / 0.79 (barrier), paths 1.22× | Ticking memory once per trial solves it |
| 8 | Remove U-turn rule: how hard is exploration? | Real mazes: 11% of random walks reach a port in 100 steps. Training mazes (15/15/15): median 168 steps, 77% within 300 | Exploration needs help → curriculum |
| 9 | **Curriculum** (training mazes at 100% → training mazes at 0.9/0.5/0.1 → full task), no U-turn rule | Stage 1 passed at ~4M (paths 10× → 1.26×, timeouts 27% → 0%). Stage 2 passed at 8.7M (better port 0.70). Stage 3 at 16.4M: reward 0.60, better port 0.69/0.78, paths 1.28×, no timeouts; *held-out* reward 0.58 at 15.4M | Same final performance with fewer hand-built rules |
| 10 | **Curriculum, barrier map hidden** (agent sees only open directions from its hex), 25M steps. This is `runs/agent` | Stage 1 passed at 3.6M, stage 2 at 6.7M (both faster than #9). *Held-out:* reward 0.61, better port 0.71 / 0.82, paths 1.13×. After a barrier move, paths jump 1.12× → 1.52× and recover in 2–4 trials. Probes: best port 0.86 vs 0.47 untrained; distance to port 0.82 vs 0.79 | The map wasn't needed; navigation is learned within each session. Barrier shifts are now a real test. "Distance is encoded" doesn't beat baseline, so that claim from #7 was overstated |

| 11 | **GRU reads the raw observation** at port arrival, not the pre-packaged "port × rewarded" code. Same curriculum, 25M steps. With the auxiliary reward-prediction loss | Stage 1 passed at 3.1M, stage 2 at 9.7M (vs 6.7M in #10). *Held-out:* reward 0.60, better port 0.68 / 0.82, paths 1.08× (corrected metric, see below). Probability shifts: stronger perseveration (0.31–0.35), crosses chance at ~trial 10 (vs ~5 in #10). Probes: best port 0.82 vs 0.35 untrained | Learns without pre-digested input, just more slowly, and it adapts more slowly within a session too |
| 12 | Same as #11 but **no auxiliary loss** (`--aux_coef 0`), 25M steps. Main agent until #15; replaced | Stage 1 passed at 2.6M, stage 2 at 12.3M (vs 9.7M). *Held-out:* reward 0.56 (vs 0.60), better port 0.59 / 0.70 (vs 0.68 / 0.82), paths 1.08× (same). Within a block it only reaches ~0.69 better-port choice (vs ~0.83). After a probability change both agents cross chance around trial 10, but this one climbs back more slowly. Probes: best port 0.73 vs 0.32 untrained (with the loss: 0.82) | Port values are learnable from reward alone, but the auxiliary loss makes them sharper. Navigation doesn't depend on it |
| 13 | **Average-reward objective:** each step costs ρ, the agent's running average reward per step (~0.03); discount raised to 0.995 | Navigation learned (paths 1.12×). Port choice **never** learned: 18M steps in stage 2 at 50%, policy randomness collapsed (entropy 0.12) | Probably too noisy: with a near-1 discount each choice is judged on ~10 trials of random future reward. Removed |
| 14 | **Discount γ = 0.9** (picked so 0.9-vs-0.5 break-even ≈ 5.6 extra steps, mid-range for real mazes), still with timeouts | Stage 2 passed after 3.6M steps in it (vs 9.7M at γ = 0.97). *Held-out:* reward 0.61, better port 0.69 / 0.81, paths 1.12× | Shorter horizon = less noise = faster port learning. Surprisingly *less* nearest-port-driven than γ = 0.97 (see below) |
| 15 | **γ = 0.9, no timeouts** (trial lasts until a port is reached; 2000-step emergency stop abandons the session). This is `runs/agent` | Stage 1 at 3.1M, stage 2 at 6.1M. *Held-out:* reward 0.61, better port 0.71 / 0.83, paths 1.12×, 0 stuck sessions (9 of ~10k during training) | Best and simplest agent so far |
| 16 | **Transformer over raw step history** instead of both recurrent memories (2 layers, 4 heads, 128-step window, learned per-age attention bias; `train_transformer.py`, lr 3e-4), same settings as #15 otherwise. This is `runs/transformer` | Stage 1 at 2.0M, stage 2 at 5.1M. *Held-out:* reward 0.58, better port 0.63 / 0.75, paths 1.04×, 0 stuck. Strongly nearest-port-driven (better port at +6 steps: 0.01–0.02). Two layer-0 heads put 42–44% of attention on port-arrival tokens (chance 6%; untrained at chance). Probes: best port 0.81 vs 0.34 untrained. A parallel run at lr 1e-4 was stopped at 5.1M, still at chance in stage 2 | A flat memory can learn port values from reward alone if it can attend straight back to the outcomes, with no trial-level structure. Better navigation, weaker port choice than #15 |
| 17 | **Context-window sweep** for #16: windows 32, 128, 512, 1024 steps (≈2, 8, 32, 64 trials per layer), KV cache now carried across rollouts like the LSTM state. `runs/transformer_w*` | Stage 2 passed at 13.3M / 5.1M / 5.1M / 6.1M. *Held-out* (same 200 sessions): reward 0.56 / 0.58 / 0.58 / 0.58; better port 0.63/0.66, 0.67/0.75, 0.63/0.75, 0.63/0.75; best-port probe 0.68 / 0.81 / 0.79 / 0.79. 128–1024 learn the same two port-outcome heads (the longer one looks back ~42 / 62 / 62 steps); 32 has one, ~12 steps back | ~2 trials of history learns slowly and weakly (barrier sessions suffer most); beyond ~8 trials more history doesn't help, and the agent uses only the last ~4 trials even when the whole session is available. The 128 rerun reproduces #16 |

**Metrics (after run 17):** reward per trial and "better port" over all trials made the transformer (#16–17) look worse than the LSTM (#15), but the agents are trained on discounted reward, where walking time counts. On reward per step the transformer is ~5% *better* (3.59 vs 3.42 per 100 steps; discounted reward per trial 0.110 vs 0.103): trials are 2 steps shorter, 1.4 from fewer detours and 0.6 from choosing nearer ports. Port choice is now reported on settled trials (≥ 15 into a block; the "all trials" number mixes in post-change perseveration), and when both ports are equally far (value knowledge without the distance trade-off): there the transformer is close to the LSTM on 0.9 vs 0.1 (0.93 vs 0.97) but clearly worse on 0.9 vs 0.5 (0.70 vs 0.87). Probes also get a hex-only baseline (a one-hot of the current hex): it decodes distance to A as well as any network (0.82 for `runs/agent`).

**Recording fix (after run 16):** `record.py` used to pair each hidden state with the labels of the *next* step: h was computed from the observation before the move, the labels (hex, distance, reward, …) were read after it, and in LSTM recordings z was taken after the move too. A probe for the current hex confirmed it (h decoded the previous row's hex at 0.87 vs its own at 0.71; after the fix, 0.87 for its own). Each row now describes one moment: on `hex`, having just read that step's observation, before moving. Behavior is unaffected. Probe numbers barely moved (best port 0.83 → 0.84, p(A) 0.62 → 0.64 for `runs/agent`), because they target slowly changing variables; step-level probes would have been off.

**Metric fix (after run 10):** "path length / optimal" used to divide by the distance to the *nearer* of the two available ports, even when the agent went to the farther one. On real mazes that mixed port choice into the navigation measure, so path numbers in runs 1–10 overstate inefficiency. It now divides by the shortest path to the port actually reached.

## Details worth keeping

**Probes from run 7** (*held-out*, linear probes on the step-level LSTM, 5-fold CV grouped by session, vs. the same agent with random weights):

| Target | Trained | Untrained |
|---|---|---|
| Which port is best (balanced acc, chance 0.33) | 0.83 | 0.64 |
| p(A) (R²) | 0.64 | 0.41 |
| Distance to port A (R²) | 0.78 | 0.38 |
| Block changed < 5 trials ago (balanced acc) | 0.54 | 0.51 |
| Barrier vs probability session (balanced acc) | 0.50 | 0.44 |

The untrained baseline is high for "best port": random recurrent dynamics already mix reward history into the state. Only the gap above baseline is learned.

**Behavior from run 7:** after a probability shift, better-port choice drops to 0.40 (perseverating on the old best port), returns to chance within ~5 trials, and reaches ~0.75 by trial 15. After a barrier shift there's no dip, as expected, since probabilities didn't change. There's also no lasting path cost, but the agent could see the barrier map.

**Bug found along the way:** with all ports at 100% (stage 1), the better-port metric broke ties toward the lower-lettered port, so stage-1 `p_best` values in `runs/curriculum/log.jsonl` are meaningless. Ties are now excluded.

**Distance vs. probability (late in blocks, ≥ 15 trials in).** P(choose the better port) when the 0.9 port is 6 steps farther than a 0.1 port: 0% at γ = 0.97 (#12), 52% at γ = 0.9 with timeouts (#14), 71% at γ = 0.9 without (#15). The lower discount made the agent *less* distance-driven, the opposite of what the discount alone predicts. Likely reading: the γ = 0.97 agent learned port values poorly and fell back on "go to the nearer port." Removing timeouts helped further, consistent with timeouts adding hidden time pressure. All agents still lean toward the nearer port more than an ideal agent would.

**Timeouts removed (after run 14).** A timed-out trial ended with no reward and teleported the agent back to its start port, something rats never experience, and added time pressure beyond the discount. Cost of removing them: untrained agents wander for hundreds of steps per trial, so early evaluation and untrained-baseline recordings are slower (baselines now use 25 sessions).

## Caveats

- Run 7's numbers used the U-turn rule; runs 9–10 don't.
- The debugging options behind runs 1–8 (the U-turn rule, the oracle input, the single-LSTM agent, starting without the curriculum) have been **removed from the code** to keep it simple. This log is the record of what they showed.
- Runs 1–9 all **gave the agent the full barrier map**. That made barrier-shift results meaningless as a comparison to rats (it was told exactly what moved). Run 10 fixed this, and the barrier-map option has since been **removed from the code**, so runs 1–9 can't be reproduced exactly as logged.
- Map-visible vs map-hidden comparisons are confounded by training length (15.4M vs 25M steps). At equal steps their path ratios matched.
- The auxiliary-loss comparison (#11 vs #12) used γ = 0.97 with timeouts and was never rerun with the current settings. The auxiliary loss has since been **removed from the code**, to keep the agent reward-only.
- The trial-level GRU is still hand-built structure in all two-timescale runs.
- Single seed for everything.
