# Simulation findings for the CPM lab (2026-10-11)

Question: why does DPC select friction-consistent data in simulation but not in the lab, and does
segment sampling help? All results on l_shape (multisurface-racing repo, 10 Hz), single runs. "Usage" =
share of the QP solution coming from each friction dataset; "corners" = lateral acceleration in the top 20%.

## Status: sampling alone is not the solution yet

In simulation the clear friction selection comes from the QP (the original paper's mechanism); segment
sampling enriches the candidate pool (~60% matching data in corners) and the QP sharpens it (73-78%).
If the lab QP does not select, sampling alone gives roughly the pool purity, which is not enough. Two
routes, in this order:

1. **Recreate the original mechanism in the lab.** Then it must work *without* sampling; sampling
   only aids it. Find out what breaks it (data coverage and the reference are the main suspects below).
2. **Or sample so that the mechanism is not needed**, i.e. the pool alone is (nearly) pure. Only then
   does combining with an honest predictor (gamma-DDPC, see the end) make sense.

## Lab vs simulation: what explains the difference

| condition (sim) | QP's own friction selection | segment sampling (4 s x 6) |
|---|---|---|
| original setup (T_ini = 5 = 0.5 s, paired data) | works (uniform corners 45%, corr 0.81) | better (73%, corr 0.87) |
| input slack on (as in the lab) | unchanged (44%, 0.82) | unchanged (74%, 0.86) |
| short window T_ini = 2 (0.2 s) | **gone** (0%, 0.29), tracking much worse | **restored** (55%, 0.83) |
| unpaired data (mu=0.5 recorded at another speed) | **gone** (14%, 0.22) | **cannot help** (19%, 0.05) |
| measurement noise 5 cm / 0.01 rad | controller fails at mu=0.5 with any sampler | (not testable at this level) |

Separation = (implied mu at 1.1) - (implied mu at 0.5), as a share of 0.6, uniform friction, corners.
Corr = correlation of implied friction with true friction on the multi-friction track, corners.

1. **Input slack is not the cause.** With the slack penalized by lambda_sigma * num_traj it stays tiny.
2. **Window length matters**, but note the lab already tried larger T_ini without much effect.
3. **Paired coverage is a precondition for any selection.** The data must contain the *same maneuvers
   at the same operating points* with both tyre sets. If one tyre set is driven differently (other
   speeds, other lines, or an MPC that fails in different places), there is nothing to select between.
   Neither the QP nor any sampler can fix this. Most likely lab issue given the data collection.
4. Noise: untested at realistic lab levels; 5 cm / 0.01 rad without filtering breaks the controller.

## Hypothesis to test in the lab: the reference makes the wrong data cheaper

The lab reference is designed for high friction. In a tight corner on slippery tyres, high-friction
columns let the predicted trajectory follow the reference, so the tracking cost outweighs the past-
consistency penalty: the QP picks the data that *promises* the turn, not the data that matches the
car. Checks:
- log predicted vs realized trajectory in tight corners, together with the usage share per dataset;
  a false promise shows as large prediction error exactly when high-friction usage is high
- rerun with a reference that is feasible on low friction (slower speed profile): if selection
  improves, the reference is the driver
- larger lambda_sigma (past consistency more expensive) should shift usage toward the matching data

## Segment sampling (label-free, deterministic)

Rank short recorded segments by how well their own columns reproduce the current initial window
(affine ridge fit, sum g = 1); give the QP the columns of the best k non-overlapping segments.
Contextual sampling is the special case of one-column segments. Offline precompute per segment;
~2 ms per step. Code: dpc repo (`samplers.segment_precompute`, `samplers.segment_sampling`,
dispatch `sampling: segment` in `trajectory_dataset.py`).

    controller.path_sampling.sampling=segment
    ++controller.path_sampling.segment_length=40   # columns per segment
    controller.num_traj=240                        # = k * segment_length

- Set `OPENBLAS_NUM_THREADS=1`; otherwise the batched small solves oversubscribe threads (10x slower).
- Segment length is in columns: 40 columns = 4 s at 10 Hz, but 0.8 s at 50 Hz. Lower bound from the
  fundamental lemma: m * T_ini + n columns; upper bound: conditions constant within a segment.
- Fewer/longer segments separate more but get fragile at mu=0.5 (5 s x 2 failed there).
- The evidence weighting (forgetting factor) hurt in simulation at friction changes: the posterior
  is inverted for ~0.5 s after a change. Segment sampling has no memory.

## Offline checks that need no vehicle

`evaluation/exploratory/segment_sampling/offline/` in the multisurface-racing repo (paths and rates are
hard-coded for the sim data; the folder's README indexes all diagnostics and results):
- `offline_tuning.py`: share of the selected columns from the matching dataset in corners. Predicted
  the closed-loop ranking of the friction separation in simulation.
- `offline_qp_replay.py`: runs the real controller on recorded windows. Does **not** predict
  robustness at low friction (failures only appear in closed loop).
- Run the first one on lab data with paired recordings before any hardware run; if the matching share
  is ~50% in corners, the data is the problem, not the controller.

## Outlook: gamma-DDPC (not tested)

The "false promise" is a known property of regularized DeePC: g is chosen jointly with the tracking
objective, so the prediction bends toward what makes the reference cheap. gamma-DDPC (Breschi, Chiuso,
Formentin) and the projection regularizer ||(I - Pi) g||^2 (Doerfler, Coulson, Markovsky) fix the part
of the predictor that the initial window determines, which removes the false promise. But with pooled
mixed-friction data an honest least-squares predictor averages the frictions instead of selecting one,
and the QP's implicit selection disappears. So it needs a pure pool (route 2 above). It is derived for
LTI systems; for the vehicle it would run on the locally sampled data, recomputed each step, and needs
at least (T_ini + N)(m + p) columns. References to verify.
