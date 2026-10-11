# Simulation findings for the CPM lab (2026-10-11)

Question: why does DPC select friction-consistent data in simulation but not in the lab? All results on
l_shape (multisurface-racing repo, 10 Hz, T_ini = 5), single runs. "Usage" = share of the QP solution from
each friction dataset; "corners" = lateral acceleration in the top 20%. Details and scripts:
`evaluation/exploratory/segment_sampling/` (README) in the multisurface-racing repo.

## Most likely cause in the lab: the reference, then the data

1. **An infeasible reference breaks the controller whatever data it gets.** With the speed profile at
   1.1x (and above) at mu=0.5, the car leaves the track at the first corner. Just before, the baseline QP
   shifts to mu=1.1 data (55-63% usage, vs 31% at 1.0x): the "false promise" seen in the lab. But an
   **oracle** that samples only from the matching dataset fails the same way. Wrong data is the symptom,
   not the cause. There is no range where the reference is too aggressive but drivable: 1.0x is fine,
   1.1x fails.
2. **Paired coverage is a precondition.** With mu=0.5 recorded at a different speed than mu=1.1, neither
   the QP nor any sampler selects (corner usage 14-19% separation). The data must contain the same
   maneuvers at the same operating points with both tyre sets.
3. Input slack (as in the lab) changes nothing. A short window (T_ini = 2) removes the QP's own selection,
   but the lab already tried longer T_ini without effect.

## Checks for the lab, in order

1. **Feasible reference:** rerun with a speed profile that the slippery tyres can drive. If the QP's
   selection comes back, the reference was the problem (and the original paper mechanism holds).
2. **Oracle DPC:** you know which tyres are mounted, so sample only from that tyre set's dataset. If even
   the oracle fails, data selection is not the problem.
3. **Data:** check that both tyre sets cover the same maneuvers and speeds (recording with an MPC that
   fails in different places breaks this).
4. Log the prediction ("promise") gap: planned position 0.9 s ahead vs where the car is then. A false
   promise shows as a large gap; correct data lowered it by ~20% in simulation.

## Oracle in simulation (what correct data buys)

| variant | tracking uniform mu=0.5 / 1.1 [m] | promise gap [m] | tracking multi [m] | multi corners usage corr |
|---|---|---|---|---|
| contextual sampling (baseline) | 0.155 / 0.208 | 0.17 / 0.16 | 0.191 | 0.81 |
| segment-gated (below) | 0.174 / 0.194 | 0.14 / 0.13 | 0.191 | 0.95 |
| oracle | 0.182 / 0.180 | 0.14 / 0.13 | 0.192 | 0.98 |

Correct data gives more honest predictions but not better tracking overall (better at mu=1.1, worse at
mu=0.5). In simulation the QP's own selection is already good enough at a feasible reference.

## If selection is needed: what works

- **The fit needs freedom.** Deciding the friction by how well a dataset's columns reproduce the initial
  window (affine fit) is 96-98% correct in corners with 40 columns and ridge 0.01, but only ~70% with
  20 columns and ridge 0.1. The lab's evidence weighting (`path_sampling.evidence`, defaults neighbours
  20, ridge 0.1) sits in the weak regime; use neighbours 40, ridge 0.01.
- **Segment-gated contextual sampling** (no labels): the best-fitting recorded segment (25 columns, ridge
  0.01) admits only its own recording (or +-gate columns of it); contextual sampling draws within it.
  Corners 100% correct (sampled = used), tracking as baseline:

      controller.path_sampling.sampling=contextual
      ++controller.path_sampling.segment_gate=100000     # columns; 500 = +-1 lap works as well
      ++controller.path_sampling.segment_length=25

  It needs the data's time structure (shuffled columns break it) and paired data. Pure segment sampling
  (`sampling=segment`, the QP gets only the best segments) selects well too but tracks 2-3 cm worse:
  a few passes lack the diversity the QP needs.
- The evidence weighting with forgetting hurt at friction changes (posterior inverted ~0.5 s).

## Practical

- Batch runs: `OPENBLAS_NUM_THREADS=1` (segment code: 10x slower otherwise).
- `controller.solver_options` passes OSQP settings through (eps 1e-4, no polish: ~10% faster, for
  screening).
- Sim-side switches (multisurface-racing `DPC.py`): `DPC_ORACLE`, `DPC_ABORT_ERROR`, `DPC_MAX_TIME`,
  `DPC_NO_LIDAR`, and the planned trajectory is logged (`pred_xy`).

## Outlook: gamma-DDPC (not tested)

The false promise is a known property of regularized DeePC (g chosen jointly with the tracking objective).
gamma-DDPC (Breschi, Chiuso, Formentin) or the projection regularizer ||(I - Pi) g||^2 (Doerfler, Coulson,
Markovsky) remove it, but with mixed-friction data they average instead of select, so they need a pure
pool, e.g. from the gated sampling. References to verify.
