# Design choices that affect interpretation

Every result in this repository depends on how the synthetic world was built and how it was
preprocessed. This file lists the choices that matter most, why they were made, and what
they imply. **All data are synthetic; nothing here is a clinical finding.**

## Synthetic data

### Four latent states
`stable / intact autoregulation`, `intracranial hypertension (ICP crisis)`, `impaired
autoregulation`, `brain tissue hypoxia` (`src/neuroclust/synth/states.py`).
Each state has typical levels of ICP, MAP, PbtO2, heart rate and an EEG alpha/delta ratio,
loosely inspired by ranges reported in the TBI monitoring literature. The values are
*plausible*, not clinically validated. Real physiology has no clean, discrete states; the
discreteness is what gives us a ground truth to score against.

### PRx emerges from ICP-MAP coupling (it is not sampled)
MAP carries slow vasogenic waves (AR(1), time constant ~1 min). ICP follows these waves with
a state-specific gain: near zero or slightly negative when autoregulation is intact, strongly
positive when the vascular bed is pressure-passive. The pipeline then computes PRx exactly
as on a monitor: the moving Pearson correlation of 30 consecutive 10-s means of ICP and MAP
(ICM+ convention; PRx was introduced by Czosnyka et al., 1997). Consequences:
* PRx is noisy at the 1-minute level (a 5-minute correlation of 30 samples is very noisy), just like the real index.
* Measurement noise and slow drifts push PRx towards zero, so the measured state means
  (~-0.06, 0.25, 0.50, 0.13) are smaller than the coupling formula suggests.
* PRx is computed with a **centred** window, so it lines up in time with the other
  features. That suits retrospective analysis; a bedside monitor uses a trailing window and
  lags by about 2.5 minutes.

### State dynamics: a trajectory-modulated Markov chain
States switch minute by minute, with geometric dwell times (default mean 75 min). When the
chain leaves a state, the next state is drawn with weights that depend on the patient's
slow *burden* curve, which is set by their trajectory (improving: high to low,
deteriorating: low to high, stable: flat). State changes ramp in over ~4 minutes rather
than jumping.

### Imbalance acts on both frequency and duration
With equal dwell times, no state can occupy much more than half of the time, because every
episode of it has to be followed by an episode of something else. `imbalance` therefore
splits the target occupancy `∝ exp(-imbalance·k)` evenly (square root each) between how
*often* a state is entered and how *long* it lasts (`markov.imbalance_split`). At high
imbalance, rare states are both infrequent and shorter. Both are realistic, but keep this in
mind when reading the imbalance experiment.

### Patient trajectories and the ICP trend
Besides changing state occupancy, each trajectory adds a slow linear ICP trend over the
recording (improving -4 mmHg, deteriorating +6 mmHg by default). Patient offsets
(heterogeneity) are often as large as these trends, which is why trajectory recovery is hard.

### Within-state shape
A slow latent "severity" factor moves several signals together within a state (`shape`),
with a quadratic term that bends clusters. At `shape = 0`, clusters are roughly elliptical
(after 10-minute averaging); at `shape > 1`, they are elongated and curved.

### Artefacts and missing data
Spikes (cough or suction, line flush, ECG lead noise, EEG muscle artefact), flat lines
(disconnection: either 0 or a frozen value), ICP zero drift (up to ±2 mmHg/day) and random
gaps. The generator keeps a mask of where artefacts were injected, so artefact detection can
be scored. ICP drift is deliberately *not* in that mask and cannot be detected from ICP
alone. Many real datasets carry this hidden bias.

### Nested cohorts
Patient *i* is always generated from the random stream `(seed, i)`, and trajectories are
assigned in shuffled blocks of 12. So a cohort of 40 contains exactly the same first 20
patients as a cohort of 20, and sample-size experiments compare like with like.

## Preprocessing

### CPP is not a default clustering feature
CPP = MAP - ICP is an exact linear combination of two other features. Including all three
(1) gives pressure double weight in distance-based methods and (2) makes full covariance
matrices singular, which wrecks Gaussian mixtures and HMMs. (With CPP included, a
full-covariance HMM dropped from ARI 0.77 to 0.51 on the default cohort.) CPP is still
computed and shown in profiles and radar plots.

### 10-minute windows by default
Long enough to average away measurement noise and to give a stable PRx summary, and short
enough that most windows contain a single state (mean "window purity" ≈ 0.97 with 75-minute
dwell times). Hourly windows mix states. The window-length experiment makes this trade-off
visible.

### Windows with any missing feature are dropped by default
Simple and transparent, but it removes about 20% of windows and splits each patient's
sequence into segments. Sequence models (HMM) receive these segments as separate sequences
(`WindowData.lengths`), so two windows hours apart are never treated as neighbours.

### Artefact detection
A range check, a Hampel filter (10-minute centred window, at least 21 samples, 4 robust
SDs) and a flat-line detector (≥2 minutes of identical values), with a 30-s safety margin
around every detection. On the default cohort this finds 96 to 100% of injected spikes and
flat lines, and wrongly removes 0.5 to 1.7% of clean samples, at similar rates in every
state (tested), so cleaning does not bias one state.

## Methods

### Subsampling for O(n²) methods
Hierarchical, spectral and HDBSCAN clustering are fitted on at most 3,000 windows. Every
other window is labelled by its 5 nearest fitted neighbours. This is a practical
compromise; the fitted subsample is exposed (`fit_index_`) for dendrograms.

### Self-organising map: two-stage clustering
An 8×8 SOM is trained and its 64 prototypes are clustered with Ward linkage into *k*
groups (Vesanto & Alhoniemi, 2000). The SOM itself does not produce *k* clusters.

### GBTM analogue
`GBTMMethod` is a finite mixture of quadratic trajectories fitted by EM, which is the
statistical core of group-based trajectory modelling (Nagin, 2005). It differs from GBTM
software in four ways:
* Gaussian outcome only (no censored-normal, Poisson or logit models);
* one polynomial degree for all groups;
* no time-varying covariates;
* missing hours are interpolated beforehand.

Like GBTM, it assumes that patients in a group differ only by noise around the group curve
(no random effects). That is a real limitation when patients have different baselines.

### DTW trajectory k-means is not GBTM
Dynamic time warping lets curves stretch in time, so it groups similar *shapes* even when
they occur at different times. That is a different question from "which patients follow
the same course over time".

## Evaluation
Ground truth for a window is its **majority state**. Ground truth for a patient is their
**trajectory**. Window-level ARI therefore cannot reach 1 when windows mix states. With
10-minute windows the ceiling is close to 1.

### Evaluation caveats found while building this project
* **Hopkins statistic.** In 6 dimensions, a single Gaussian cloud scores ≈1, just like our
  clustered data. We therefore report it next to a single-Gaussian null
  (`evaluation.hopkins_gaussian_null`) and never on its own.
* **Silhouette with noise.** HDBSCAN's silhouette is computed on its non-noise windows only,
  which are the easy, dense ones. That is why it can have the best silhouette and the worst ARI.
* **Confusion matrices** include a "noise" column and are normalised by the full number of
  windows per true state, so discarding data cannot look like accuracy.
* **Stability** refits on 80% patient subsamples, each with a different seed; the score
  therefore includes seed variance, and about 64% of the cohort is in the
  training set of both runs (80% of each run's patients).
* **GBTM-like BIC** keeps decreasing past the true number of trajectory groups on our cohorts,
  and Gaussian-mixture BIC on the window data is lowest at k = 7, not 4. BIC rewards modelling
  patient baselines and curvature with extra components.
* **Per-patient scaling** removes patient baselines (and with them most of the heterogeneity
  problem), but it also removes genuine between-patient differences in level. It answers
  "which states occur within patients?", not "which patients are alike?".
