# Clustering Playground for Neurocritical Care Monitoring

**How do the unsupervised clustering methods used in neurocritical care research behave on
multimodal ICU monitoring data when we *know* the right answer?**

**📖 Website: [bckmartin.github.io/Clustering_Playground](https://bckmartin.github.io/Clustering_Playground/)**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/hero_dark.png">
  <img alt="Synthetic ICP, PbtO2 and PRx with true states; the same hours clustered by k-means, GMM, HDBSCAN and an HMM; radar plot of state profiles" src="figures/hero.png">
</picture>

> [!WARNING]
> **All data in this repository are synthetic.** Results describe how methods behave under
> controlled conditions. They are **not clinical findings** and must not guide patient care.
> No real patient data are, or should ever be, added to this repository.

## Why

A systematic review of unsupervised clustering in neurocritical care (Tas et al., 2025;
18 studies) found results that depend heavily on configuration choices, rare validation (1 of
18 studies), small samples (median 42 patients) and little use of multimodal neuromonitoring.
Real data have no ground truth, so these problems are hard to see. This project simulates
ICU-like multimodal monitoring with a **known latent truth** and makes each method's mechanism,
strengths and failure modes visible.

## What's inside

| | |
|---|---|
| **Synthetic generator** (`src/neuroclust/synth`) | ICP, MAP, PbtO₂, heart rate and an EEG alpha/delta ratio from asynchronous devices; four latent states (stable, ICP crisis, impaired autoregulation, hypoxia) in a Markov chain; patient trajectories (improving / stable / deteriorating). PRx *emerges* from simulated ICP–MAP coupling. Every difficulty (separation, cluster shape, imbalance, patient heterogeneity, noise, artefacts, drift, gaps, sample size) is one config parameter. |
| **Preprocessing** (`src/neuroclust/pipeline`) | Artefact detection, alignment, CPP/PRx derivation, gap filling, windowing, scaling: small, tested, switchable steps. |
| **Methods** (`src/neuroclust/methods`) | k-means, hierarchical (Ward, average), Gaussian mixture, spectral, HDBSCAN, self-organising map, hidden Markov model, a GBTM-like trajectory mixture and DTW trajectory k-means, all behind one interface. |
| **Evaluation** (`src/neuroclust/evaluation`) | ARI, NMI, purity, confusion; silhouette, Calinski–Harabasz, Davies–Bouldin; patient-level stability; Hopkins (with a Gaussian null); dwell times, transitions. |
| **Experiments** (`experiments/`) | 15 config-driven sweeps, each answering one plain-language question; cached results in `results/`. |
| **Report** (`report/`) | A Quarto website with one page per method and experiment, interactive figures and radar plots of state profiles. |

## Key findings (in these simulations)

1. **Patient heterogeneity is the biggest threat.** With twice the reference between-patient
   variation, mean ARI across methods falls to 0.33. Per-patient scaling restores it to 0.67,
   at the price of discarding real differences in level.
2. **Multimodality matters.** ICP alone: mean ARI 0.24. All six signals: 0.68. PRx and PbtO₂
   give the largest gains.
3. **Configuration choices change the answer.** On one cohort, 32 defensible preprocessing
   pipelines give the HMM an ARI between 0.18 and 0.83.
4. **Internal quality is not correctness.** HDBSCAN has the best silhouette (computed on
   the 20% of windows it does not call noise) and the worst ARI.
   The Hopkins statistic is close to 1 even for a single Gaussian cloud.
5. **Every method always returns clusters**, even when the states are indistinguishable.
6. **For trajectories, baselines, not timing, are the obstacle.** Removing each patient's mean
   level lifts the GBTM-like mixture from ARI 0.36 to 0.85.

## Quickstart

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/bckmartin/Clustering_Playground.git
cd Clustering_Playground
uv sync --all-groups                      # install (pinned in uv.lock)
uv run pytest                             # run the tests
uv run python scripts/sanity_figures.py   # synthetic-data figures  -> figures/sanity/
uv run python scripts/method_figures.py   # method comparison       -> figures/methods/
uv run python experiments/run.py          # all experiments (cached) -> results/experiments/
uv run quarto render report               # website                  -> report/_site/
```

```python
from neuroclust.synth import SynthConfig, generate_cohort
from neuroclust.pipeline import PipelineConfig, run_pipeline
from neuroclust.methods import make_method
from neuroclust import evaluation as ev

cohort = generate_cohort(SynthConfig(n_patients=40, heterogeneity=2.0, seed=1))
data = run_pipeline(cohort, PipelineConfig(window_min=10, per_patient_scaling=True))
hmm = make_method("hmm", n_clusters=4).fit(data.X, data.lengths)
print(ev.summarize(data.y, hmm.labels_, data.X, data.lengths))
```

## Gallery

| | |
|---|---|
| ![](figures/sanity/01_patient_panel.png) A synthetic patient, true states on top | ![](figures/methods/01_method_gallery.png) Eight methods, one dataset |
| ![](figures/methods/06_radar_states_vs_hmm.png) State fingerprints as radar plots | ![](figures/methods/11_trajectories.png) Trajectory methods and patient baselines |
| ![](figures/sanity/05_difficulty_knobs.png) One parameter per difficulty | ![](figures/methods/05_dwell_times.png) Using time preserves episode durations |

## Repository layout

```
configs/            default cohort + trajectory cohort (YAML)
src/neuroclust/     synth/ pipeline/ methods/ evaluation/ viz/ style.py experiments.py report.py
experiments/        run.py + configs/ (one YAML per experiment)
results/            cached metrics (CSV) with the exact configs that produced them
scripts/            figure scripts (sanity, methods, hero)
report/             Quarto website
docs/               PLAN.md, design_choices.md (read this before interpreting results)
tests/              pytest suite
```

## Design choices

Choices that affect interpretation (how states are defined, how PRx is simulated, why CPP is
not a clustering feature, how imbalance works, how GBTM is approximated, and more) are
documented in [`docs/design_choices.md`](docs/design_choices.md).

## References

* Tas J, Rass V, Ianosi B-A, Heidbreder A, Bergmann M, Helbok R. Unsupervised Clustering in
  Neurocritical Care: A Systematic Review. *Neurocrit Care.* 2025;42(3):1074–1086.
  doi:[10.1007/s12028-024-02140-w](https://doi.org/10.1007/s12028-024-02140-w)
  ([open access](https://pmc.ncbi.nlm.nih.gov/articles/PMC12137476/))
* Czosnyka M, et al. Continuous assessment of the cerebral vasomotor reactivity in head injury.
  *Neurosurgery.* 1997;41(1):11–19.
* Nagin DS. *Group-Based Modeling of Development.* Harvard University Press; 2005.
* Further method references are listed on each method page of the report.

## Licence

[MIT](LICENSE) © 2026 Martin Beck
