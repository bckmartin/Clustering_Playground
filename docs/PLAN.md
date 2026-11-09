# Project plan

This plan implements the scope in `CLAUDE.md`. Package name: **`neuroclust`**.

## Repository structure

```
.
├── configs/                  # generator + pipeline YAML configs (default cohort)
├── src/neuroclust/
│   ├── style.py              # ONE palette, variable labels/units, matplotlib + plotly themes
│   ├── config.py             # YAML <-> dataclass helpers
│   ├── synth/                # M1: synthetic multimodal cohort with latent ground truth
│   │   ├── states.py         #   state definitions (means, couplings, shapes)
│   │   ├── markov.py         #   Markov chain with trajectory-dependent transitions
│   │   ├── signals.py        #   physiology: ICP/MAP coupling (-> PRx), PbtO2, HR, EEG
│   │   ├── artefacts.py      #   spikes, flat lines, drift, gaps
│   │   └── generator.py      #   SynthConfig + generate_cohort()
│   ├── pipeline/             # M2: small, switchable preprocessing steps
│   ├── methods/              # M3: one interface for 9 clustering methods
│   ├── evaluation/           # M4: extrinsic, intrinsic, stability, tendency, temporal
│   └── viz/                  # reusable figures (patient panels, radar plots, ...)
├── experiments/              # M5: config-driven sweeps; results cached in results/
├── report/                   # M6: Quarto website (GitHub Pages)
├── tests/                    # pytest
└── .github/workflows/        # CI: lint + tests, build + deploy report
```

## Milestones

| | Deliverable | Key figure |
|---|---|---|
| M1 | Generator with 4 latent states x 3 trajectories, every difficulty as a parameter | Multimodal patient panel with true states shaded |
| M2 | Artefact removal, alignment, CPP/PRx derivation, gap filling, windowing, scaling | Raw vs cleaned signal; feature space coloured by truth |
| M3 | k-means, hierarchical (Ward/average), GMM, spectral, HDBSCAN, SOM, HMM, trajectory k-means | Same data, every method's labels side by side |
| M4 | ARI/NMI/purity/confusion, silhouette/CH/DB, bootstrap stability, Hopkins, dwell/transition metrics | Metric dashboard for one cohort |
| M5 | One-difficulty-at-a-time sweeps + multiverse (configuration choices) + validation-cohort experiment | ARI vs difficulty curves per method |
| M6 | Quarto site: method pages, experiment pages, radar plots, cheat sheet; README + hero figure | Hero figure |

## Design choices that affect interpretation
Each choice is written up in `docs/design_choices.md` as it is made.
