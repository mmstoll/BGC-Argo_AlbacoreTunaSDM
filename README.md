# BGC-Argo_AlbacoreTunaSDM
Code and analysis for “Leveraging 4-Dimensionally Mapped Ocean Biogeochemistry to Transform Species Distribution Modeling” (Figs 1-4)

| Model | Predictors |
|---|---|
| **BGC + temp SDM** | chlorophyll, particulate organic carbon, oxygen, depth-resolved temperature, SST |
| **temp SDM** | depth-resolved temperature, SST |

Both models are XGBoost classifiers trained on tag-derived presences and time-matched pseudo-absences. They predict the probability of occurrence on a 1° × 1°, monthly grid from 2.5 to 300 m for 2004–2013.

> **Data availability.** The tagging data, environmental predictor grids and SDM output are not publicly available, so the notebooks cannot be run without them. Committed notebook outputs, figures and summary tables show the results.

## Files

| File | What it does |
|---|---|
| `sdm_common.py` | Shared settings: file paths, predictor sets, XGBoost hyperparameters, habitat threshold, the leave-fish-out split, and figure styles, colormaps and map setup. |
| `SDM_train_predict_evaluate.ipynb` | Cross-validates both SDMs (leave-fish-out, random hold-out, leave-one-season-out). It trains the final models on all data and predicts over the North Pacific domain. |
| `Fig1_3D_SDMs.ipynb` | **Fig. 1.** A 3D view of the BGC + temp SDM's seasonal mean probability of occurrence for Winter (DJF) and Summer (JJA). |
| `Fig2_habitat_thickness.ipynb` | **Fig. 2.** Habitat thickness difference (BGC + temp − temp) for Winter and Summer. Also gives habitat-volume statistics and a supplementary figure of each model's thickness. |
| `Fig3_fish_track.ipynb` | **Fig. 3.** SDM depth sections along the track of tag #1090269, with its observed dive depths and mapped track. Both models are retrained without this fish's fold (LFO_2). |
| `Fig4_EMD.ipynb` | **Fig. 4.** Earth Mover's Distance between observed depth distribution and each SDM's depth profile, for long-migratory fish in Winter (Jan–Apr) and Summer (Jun–Sep). Predictions are run for each leave-fish-out fold. |
| `environment.yml` | Conda environment. |
