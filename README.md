# From Classical Fluids to Quark–Gluon Plasma
### Fine-Tuning Scientific Foundation Models for Relativistic Hydrodynamics

**Research programme:** Nuclear Matter AI — HPC-Accelerated Scientific Foundation Model Fine-Tuning for Heavy-Ion Collision Simulations  
**Collision system:** ²⁰Ne + ²⁰Ne at √sₙₙ = 5.36 TeV  
**Reference solver:** MUSIC | **Proposed surrogate:** Poseidon-T | **AI baseline:** Fourier Neural Operator (FNO)  
**Research progress:** Experiments 01–04 · 29 December 2026

> **Research milestone — Experiment 04.** Scaling full fine-tuning from 186 to 5,000 simulated collision events reduced the mean event-wise temperature RMSE from **3.461 to 2.801 MeV**, a **19.07% reduction** on the same 30 previously evaluated events. The new Poseidon-T checkpoint also achieved **6.32% lower RMSE** than the historical FNO benchmark of 2.990 MeV. This is an encouraging preliminary milestone, not yet proof of superiority over FNO at equal training-data and compute budgets.

## Abstract

Numerical relativistic hydrodynamics is a central component of theoretical heavy-ion collision studies. Repeated numerical simulations across collision configurations and model parameters can be computationally expensive. This work investigates whether a pretrained scientific foundation model, Poseidon-T, can be adapted to predict the early hydrodynamic evolution of quark–gluon plasma (QGP) using public event-by-event Ne–Ne simulations generated with the IP-Glasma + JIMWLK + MUSIC + UrQMD framework.

The experiments progress from a small proof of concept, through a controlled comparison with a Fourier Neural Operator, to optimized fine-tuning and finally large-scale full fine-tuning. The task is to predict six physical fields and their recorded spatial support at proper time τ = 0.8 fm/c, given fields at τ = 0.4 fm/c. The earlier 186-event FNO outperformed Poseidon-T; the latest 5,000-event Poseidon-T experiment reversed this historical ranking on two previously evaluated development subsets. Eight epochs were completed before the Colab GPU session disconnected; the best checkpoint was saved at epoch seven based on validation loss. The findings motivate further testing of scientific transfer learning, matched-data benchmarks and high-performance computing (HPC) for scalable nuclear hydrodynamics surrogates.

**Keywords:** quark–gluon plasma; heavy-ion collisions; relativistic hydrodynamics; scientific foundation models; transfer learning; Poseidon-T; Fourier neural operators; MUSIC; HPC.

---

## 1. Scientific objective

The aim is to develop a fast, scientifically validated neural surrogate for the hydrodynamic stage of heavy-ion collisions, ultimately contributing toward a reusable **scientific foundation model for nuclear hydrodynamics**.

MUSIC numerically evolves relativistic fluid fields subject to energy–momentum conservation and dissipative hydrodynamic constitutive equations. Its calculations involve energy density, pressure, fluid velocity, a nuclear-matter equation of state, and viscous contributions [1]. The full simulation chain also includes initial-state and post-hydrodynamic physics.

Our current model learns an approximation to *recorded MUSIC outputs*, rather than solving these governing equations explicitly. It does not replace the complete collision simulator or establish greater physical accuracy than MUSIC.

| Conventional simulation | Proposed AI surrogate |
|---|---|
| Ne–Ne collision initial-state modelling with IP-Glasma and JIMWLK | Same underlying simulated initial state |
| MUSIC evolves the relativistic fluid numerically | Fine-tuned Poseidon-T predicts later hydrodynamic fields from an earlier MUSIC snapshot |
| Recorded fields at τ = 0.8 fm/c | Predicted fields at τ = 0.8 fm/c |
| Reference solution | Compare against MUSIC for errors, support, and eventually computational cost |

At this stage, the AI input is a MUSIC-generated snapshot at 0.4 fm/c, **not** a raw nuclear configuration. Only the selected early evolution interval is learned. UrQMD and later stages remain outside the prediction task.

## 2. Public dataset and preparation

**Dataset:** *Event-by-event hydrodynamic evolution for 20Ne+20Ne @ 5.36 TeV from IP-Glasma + JIMWLK + MUSIC + UrQMD framework* [2].

- Dataset record: [Zenodo 15750450](https://doi.org/10.5281/zenodo.15750450) (CC BY 4.0).
- Type: event-by-event, simulation-generated relativistic hydrodynamic fields; not detector measurements.
- Collision system: neon–neon, at a nucleon-pair centre-of-mass energy of 5.36 TeV.
- The initial benchmark uses the peripheral centrality archive `C90-100.tar.gz`. Experiment 04 expands the eligible pool using centrality archives in a predetermined order, from peripheral toward more central bins.
- Exact Experiment 04 per-bin counts, additional validation/holdout counts and event hashes must be retrieved from its saved `event_manifest.csv`, `archive_inventory.csv` and `centrality_allocation.csv`. These were not included in the reported results, so no inferred counts are presented.

### 2.1 One event, one supervised learning example

Each `hydro_results_<event_id>` represents an individual simulated collision. Its `evolution_all_xyeta.dat` file stores field values at recorded spatial grid locations over multiple proper times. An event ID is a label, not a chronological training sequence.

The input is a spatial map at 0.4 fm/c; the target is the map from the **same event** at 0.8 fm/c. An unseen event is then predicted independently. The model is not trained on all events with IDs numerically smaller than the test ID.

| Channel | Physical quantity |
|---:|---|
| 1 | Energy density |
| 2 | Pressure |
| 3 | Temperature |
| 4 | Stored transverse flow, x component |
| 5 | Stored transverse flow, y component |
| 6 | Stored longitudinal flow component |
| 7 | Recorded-cell support mask (0 or 1) |

The mask distinguishes recorded cells from locations without recorded values; missing cells are not assumed to be physical vacuum. Temperature is evaluated in MeV after converting the stored GeV values.

### 2.2 Preprocessing and data integrity

1. Read binary event records and their grid/time header.
2. Select the two required proper-time snapshots; exclude events missing a required snapshot.
3. Reconstruct recorded cells on the grid and take a fixed centre crop of 128 × 128. The initial peripheral sample has a 150 × 150 grid and 0.2 fm transverse spacing.
4. Form input and target tensors of shape `(7, 128, 128)`. The original 256-event dataset has shape `(256, 2, 7, 128, 128)`.
5. Split at **event level**, not at pixel level. Preserve historical evaluation events during dataset expansion.
6. Compute each physical channel's mean and standard deviation from active cells in the training split only, across the two snapshots. Normalized inactive cells are zeroed; the binary mask is unchanged.
7. In Experiment 04, cache sparse event data in SQLite with compressed coordinates and float32 field values, reconstructing dense tensors on demand to avoid keeping thousands of full grids in GPU memory. The notebook checks the historical dataset fingerprint before expanding the split.

## 3. Models, training objective and validation

### 3.1 Scientific foundation model: Poseidon-T

Poseidon is a pretrained operator-transformer architecture developed for PDE-governed systems [3]. Its pretrained fluid-dynamics knowledge offers a starting point for testing transfer learning to relativistic nuclear hydrodynamics — a different physical regime from its original pretraining.

The original checkpoint accepts four channels; this work adapts both input and output interfaces to seven channels. The adapted network contains **20,779,880 trainable parameters**; approximately **99.94%** of parameter scalars have compatible shapes and are transferred from the original model. Four mismatched tensors in the interfaces are initialized anew. All parameters are fine-tuned, not just adapters; no LoRA is used.

- Model: [camlab-ethz/Poseidon-T](https://huggingface.co/camlab-ethz/Poseidon-T)
- Source: [camlab-ethz/poseidon](https://github.com/camlab-ethz/poseidon)
- Repository commit: `b8fa28f59bd7f7673323f28d11a12c6f3a215c61`
- Pretrained checkpoint revision: `ec976ed5d25883ec9db4e486ebbeeefa9e08303b`

### 3.2 Baselines

| Approach | Purpose |
|---|---|
| MUSIC | Numerical simulation reference; not an AI training competitor |
| Persistence | Predict that the starting fields do not change |
| FNO | Compact Fourier neural operator trained on the same task |
| Pretrained Poseidon-T | Full fine-tuning; proposed method |

FNO is motivated by the published QGP surrogate study of Stewart and Putschke [4]. Our benchmark is a **local FNO implementation**, not a reproduction of that paper's reported experiments. It has 4,201,351 real scalar parameters, Fourier width 32, 16 modes, four spectral layers and padding 8.

An unpretrained Poseidon-T and other architectures remain future control experiments; neither is included in the reported rankings.

### 3.3 Learning and scoring

The training objective combines masked mean squared error over normalized physical fields at recorded target cells with a weighted binary cross-entropy loss for support prediction:

```text
Composite loss = masked physical-field MSE + 0.2 × weighted mask BCE
```

The positive-class weight is calculated from training target-mask occupancy as (1 − f)/f, clipped to [1, 1000]. This compensates for the sparse recorded-cell support. No explicit conservation-law or equation-of-state penalty is included.

For evaluation, temperature predictions are converted back to MeV. Temperature RMSE and MAE are computed on MUSIC-recorded target cells, irrespective of the predicted mask, then averaged across events. Mask IoU is the event-averaged intersection over union between predicted and reference support; prediction uses a mask-logit threshold of zero. These definitions prevent unrecorded background from artificially improving the reported temperature error.

## 4. Experimental progression

| Stage | Training events | Epochs | Scientific purpose |
|---|---:|---:|---|
| Exp. 01 — initial pilot | 44 | 3 | Verify pretrained model adaptation and learning |
| Exp. 01 — expanded pilot | 186 | 10 | Test whether scaling improves an illustrative event |
| Exp. 02 — FNO comparison | 186 | 10 | Establish a matched-data AI baseline |
| Exp. 03 — optimized fine-tuning | 186 | 30 | Test differential learning rates and scheduling |
| **Exp. 04 — large-scale fine-tuning** | **5,000** | **8 of 10 completed** | Test larger training pool and historical benchmark improvement |

The 186-event runs use 256 total events: 186 training, 30 validation, 30 development evaluation and 10 reserved development evaluation. The two evaluation subsets are preserved across later experiments. They were already inspected during development and are not independent final test sets.

### Experiment 01 — proof of concept

The first pilot used 64 events (44 training, 10 validation, 10 testing), three epochs, batch size one and learning rate 3 × 10⁻⁴. The adapted Poseidon-T performed forward and backward passes on a Colab Tesla T4. Validation composite loss fell from 1.2170 to 0.2268.

Expanding the pilot to 186 training events and ten epochs produced the following result for the same illustrative **validation** event, `hydro_results_144`:

| Metric | Initial pilot | Expanded pilot |
|---|---:|---:|
| Temperature RMSE (MeV) | 6.620 | 4.101 |
| Temperature MAE (MeV) | 5.585 | 3.406 |
| Support IoU | 0.5114 | 0.7143 |

This corresponds to a 38.05% RMSE reduction for that event alone. It established technical feasibility, not population-level performance or speed superiority over MUSIC.

### Experiment 02 — controlled FNO comparison

Both FNO and Poseidon-T were trained on the same 186 events for ten epochs, using AdamW with learning rate 3 × 10⁻⁴. On the 30-event evaluation subset, FNO achieved 3.217 MeV RMSE, versus 3.528 MeV for Poseidon-T. The persistence baseline produced 25.374 MeV, demonstrating that both models learned temporal evolution rather than simply copying the input.

The paired mean event RMSE difference (Poseidon-T minus FNO) was +0.311 MeV, with reported 95% bootstrap interval [0.048, 0.649] MeV. Thus the first matched-data comparison favored FNO.

### Experiment 03 — optimized Poseidon-T fine-tuning

Keeping the 186-event split fixed, both models were trained for 30 epochs. Poseidon-T used a lower backbone learning rate, larger rates for adaptation interfaces and normalization, cosine scheduling and gradient clipping. FNO retained its constant learning rate of 3 × 10⁻⁴.

FNO improved to **2.990 MeV**, while Poseidon-T achieved **3.461 MeV** on the 30-event subset. The best validation checkpoints were epoch 26 for FNO and epoch 9 for Poseidon-T. Poseidon-T training loss continued to decline, but validation loss increased after its best checkpoint, consistent with overfitting in this small-data regime.

The paired RMSE difference was +0.471 MeV (95% bootstrap interval [0.277, 0.723] MeV), again favoring FNO. This motivated the next experiment: substantially expand the training data rather than simply increase epochs.

![Experiment 03 spatial temperature predictions](Nuclear_Hydrodynamics_result/assets/fig05_experiment03_temperature_fields.png)

*Figure 1. Actual archived Experiment 03 spatial comparison for development event hydro_results_1874: MUSIC input and target, FNO and Poseidon-T predictions, and absolute errors. This is a historical result, not an Experiment 04 prediction.*

## 5. Experiment 04 — scaling to 5,000 events

### 5.1 Research hypothesis and configuration

**Hypothesis:** Full fine-tuning with substantially more collision events can improve the learned prediction of plasma evolution and reduce the generalization gap observed in Experiment 03.

Experiment 04 retains the original 186 training events, excludes all 70 historical validation/evaluation events from training, and adds eligible simulated events until the training pool reaches 5,000. The notebook reserves additional disjoint validation and new holdout events per centrality bin, each approximately 2% of the new training allocation. Early stopping monitors the historical validation set together with the new validation events.

| Parameter | Experiment 04 setting |
|---|---|
| Training events | **5,000** (26.88× the 186-event training set) |
| Historical validation / development sets | 30 / 30 + 10, preserved |
| New validation and holdout | Reserved deterministically per bin; exact counts in runtime manifest |
| Input / target proper time | 0.4 / 0.8 fm/c |
| Grid and channels | 128 × 128; six physical fields + mask |
| Model initialization | Original pretrained Poseidon-T, with adapted interfaces |
| Fine-tuning | Full network, 20.78 million parameters |
| Optimizer | AdamW |
| Initial backbone LR | 5 × 10⁻⁵ |
| Initial interface and normalization LR | 5 × 10⁻⁴ |
| Schedule | Cosine decay, minimum multiplier 0.05 |
| Weight decay | 0.01 |
| Gradient clipping | Max norm 1.0 |
| Batch size | 1 |
| Precision | FP32 |
| Seed | 42 |
| Maximum epochs | 10 |
| Early stopping | Patience 3, minimum meaningful improvement 10⁻⁴ |
| Checkpoint selection | Lowest observed validation composite loss |
| Runtime | Google Colab GPU training; CPU recovery/evaluation |

### 5.2 Training and checkpoint recovery

The initial validation loss was 0.975336, with temperature RMSE 30.135 MeV and support IoU 0.01434. Training continued for eight completed epochs before the GPU session disconnected during the ninth epoch. The best and last checkpoints were preserved in Google Drive.

| Epoch | Training loss | Validation loss | Validation RMSE (MeV) | Validation IoU |
|---:|---:|---:|---:|---:|
| 1 | 0.157496 | 0.148638 | 4.895578 | 0.831552 |
| 2 | 0.139289 | 0.142521 | 4.483108 | 0.835032 |
| 3 | 0.135903 | 0.140337 | 4.494804 | 0.818201 |
| 4 | 0.133705 | 0.139666 | 4.273239 | 0.837088 |
| 5 | 0.132004 | 0.138345 | 4.200643 | 0.852512 |
| 6 | 0.130616 | 0.137300 | 4.128510 | 0.844615 |
| **7 — selected** | **0.129408** | **0.136593** | **4.141776** | **0.846358** |
| 8 | 0.128298 | 0.136606 | 4.090975 | 0.848825 |

The selected checkpoint corresponds to epoch 7 because the selection criterion is the composite validation loss, rather than temperature RMSE alone. The epoch 8 temperature RMSE is lower, but its composite validation loss is slightly higher. The early-stopping counter was only 1/3 when the session disconnected; **early stopping did not terminate this run**. The eight completed epochs represent 40,000 training-event presentations, with 35,000 by the selected checkpoint.

![Training and validation curves](Nuclear_Hydrodynamics_result/assets/fig03_learning_curves.png)

*Figure 2. Experiment 03 shows separation between training and validation loss after its best checkpoint. Experiment 04 shows declining validation loss followed by a plateau within eight completed epochs. The validation composition and normalization differ, so absolute loss levels across the two panels are not a controlled comparison.*

![Experiment 04 validation trajectories and learning rates](Nuclear_Hydrodynamics_result/assets/fig04_experiment04_validation.png)

*Figure 3. Reported Experiment 04 validation temperature error, mask IoU and differential learning-rate schedule. The dashed marker denotes the selected seventh epoch.*

## 6. Results: historical benchmark milestone

### 6.1 Common 30-event development set

| Experiment / model | Training events | Temperature RMSE ↓ (MeV) | Temperature MAE ↓ (MeV) | Support IoU ↑ |
|---|---:|---:|---:|---:|
| Persistence | — | 25.37360 | 20.10470 | 0.66187 |
| Exp. 02 — FNO | 186 | 3.21652 | 2.58222 | 0.57462 |
| Exp. 02 — Poseidon-T | 186 | 3.52799 | 2.83999 | 0.60193 |
| Exp. 03 — FNO | 186 | 2.98983 | 2.39651 | 0.64476 |
| Exp. 03 — Poseidon-T | 186 | 3.46100 | 2.78520 | 0.63817 |
| **Exp. 04 — Poseidon-T** | **5,000** | **2.80099** | **2.25965** | **0.72556** |

![Comparison across experiments](Nuclear_Hydrodynamics_result/assets/fig01_development_benchmark.png)

*Figure 4. All trained models on the same 30 historical development events. Experiment 04 achieves the lowest recorded temperature errors and greatest recorded-support IoU, with a substantially larger training-data budget.*

Compared with Experiment 03 Poseidon-T:

- **RMSE:** 19.07% lower (3.461 → 2.801 MeV).
- **MAE:** 18.87% lower (2.785 → 2.260 MeV).
- **IoU:** +8.74 percentage points (63.82% → 72.56%).

Compared with the historical Experiment 03 FNO:

- **RMSE:** 6.32% lower (2.990 → 2.801 MeV).
- **MAE:** 5.71% lower (2.397 → 2.260 MeV).
- **IoU:** +8.08 percentage points (64.48% → 72.56%).

### 6.2 Reserved 10-event development set

| Experiment / model | Temperature RMSE ↓ (MeV) | Temperature MAE ↓ (MeV) | Support IoU ↑ |
|---|---:|---:|---:|
| Exp. 03 — FNO | 3.31784 | 2.65217 | 0.68942 |
| Exp. 03 — Poseidon-T | 3.53006 | 2.86714 | 0.67803 |
| **Exp. 04 — Poseidon-T** | **3.07353** | **2.52522** | **0.76672** |

The improved ranking also occurs on the reserved ten events, with RMSE 12.93% lower than Experiment 03 Poseidon-T and 7.36% lower than the historical FNO. These events have been evaluated previously; they are not a fresh independent test.

![RMSE across both development sets](Nuclear_Hydrodynamics_result/assets/fig02_two_development_sets.png)

*Figure 5. The direction of RMSE improvement is consistent across the two preserved development subsets. Data are aggregate reported measurements, not simulated confidence intervals.*

### 6.3 Scientific interpretation

The larger training pool exposes the model to more simulated hydrodynamic configurations. At the reported operating point, the new checkpoint predicts temperature more closely to MUSIC and identifies the recorded spatial support better than the previous Poseidon-T and historical FNO checkpoints. This makes Experiment 04 a meaningful milestone in our model-development programme.

However, the experiment also changes dataset composition, normalization, occupancy-derived weighting, epoch count and the schedule horizon. Consequently, the measured improvement belongs to the **complete Experiment 04 training configuration**; the isolated causal contribution of dataset size is not yet established.

No Experiment 04 event-level predictions, spatial temperature arrays or full evaluation archive were supplied for this research note. Its figures therefore reproduce the reported aggregate metrics and actual training history. Figure 1 is explicitly archived from Experiment 03. No synthetic Experiment 04 field maps or uncertainty estimates are presented.

## 7. Computational performance and HPC relevance

| Run | Training loop time | Median GPU inference (single event) |
|---|---:|---:|
| Exp. 02 — FNO, 10 epochs | 26.64 s | 2.41 ms |
| Exp. 02 — Poseidon-T, 10 epochs | 488.49 s | 57.32 ms |
| Exp. 03 — FNO, 30 epochs | 78.20 s | 2.51 ms |
| Exp. 03 — Poseidon-T, 30 epochs | 1,473.57 s | 58.76 ms |
| Exp. 04 — Poseidon-T, 8 completed epochs | 10,806.96 s (3.00 h) | Not measured comparably |

The archived Experiment 02/03 latency results are from Colab Tesla T4 GPU runs; timings are not end-to-end MUSIC comparisons. Experiment 04 training times exclude separate validation loops and setup, and the recovery evaluation ran on CPU. A directly comparable GPU latency and MUSIC solver runtime were not reported. Therefore no MUSIC-to-AI speedup is claimed. FNO was substantially faster than Poseidon-T in the earlier GPU inference benchmark.

The 5,000-event run demonstrates why HPC is relevant: expanding event pools, training scientific transformers, running controlled multi-seed benchmarks, and exploring additional collision configurations all increase compute requirements. The free-tier GPU disconnection also illustrates the practical value of persistent compute, distributed training and durable checkpoints.

For the proposed NSM AI for Science project, the next HPC stage could use distributed data-parallel fine-tuning, parallel event preparation, checkpoint/restart, matched FNO training and measured inference throughput. HPC suitability should be quantified with actual GPU-hours, memory, scaling and cost, not assumed from model size alone.

## 8. Milestone achieved and next scientific steps

**Achieved:** a pretrained classical-fluid PDE model has been adapted to a narrow relativistic hydrodynamic prediction task; the historical 186-event FNO error has now been surpassed by a 5,000-event fine-tuned Poseidon-T on both previously evaluated subsets.

**Not yet achieved:** a general nuclear-matter foundation model, a full MUSIC replacement, a speed advantage over FNO, or demonstrated prediction of experimental detector observables.

The next research priorities are:

1. Freeze the chosen checkpoint and evaluate once on the new, untouched Experiment 04 holdout, including performance by centrality.
2. Train FNO on the same 5,000 events, with identical splits and metric definitions. Compare accuracy, parameter count, GPU time and inference cost; repeat over multiple seeds and report paired uncertainty.
3. Compare pretrained versus randomly initialized Poseidon-T to quantify the value of pretraining. Use nested training-size subsets to establish the scaling curve.
4. Evaluate energy density, pressure and flow as well as temperature, equation-of-state consistency and physical conservation residuals. Temperature alone does not validate complete hydrodynamics.
5. Extend to other proper-time horizons and collision systems, test rollout stability, and ultimately examine final-state observables against independent data. Such work is necessary before calling this a general scientific foundation model for nuclear hydrodynamics.

## 9. Reproducibility and evidence

Experiment 04 notebook: `Experiment_04_LargeScale_PoseidonT_Finetuning.ipynb`.

The intended workflow is to clone the pinned Poseidon repository, load the pinned pretrained checkpoint, verify the earlier split fingerprint, acquire the public archives, build the sparse event cache, create disjoint splits, compute training-only statistics, fine-tune with differential learning rates, save checkpoints to durable storage, and evaluate the selected checkpoint without updating it.

The recovered checkpoint files were reported as:

| Artifact | Reported size / status |
|---|---|
| `poseidon_best.pt` | 79.62 MiB; epoch 7 |
| `poseidon_last.pt` | 238.86 MiB; last completed epoch 8 |
| `poseidon_loss_history.csv` | Eight completed epochs |
| `normalization.npz`, `event_manifest.csv`, `run_manifest.json` | Present in Google Drive |
| Dataset cache | Present in Google Drive |

The checkpoints and full original datasets are not bundled here. This research-note package includes the accessible evidence below, preserving the measured results and source configuration wherever available.

| Included artifact | Description |
|---|---|
| [Temperature benchmarks](Nuclear_Hydrodynamics_result/data/temperature_benchmarks.csv) | Experiment 02–04 reported aggregate metrics on both evaluation subsets |
| [Experiment 04 training history](Nuclear_Hydrodynamics_result/data/experiment04_reported_training_history.csv) | Eight completed epochs, recorded validation metrics and learning rates |
| [Experiment 04 checkpoint summary](Nuclear_Hydrodynamics_result/data/experiment04_reported_checkpoint.json) | Recovered training status and selected checkpoint |
| [Experiment 03 training history](Nuclear_Hydrodynamics_result/data/experiment03_poseidon_history.csv) | Archived Poseidon-T training and validation curves |
| [Exp. 02 manifest](Nuclear_Hydrodynamics_result/data/experiment02_run_manifest.json) · [Exp. 03 manifest](Nuclear_Hydrodynamics_result/data/experiment03_run_manifest.json) | Historical run configurations |
| [Exp. 02 costs](Nuclear_Hydrodynamics_result/data/experiment02_training_cost.csv) · [Exp. 03 costs](Nuclear_Hydrodynamics_result/data/experiment03_training_cost.csv) | Archived training-time measurements |
| [Exp. 02 latency](Nuclear_Hydrodynamics_result/data/experiment02_inference_latency.csv) · [Exp. 03 latency](Nuclear_Hydrodynamics_result/data/experiment03_inference_latency.csv) | Archived GPU latency measurements |
| [Exp. 02 paired summary](Nuclear_Hydrodynamics_result/data/experiment02_paired_temperature_summary.json) · [Exp. 03 paired summary](Nuclear_Hydrodynamics_result/data/experiment03_paired_temperature_summary.json) | Archived paired temperature-error comparisons |

Figures are stored in `Nuclear_Hydrodynamics_result/assets/` and supporting files in `Nuclear_Hydrodynamics_result/data/`.

## References

1. MUSIC documentation, [Relativistic hydrodynamics](https://webhome.phy.duke.edu/~jp401/music_manual/hydro.html).
2. Public ²⁰Ne+²⁰Ne event-by-event hydrodynamic simulation dataset, Zenodo, [doi:10.5281/zenodo.15750450](https://doi.org/10.5281/zenodo.15750450).
3. M. Herde et al., *Poseidon: Efficient Foundation Models for PDEs*, 2024, [arXiv:2405.19101](https://arxiv.org/abs/2405.19101); [official repository](https://github.com/camlab-ethz/poseidon).
4. D. Stewart and J. Putschke, *Fast prediction of the hydrodynamic QGP evolution in ultrarelativistic heavy-ion collisions using Fourier neural operators*, Physical Review C **113**, 014904 (2026), [doi:10.1103/jsh8-6tm7](https://doi.org/10.1103/jsh8-6tm7); [arXiv:2507.23598](https://arxiv.org/abs/2507.23598).

---

*Status: Preliminary computational research. All reported predictions are benchmarked against simulation-generated MUSIC reference fields. This research note documents the current experimental milestone and is not a peer-reviewed claim of general physical or computational superiority.*
