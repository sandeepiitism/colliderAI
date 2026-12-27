# Experiment 02: FNO vs. Poseidon-T for Heavy-Ion Collision Hydrodynamics

**Research project:** From Classical Fluids to Quark–Gluon Plasma — Scientific Foundation Models for Relativistic Hydrodynamics

This experiment compares a compact Fourier Neural Operator (FNO), trained from random initialization, with a fully fine-tuned pretrained Poseidon-T model. Both models predict the evolution of simulated neon–neon collisions from proper time **0.4 fm/c to 0.8 fm/c**. The MUSIC hydrodynamics solver provides the numerical reference.

> **Key result:** On 30 fresh held-out collision events, FNO achieved a mean event-wise temperature RMSE of **3.2165 MeV**, compared with **3.5280 MeV** for Poseidon-T. FNO also had **23.78× lower median inference latency** on the same Tesla T4 GPU. Poseidon-T achieved a higher mean validity-mask IoU than FNO, although the persistence baseline had the highest mask IoU. These are preliminary, single-seed simulation benchmarks, not a comparison against experimental detector measurements or evidence of a full MUSIC replacement.

![Fresh test temperature and mask benchmarks](results/fresh_test_benchmark.png)

## 1. Scientific problem and experimental workflow

Relativistic hydrodynamics models the evolution of the hot, expanding medium produced in ultrarelativistic heavy-ion collisions. Event-by-event numerical simulations can be computationally expensive. This study investigates whether a pretrained scientific foundation model offers a performance advantage over a conventional neural operator when the two models use the same simulation inputs and training events.

```text
                     MUSIC at τ = 0.4 fm/c
                    7 × 128 × 128 input tensor
                              |
                  +-----------+-----------+
                  |                       |
             Compact FNO          Pretrained Poseidon-T
            Random weights         Full fine-tuning
                  |                       |
                  +-----------+-----------+
                              |
                    Predict τ = 0.8 fm/c
                              |
                    Compare with MUSIC at
                         τ = 0.8 fm/c
                              |
             Accuracy | Mask IoU | Training | Inference
```

MUSIC remains the simulation reference (not an independently verified experimental ground truth). The AI models approximate one fixed time transition, not the complete collision or the full MUSIC solver state.

## 2. Dataset and preprocessing

| Property | Configuration |
|---|---|
| Collision system | ²⁰Ne + ²⁰Ne (neon–neon) |
| Collision energy | √sNN = 5.36 TeV |
| Simulation framework | IP-Glasma + JIMWLK + MUSIC + UrQMD |
| Centrality archive | C90–100 (peripheral collisions) |
| Public data | [Zenodo record 15750450](https://zenodo.org/records/15750450) |
| Archive | [`C90-100.tar.gz`](https://zenodo.org/records/15750450/files/C90-100.tar.gz?download=1) |
| Hydrodynamic file per event | `evolution_all_xyeta.dat` |
| Initial / target proper time | 0.4 / 0.8 fm/c |
| Prediction lead time | 0.4 fm/c |
| Original nominal transverse grid | 150 × 150; 0.2 fm spacing |
| Model grid | Fixed central crop, 128 × 128 |
| Total selected events | 256 |

Each `hydro_results_*` folder represents one distinct simulated collision event. Each binary row describes a recorded grid cell at a particular proper time. The pilot converts the sparse numerical snapshots into dense tensors; missing cells are zero-filled in normalized space and distinguished by a validity mask. Missing cells are not assumed to be physical zero-valued measurements.

### Model input and output

Both networks receive seven spatial channels at 0.4 fm/c and predict seven channels at 0.8 fm/c:

| Channel | Quantity |
|---:|---|
| 1 | Energy density |
| 2 | Pressure |
| 3 | Temperature |
| 4 | Transverse flow X |
| 5 | Transverse flow Y |
| 6 | Stored longitudinal flow |
| 7 | Recorded-cell validity mask (output is a logit) |

Temperature is reported in MeV; other field errors are reported in stored simulation units. The full viscous hydrodynamic state, including additional stress variables, is not supplied to the networks. Validity masks represent recorded support, not a directly validated QGP phase boundary.

### Event-level split

| Split | Events | Purpose |
|---|---:|---|
| Training | 186 | Update model weights |
| Validation | 30 | Select best checkpoint by validation loss |
| Fresh test | 30 | Independent accuracy benchmark |
| Reserved original test | 10 | Additional independent benchmark |
| **Total** | **256** | |

The run used a newly reconstructed deterministic 256-event split (seed 42), preserving the original ten pilot test IDs. This is not asserted to be identical to the earlier enhanced Poseidon-only run. All 256 event IDs are unique; splits do not overlap. Both models use exactly the same event split and training-only normalization statistics, computed over recorded cells from the training input and target snapshots. The fresh test set contains 2,680 recorded target cells; the reserved test set contains 810.

Files: [event manifest](results/event_manifest.csv) · [normalization and split](results/normalization_and_split.npz) · [run manifest](results/run_manifest.json).

## 3. Model architecture and training setup

| Setting | Compact FNO | Fine-tuned Poseidon-T |
|---|---|---|
| Initialization | Random | Official pretrained checkpoint |
| Architecture | Spectral neural operator | Scalable Operator Transformer (scOT / SwinV2) |
| Input / output channels | 7 / 7 | 7 / 7 (adapted from 4 / 4) |
| Model parameters (real scalars) | 4,201,351 | 20,779,880 |
| Fourier layers | 4 | Not applicable |
| Fourier modes | 16 × 16 | Not applicable |
| FNO hidden width / padding | 32 / 8 cells | Not applicable |
| Training methodology | Train from scratch | Full fine-tuning, no LoRA |
| Epochs completed | 10 | 10 |
| Batch size | 1 | 1 |
| Optimizer | AdamW | AdamW |
| Learning rate | 0.0003 | 0.0003 |
| Precision | FP32 | FP32 |
| Seed | 42 | 42 |
| GPU | NVIDIA Tesla T4 | NVIDIA Tesla T4 |
| Software | PyTorch 2.14.1+cu130 | PyTorch 2.14.1+cu130; Transformers 5.24.1 |

The FNO counts both real and imaginary components of complex Fourier weights as real scalar parameters. Its architecture is an independently implemented compact baseline inspired by the published FNO methodology; it is **not** an exact replication of the published heavy-ion FNO study.

Poseidon-T uses the original scOT implementation at commit [`b8fa28f`](https://github.com/camlab-ethz/poseidon/tree/b8fa28f59bd7f7673323f28d11a12c6f3a215c61) and the [official pretrained revision](https://huggingface.co/camlab-ethz/Poseidon-T/tree/ec976ed5d25883ec9db4e486ebbeeefa9e08303b). Its input/output layers are adapted to seven channels; compatible pretrained parameters are retained and all parameters are updated. The original scOT code requires narrow compatibility patches for the newer Transformers runtime used here.

### Shared training objective

```math
\mathcal L = \mathcal L_{\mathrm{masked\ field\ MSE}} + 0.2\,\mathcal L_{\mathrm{weighted\ mask\ BCE}}
```

Field MSE is calculated only on MUSIC-recorded target cells in normalized space. Weighted binary cross-entropy learns the target validity mask independently; its positive-class weight is 171.3071, determined from training occupancy. The target mask is not given to either model as input. Checkpoints are selected using validation loss, never test accuracy.

The persistence baseline keeps the initial physical fields and mask unchanged; previously missing field values use the training-mean fallback under the normalized representation.

## 4. Training and validation curves

![Training and validation objective over ten epochs](results/learning_curves.png)

| Metric | FNO | Poseidon-T |
|---|---:|---:|
| Initial validation loss | 1.033424 | 1.063968 |
| Best validation loss | **0.166686** | 0.172116 |
| Best checkpoint epoch | 8 | 10 |
| Final training loss | 0.157699 | 0.161211 |
| Final validation loss | 0.167276 | 0.172116 |

The best FNO checkpoint occurs at epoch 8; Poseidon-T's best checkpoint occurs at epoch 10, the last epoch. Longer fine-tuning is worth investigating, but this does not establish that additional epochs will improve test accuracy. Loss is a composite normalized objective, not a temperature error in MeV.

<details>
<summary>Complete epoch-by-epoch training log</summary>

| Epoch | FNO train loss | FNO validation loss | Poseidon train loss | Poseidon validation loss |
|---:|---:|---:|---:|---:|
| 1 | 0.582116 | 0.221332 | 0.394260 | 0.203469 |
| 2 | 0.188289 | 0.179532 | 0.185500 | 0.182980 |
| 3 | 0.168453 | 0.173486 | 0.175462 | 0.183881 |
| 4 | 0.164348 | 0.171026 | 0.171819 | 0.180050 |
| 5 | 0.161987 | 0.169096 | 0.168047 | 0.175796 |
| 6 | 0.160410 | 0.169297 | 0.166902 | 0.177222 |
| 7 | 0.159628 | 0.167461 | 0.164310 | 0.173256 |
| 8 | 0.158404 | 0.166686 | 0.162472 | 0.180767 |
| 9 | 0.157663 | 0.176710 | 0.162107 | 0.173222 |
| 10 | 0.157699 | 0.167276 | 0.161211 | 0.172116 |

</details>

Raw histories: [FNO CSV](results/fno_loss_history.csv) · [Poseidon-T CSV](results/poseidon_pretrained_loss_history.csv) · [FNO training JSON](results/fno_training.json) · [Poseidon-T training JSON](results/poseidon_pretrained_training.json).

## 5. Quantitative benchmark

### 5.1 Fresh test set: 30 unseen collision events

Field RMSE and MAE are calculated on the same MUSIC-recorded target support for every method, then averaged over collision events (each event receives equal weight). Lower errors and higher mask IoU are desirable.

| Metric | Persistence | FNO | Poseidon-T | Best |
|---|---:|---:|---:|---|
| Temperature RMSE (MeV) | 25.3736 | **3.2165** | 3.5280 | FNO |
| Temperature MAE (MeV) | 20.1047 | **2.5822** | 2.8400 | FNO |
| Energy density RMSE | 0.95803 | **0.06005** | 0.07198 | FNO |
| Pressure RMSE | 0.19009 | **0.01133** | 0.01170 | FNO |
| Flow X RMSE | 0.31108 | **0.09460** | 0.10476 | FNO |
| Flow Y RMSE | 0.31813 | 0.10680 | **0.10626** | Poseidon-T |
| Stored longitudinal flow RMSE | 0.11662 | **0.07815** | 0.07924 | FNO |
| Mask IoU | **66.19%** | 57.46% | 60.19% | Persistence |
| Mask precision | **73.68%** | 57.46% | 60.22% | Persistence |
| Mask recall | 89.74% | **100.00%** | 99.97% | FNO |

FNO reduces temperature RMSE by **8.83% relative to Poseidon-T** and **87.32% relative to persistence**. Poseidon-T's mask IoU is 2.73 percentage points higher than FNO's. Both learned masks have lower IoU than persistence, despite nearly perfect recall, indicating overprediction of recorded support.

<details>
<summary>Mean event-wise MAE for all six physical fields</summary>

| Field | Persistence | FNO | Poseidon-T |
|---|---:|---:|---:|
| Energy density | 0.63738 | 0.04638 | 0.05488 |
| Pressure | 0.11741 | 0.00885 | 0.00891 |
| Temperature (MeV) | 20.1047 | 2.5822 | 2.8400 |
| Flow X | 0.24385 | 0.07447 | 0.08337 |
| Flow Y | 0.24746 | 0.08456 | 0.08434 |
| Stored longitudinal flow | 0.09095 | 0.06174 | 0.06236 |

</details>

When weighting every recorded cell equally instead of weighting each collision equally, pooled fresh-test temperature RMSE is 25.7214 MeV (persistence), 3.5199 MeV (FNO) and 3.7040 MeV (Poseidon-T). The FNO advantage is therefore also observed under this alternative aggregation.

### 5.2 Temperature benchmark across splits

| Evaluation split | Events | Persistence RMSE (MeV) | FNO RMSE (MeV) | Poseidon-T RMSE (MeV) |
|---|---:|---:|---:|---:|
| Validation | 30 | 26.8245 | **3.6203** | 3.9256 |
| Fresh test | 30 | 25.3736 | **3.2165** | 3.5280 |
| Reserved original test | 10 | 27.4742 | **3.2715** | 3.4989 |

These are mean event-wise RMSEs, not pooled errors. Validation was used for checkpoint selection; the two test splits are separately reported. FNO achieves lower mean temperature RMSE on both held-out test sets.

### 5.3 Paired collision-event comparison

![Paired temperature RMSE for FNO and Poseidon-T](results/paired_temperature_rmse.png)

| Statistic (fresh test) | Result |
|---|---:|
| FNO lower temperature RMSE | 22 / 30 events (73.33%) |
| Poseidon-T lower temperature RMSE | 8 / 30 events (26.67%) |
| Mean paired difference, Poseidon minus FNO | +0.31147 MeV |
| Paired event bootstrap 95% interval | [+0.04754, +0.64852] MeV |

The diagonal represents equal prediction error. Points below it favour Poseidon-T; points above it favour FNO. The interval is a descriptive paired bootstrap over the 30 test collisions for this trained model pair; it does not account for the uncertainty of retraining with different random seeds.

Source files: [aggregate metrics](results/aggregate_metrics.csv) · [per-event metrics](results/per_event_metrics.csv) · [fresh-test field comparison](results/fresh_test_field_comparison.csv) · [paired summary](results/paired_temperature_summary.json).

## 6. Hydrodynamic field predictions — example collision

The plots use the first predetermined fresh-test event, `hydro_results_1874`. In this event, Poseidon-T performs better on temperature, even though FNO performs better across the full test set.

### 6.1 Temperature prediction at 0.8 fm/c

![MUSIC, FNO and Poseidon-T temperature fields and absolute errors](results/temperature_comparison.png)

| Metric on all 64 MUSIC-recorded target cells | Persistence | FNO | Poseidon-T |
|---|---:|---:|---:|
| Temperature RMSE (MeV) | 20.2126 | 4.2837 | **3.1973** |
| Temperature MAE (MeV) | 18.3398 | 3.5879 | **2.3927** |
| Validity mask IoU | **68.09%** | 50.39% | 55.17% |
| Predicted/retained valid cells | 94 | 127 | 116 |

The target has 64 recorded cells. The left panel is MUSIC at 0.4 fm/c, followed by the MUSIC target, FNO and Poseidon-T predictions at 0.8 fm/c, and their absolute errors. Field plots apply the reference support **after** inference for a like-for-like comparison; their shared outline is not evidence of independent mask accuracy.

### 6.2 All six hydrodynamic fields

![Six physical fields: MUSIC input/target, FNO, Poseidon-T and errors](results/all_hydrodynamic_fields.png)

[View full-resolution hydrodynamic figure](results/all_hydrodynamic_fields.png).

Rows cover energy density, pressure, temperature, both transverse-flow components and stored longitudinal flow. Each row uses common reference/prediction color limits and a shared error scale across the two models.

### 6.3 Independent spatial mask prediction

![Full-grid MUSIC, FNO and Poseidon-T validity masks](results/mask_comparison.png)

This figure displays the predicted masks independently on the full 128 × 128 grid. It makes extra predicted cells and missed recorded cells visible without applying MUSIC's target mask to the model output.

### 6.4 Numerical prediction values

The [cell-level predictions CSV](results/cell_level_predictions.csv) provides the recorded MUSIC field values, predicted FNO and Poseidon-T values, crop coordinates and all three masks. Filter `music_target_valid == True` for comparable reference cells. Missing MUSIC values are blank, not physical zeros.

Example values for event `hydro_results_1874` (MeV):

| X index | Y index | MUSIC | FNO | Poseidon-T |
|---:|---:|---:|---:|---:|
| 64 | 62 | 145.9318 | 152.5494 | 149.9015 |
| 65 | 62 | 147.5256 | 152.3590 | 149.3933 |
| 63 | 63 | 153.0861 | 157.1995 | 153.1259 |
| 65 | 63 | 152.7622 | 157.0178 | 152.8447 |

## 7. HPC and numerical inference performance

Both networks were trained on a single Tesla T4 GPU with the same 186 training events, batch size, 10-epoch schedule, precision and objective. Timings are measured values from the completed run.

| Metric | FNO | Poseidon-T | Comparison |
|---|---:|---:|---|
| Real scalar parameters | 4,201,351 | 20,779,880 | Poseidon-T has 4.95× more |
| Training time (10 epochs) | **26.64 s** | 488.49 s | FNO 18.34× faster |
| Validation time (total) | **1.13 s** | 20.10 s | FNO faster |
| Peak allocated GPU memory | **0.101 GiB** | 0.473 GiB | FNO lower |
| Median model forward latency | **2.411 ms** | 57.325 ms | FNO 23.78× faster |
| Mean model forward latency | **2.475 ms** | 61.678 ms | FNO faster |
| P95 model forward latency | **2.705 ms** | 89.780 ms | FNO faster |

![Median model-only inference latency measured on the same Tesla T4](results/inference_latency.png)

**Timing protocol:** batch size 1, FP32, 10 warm-up passes and 30 timed passes, with CUDA synchronization before and after every timed forward pass. Latency excludes data acquisition, preprocessing, host-to-device transfer and model loading. Training time includes training steps only; validation and checkpoint I/O are not included. Peak memory is PyTorch's allocated GPU memory, not total GPU occupancy.

This is a **model-to-model** throughput/latency comparison, not a measured speedup over MUSIC. Poseidon's original foundation-model pretraining cost is not included. Both models were trained for the same number of epochs, not equal wall-clock time or individually optimized hyperparameter budgets.

Sources: [training cost CSV](results/training_cost.csv) · [inference latency CSV](results/inference_latency.csv).

## 8. Conclusions and limitations

- Under this matched 10-epoch pilot protocol, FNO is the strongest measured baseline for field prediction and model-only computing efficiency. It achieves better mean event-wise RMSE for five of six fields on the fresh test set.
- The fine-tuned pretrained Poseidon-T remains competitive in temperature prediction and improves upon FNO's validity-mask IoU. It also performs better on eight of 30 fresh test collisions.
- Both models substantially improve field prediction over persistence. However, persistence is a stronger validity-mask baseline than either network on this dataset.
- The result neither demonstrates that pretraining provides no benefit nor isolates the effect of pretraining. The optional randomly initialized scOT control was not executed in this run.
- The study uses one peripheral centrality archive, one seed, a single 0.4 → 0.8 fm/c transition and an incomplete stored hydrodynamic state. No multi-time-rollout stability, conservation-law validity, experimental-observable agreement, cross-system generalization or full solver speedup has been demonstrated.
- The next controlled comparison should use multiple seeds and identical test splits, while avoiding test-driven hyperparameter tuning or selecting favourable individual events as headline evidence.

## 9. Next experiments

1. Compare pretrained and randomly initialized scOT with identical architectures and training data to isolate the value of pretraining.
2. Use validation-only tuning of model-specific learning rates and training duration, including the longer Poseidon-T fine-tuning schedule.
3. Evaluate training-data efficiency across 16, 32, 64, 128 and 186 training events, preserving test splits.
4. Extend to additional proper times and centrality bins, using independent event-group splits.
5. Incorporate physically justified equation-of-state and conservation checks with a complete hydrodynamic state where available.
6. Benchmark end-to-end MUSIC and AI workflows with known hardware, matched simulation conditions and training-cost amortization; use HPC for larger datasets, multi-seed runs and scaling studies.

## 10. Reproducibility and exported artifacts

The experiment was run using the companion `Experiment_02_FNO_vs_PoseidonT.ipynb` Google Colab notebook. The notebook is distributed separately. To reproduce the run, use a T4 GPU, `EPOCHS = 10`, `MAX_EVENTS = 256`, `SEED = 42`, `BATCH_SIZE = 1`, `RUN_SCRATCH_SCOT = False`, and the matching split and repository/model revisions above. Training and inference are executed in Colab; this GitHub README displays archived outputs statically.

The accompanying `results/` folder includes every file from the supplied Colab results ZIP, unchanged. It does not contain model weights or optimizer checkpoints. To rerun training or serve a trained model, obtain the original notebook and preserve the best model checkpoints separately.

| Artifact | Description |
|---|---|
| [Run manifest](results/run_manifest.json) | Settings, split provenance, data fingerprint and run identity |
| [Event manifest](results/event_manifest.csv) | Complete collision IDs and split memberships |
| [Normalization and split NPZ](results/normalization_and_split.npz) | Training statistics and event indices |
| [Adapted model config](results/adapted_config.json) | Seven-channel Poseidon architecture |
| [Hugging Face revision](results/hf_revision.json) · [Poseidon runtime](results/poseidon_runtime.json) | Checkpoint revision and legacy implementation runtime |
| [Aggregate metrics](results/aggregate_metrics.csv) | All splits, all fields, event-mean and pooled errors |
| [Per-event metrics](results/per_event_metrics.csv) | Individual collision metrics |
| [Fresh test comparison](results/fresh_test_field_comparison.csv) | Field-wise MAE and RMSE |
| [Paired summary](results/paired_temperature_summary.json) | Paired temperature analysis |
| [Cell-level predictions](results/cell_level_predictions.csv) | Numerical values and masks |
| [Training cost](results/training_cost.csv) · [Inference latency](results/inference_latency.csv) | Compute measurements |
| [FNO loss history](results/fno_loss_history.csv) · [Poseidon-T loss history](results/poseidon_pretrained_loss_history.csv) | Epoch-level training logs |
| [FNO training metadata](results/fno_training.json) · [Poseidon training metadata](results/poseidon_pretrained_training.json) | Full training history and timing |
| [Training curves](results/learning_curves.png) · [Benchmark](results/fresh_test_benchmark.png) · [Paired events](results/paired_temperature_rmse.png) | Benchmark plots |
| [Temperature](results/temperature_comparison.png) · [All fields](results/all_hydrodynamic_fields.png) · [Masks](results/mask_comparison.png) · [Latency](results/inference_latency.png) | Scientific figures |

## 11. References

1. Herde, M. et al. *Poseidon: Efficient Foundation Models for PDEs*. NeurIPS 2024. [Paper](https://arxiv.org/abs/2405.19101) · [Official code](https://github.com/camlab-ethz/poseidon) · [Poseidon-T model](https://huggingface.co/camlab-ethz/Poseidon-T).
2. Stewart, D. and Putschke, J. *Fast prediction of the hydrodynamic QGP evolution in ultrarelativistic heavy-ion collisions using Fourier neural operators*. Physical Review C 113, 014904 (2026). [Preprint](https://arxiv.org/abs/2507.23598) · [Journal article](https://doi.org/10.1103/PhysRevC.113.014904).
3. *Event-by-event hydrodynamic evolution for 20Ne+20Ne @ 5.36 TeV from IP-Glasma + JIMWLK + MUSIC + UrQMD framework*. [Public simulation dataset](https://zenodo.org/records/15750450).
4. *MUSIC hydrodynamics documentation*. [Governing hydrodynamic equations](https://webhome.phy.duke.edu/~jp401/music_manual/hydro.html).

**Research and licensing notice:** This is an independent research prototype, not an official CERN, ALICE or NSM project. Poseidon-T's published checkpoint carries a CC BY-NC 4.0 license; review the model, data and code licenses before any commercial deployment.
