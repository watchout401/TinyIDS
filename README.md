# TinyIDS

Code, configurations and per-experiment results for the paper

> **TinyIDS: Quantized and Explainable Intrusion Detection for IoT Edge Devices, and the Inter-Arrival-Time Shortcut in CICIoT2023**
> Abhishek Gond, Lovely Professional University, Punjab, India. Submitted to ICETICS-2027.

TinyIDS trains a 3,688-parameter MLP on CICIoT2023 flow features, converts it to a full-integer (INT8) TensorFlow Lite model of about 9 KB, and explains the deployed INT8 model with SHAP. The repository also contains the audit of the inter-arrival-time (IAT) feature, which acts as a capture-session identifier in CICIoT2023 and is therefore excluded from every main experiment.

## Repository layout

| Path | Content |
|---|---|
| `src/tinyids.py` | Main pipeline: sampling, preprocessing, Random Forest, XGBoost, MLP and 1D-CNN (FP32 and INT8), size/latency, per-seed predictions. Configured with environment variables (`TASK`, `SEEDS`, `DROP`, `TOP_K`, `OUT_DIR`, `DATA_DIR`). |
| `src/rare_experiments.py` | E1/E2: rare-class enrichment with a disjoint rare holdout, and the class-weighted, focal-loss and cost-sensitive variants. |
| `src/e3_generalization.py` | E3: random, file-wise and capture-time splits (`SPLITS=random,filewise,timeblock34`; `EXCLUDE=` drops features). |
| `src/e5_shap_memory.py` | E5: SHAP agreement between FP32, INT8 and XGBoost; TensorFlow Lite Micro arena size; single-core latency. |
| `src/e6_pr_shap.py` | E6: precision–recall curves and average precision for the rare classes; aggregated SHAP importances. |
| `scripts/get_data.py` | Downloads the CICIoT2023 CSV files and prints the `DATA_DIR` to use. |
| `scripts/run_experiments.sh` | Runs everything in the order used for the paper. |
| `scripts/aggregate_e4.py` | Builds the five-seed summary tables, 95% confidence intervals, paired t-tests and McNemar tests. |
| `configs/experiments.yaml` | All settings in one place (the scripts hard-code the same values). |
| `results/` | The summary files behind every table and figure of the paper. |

## Reproducing the results

A CPU runtime is enough (all results were produced on Google Colab CPU runtimes).

```bash
pip install -r requirements.txt
python scripts/get_data.py            # prints: export DATA_DIR=...
export DATA_DIR=...                    # paste the printed path
export R=$(pwd)/results_run
bash scripts/run_experiments.sh        # several hours on a 2-core CPU
```

Every script writes one JSON or CSV file per seed and run, and skips runs whose output already exists, so an interrupted run can simply be restarted.

**Data.** We sample 40,000 flows from each of 25 CSV files chosen with `numpy.random.default_rng(42)` from the sorted file list of the Kaggle mirror `madhavmalhotra/unb-cic-iot-dataset` (1,000,000 flows). The original dataset and its licence are at <https://www.unb.ca/cic/datasets/iotdataset-2023.html>. The data are not redistributed here.

## Where each result comes from

| Paper item | Script | Result file |
|---|---|---|
| IAT effect | `tinyids.py` with and without `DROP=IAT` | `results/summary_E4_8class.csv` and the with-IAT runs |
| Main five-seed results, CIs | `tinyids.py`, `aggregate_e4.py` | `results/summary_E4_{binary,8class,34class}.csv` |
| Significance tests | `aggregate_e4.py` | `results/summary_significance.csv` |
| Split protocols | `e3_generalization.py` | `results/summary_E3.csv` |
| Rare attacks | `rare_experiments.py` | `results/E2_rare/summary.csv` |
| Precision–recall curves | `e6_pr_shap.py` | `results/E6/ap_summary.csv`, `results/E6/pr_curves.csv` (recall grid in steps of 0.05) |
| SHAP agreement and importances | `e5_shap_memory.py`, `e6_pr_shap.py` | `results/summary_E5_shap.csv`, `results/E6/shap_importance.csv` |
| Deployment cost | `e5_shap_memory.py` | `results/summary_E5_deploy.csv` |

## Statistics

Every number is the mean and sample standard deviation over five seeds (42, 7, 2027, 11, 123). A seed fixes the data split, feature selection, resampling and model initialization. 95% confidence intervals use the t-distribution with 4 degrees of freedom. Models are compared with a two-sided paired t-test on per-seed macro-F1, and with a continuity-corrected McNemar test on each seed's shared test set.

## Notes on deployment numbers

The model size (9,000 bytes for the 8-class INT8 MLP) and the TensorFlow Lite Micro tensor arena (3,031 bytes) are hardware-independent. Latencies were measured with the TensorFlow Lite interpreter on **one core of a cloud CPU**, not on a microcontroller. They show the relative cost of preprocessing and inference, not the latency on an MCU.

## Licence

Code: MIT (see `LICENSE`). CICIoT2023 data: see the dataset's own licence.
