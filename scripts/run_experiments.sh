#!/bin/bash
# Re-runs every experiment of the paper on a CPU runtime (Google Colab or Linux).
# Usage:  export DATA_DIR=...   (from scripts/get_data.py)
#         export R=/path/to/results   (default: ./results_run)
#         bash scripts/run_experiments.sh
set -e
R=${R:-$(pwd)/results_run}; mkdir -p $R
export R
SEEDS="42 7 2027 11 123"

# E0: IAT shortcut (with IAT, 3 seeds) -- Table "Effect of the IAT feature"
for T in 8class; do
  TASK=$T SEEDS=42,7,2027 OUT_DIR=$R/IAT/${T}_with_iat CACHE=$R/ciciot_sample.parquet python src/tinyids.py
done

# E4: main results without IAT, 5 seeds x 3 granularities (one folder per task and seed)
for T in binary 8class 34class; do
  for S in $SEEDS; do
    TASK=$T SEEDS=$S DROP=IAT OUT_DIR=$R/E4/${T}_s$S CACHE=$R/ciciot_sample.parquet python src/tinyids.py
  done
done
python scripts/aggregate_e4.py $R/E4 42,7,2027,11,123

# Feature-count ablation (seed 42)
for K in 10 15 30; do
  TASK=8class SEEDS=42 TOP_K=$K DROP=IAT OUT_DIR=$R/abl_k$K CACHE=$R/ciciot_sample.parquet python src/tinyids.py
done

# E1/E2: rare-attack enrichment and training strategies
SAMPLE=$R/ciciot_sample.parquet OUT=$R/E2_rare python src/rare_experiments.py

# E3: random / file-wise / capture-time splits
OUT=$R/E3_generalization python src/e3_generalization.py
SPLITS=timeblock34 OUT=$R/E3_generalization python src/e3_generalization.py
SPLITS=timeblock34 EXCLUDE=Number,Weight,Variance TAG=_noNWV OUT=$R/E3_generalization python src/e3_generalization.py
SPLITS=random EXCLUDE=Number,Weight,Variance TAG=_noNWV OUT=$R/E3_generalization python src/e3_generalization.py

# E5: SHAP stability and deployment cost (uses the E4 8-class models)
SAMPLE=$R/ciciot_sample.parquet python src/e5_shap_memory.py

# E6: precision-recall curves for rare classes and aggregated SHAP importances
python src/e6_pr_shap.py
echo ALL_DONE
