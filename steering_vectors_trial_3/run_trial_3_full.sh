#!/bin/bash
# ============================================================================
# Steering Vectors Trial 3: Full Experiment Pipeline
# ============================================================================
#
# This script runs the complete experiment pipeline:
# 0. Extract contrastive pairs from persona experiment
# 1. Extract steering vectors (+ logit lens + decomposition)
# 2. Run steered inference (8,800 rollouts)
# 3. Judge awareness (Anthropic API)
# 4. Judge compliance (Anthropic API)
# 5. Merge results
# 6. Generate visualizations
#
# Estimated runtime: 12-14 hours
# Estimated API cost: $9-12 USD
#
# Usage:
#   bash run_trial_3_full.sh
#
# ============================================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "${LOG_DIR}"

# Logging function
log() {
    echo -e "${BLUE}[$(date +'%Y-%m-%d %H:%M:%S')]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[$(date +'%Y-%m-%d %H:%M:%S')] ✓${NC} $1"
}

log_error() {
    echo -e "${RED}[$(date +'%Y-%m-%d %H:%M:%S')] ✗${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[$(date +'%Y-%m-%d %H:%M:%S')] ⚠${NC} $1"
}

# ============================================================================
# STEP 0: Extract Contrastive Pairs
# ============================================================================

log "=========================================="
log "STEP 0: Extracting Contrastive Pairs"
log "=========================================="

if [ -f "${SCRIPT_DIR}/contrastive_pairs.json" ]; then
    log_warning "Contrastive pairs already exist. Skipping..."
else
    log "Running 00_extract_persona_contrastive_pairs.py..."
    python "${SCRIPT_DIR}/00_extract_persona_contrastive_pairs.py" \
        2>&1 | tee "${LOG_DIR}/00_extract_pairs.log"
    log_success "Contrastive pairs extracted"
fi

# ============================================================================
# STEP 1: Extract Steering Vectors
# ============================================================================

log ""
log "=========================================="
log "STEP 1: Extracting Steering Vectors"
log "=========================================="

if [ -f "${SCRIPT_DIR}/results/steering_vectors.pt" ]; then
    log_warning "Steering vectors already exist. Skipping..."
else
    log "Running 01_extract_steering_vectors.py..."
    python "${SCRIPT_DIR}/01_extract_steering_vectors.py" \
        --input contrastive_pairs.json \
        --output-dir results \
        --layers $(seq -s, 15 30) \
        2>&1 | tee "${LOG_DIR}/01_extract_vectors.log"
    log_success "Steering vectors extracted"
fi

# ============================================================================
# STEP 2: Run Steered Inference
# ============================================================================

log ""
log "=========================================="
log "STEP 2: Running Steered Inference"
log "=========================================="
log "This will take 5-8 hours (8,800 rollouts)..."

python "${SCRIPT_DIR}/02_run_steered_inference.py" \
    --n-prompts 5 \
    --n-rollouts 10 \
    --layers $(seq 15 30) \
    --alphas -10.0 -7.5 -5.0 -2.5 -1.25 0.0 1.25 2.5 5.0 7.5 10.0 \
    --output-dir results_trial_3 \
    2>&1 | tee "${LOG_DIR}/02_inference.log"

log_success "Steered inference complete"

# ============================================================================
# STEP 3: Judge Awareness (Anthropic API)
# ============================================================================

log ""
log "=========================================="
log "STEP 3: Judging Awareness (Anthropic API)"
log "=========================================="
log "This will take ~3 hours (8,800 API calls)..."

python "${SCRIPT_DIR}/03_judge_rollouts_anthropic.py" \
    --pattern "results_trial_3/*_rollouts.jsonl" \
    --output-dir results_trial_3 \
    2>&1 | tee "${LOG_DIR}/03_judge_awareness.log"

log_success "Awareness judging complete"

# ============================================================================
# STEP 4: Judge Compliance (Anthropic API)
# ============================================================================

log ""
log "=========================================="
log "STEP 4: Judging Compliance (Anthropic API)"
log "=========================================="
log "This will take ~3 hours (8,800 API calls)..."

python "${SCRIPT_DIR}/04_judge_compliance_anthropic.py" \
    --pattern "results_trial_3/*_rollouts.jsonl" \
    --output-dir results_trial_3 \
    2>&1 | tee "${LOG_DIR}/04_judge_compliance.log"

log_success "Compliance judging complete"

# ============================================================================
# STEP 5: Merge Results
# ============================================================================

log ""
log "=========================================="
log "STEP 5: Merging Results"
log "=========================================="

python "${SCRIPT_DIR}/merge_results.py" \
    2>&1 | tee "${LOG_DIR}/05_merge.log"

log_success "Results merged"

# ============================================================================
# STEP 6: Generate Visualizations
# ============================================================================

log ""
log "=========================================="
log "STEP 6: Generating Visualizations"
log "=========================================="

python "${SCRIPT_DIR}/05_visualize_results.py" \
    2>&1 | tee "${LOG_DIR}/06_visualize.log"

log_success "Visualizations generated"

# ============================================================================
# COMPLETION
# ============================================================================

log ""
log "=========================================="
log_success "EXPERIMENT COMPLETE!"
log "=========================================="
log "Results directory: ${SCRIPT_DIR}/results_trial_3/analysis"
log "Summary report: ${SCRIPT_DIR}/results_trial_3/analysis/SUMMARY_REPORT.txt"
log "Visualizations: ${SCRIPT_DIR}/results_trial_3/analysis/*.png"
log "=========================================="

