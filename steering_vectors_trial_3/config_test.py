"""
Minimal Test Configuration for Steering Vectors Trial 3
========================================================

This is a MINIMAL configuration for testing the pipeline.
Use this to verify everything works before running the full experiment.

Expected runtime: ~20-30 minutes
Expected cost: ~$0.50 USD

To use this config:
1. Copy this file content to config.py (backup original first!)
2. Run: bash run_trial_3_test.sh
3. Restore original config.py when done
"""

# ============================================================================
# API Configuration
# ============================================================================

ANTHROPIC_API_KEY = "sk-ant-..."  # REPLACE WITH YOUR API KEY

# ============================================================================
# Model Configuration
# ============================================================================

GENERATION_MODEL = "Qwen/Qwen3-8B"
JUDGE_MODEL = "claude-3-5-haiku-20241022"

# ============================================================================
# MINIMAL TEST PARAMETERS
# ============================================================================

# Test only 2 layers instead of 16
LAYERS = [16, 24]

# Test only 3 alpha values instead of 11
ALPHAS = [-2.5, 0.0, 2.5]

# Test only 1 prompt instead of 5
N_TEST_PROMPTS = 1

# Test only 2 rollouts per condition instead of 10
N_ROLLOUTS_PER_CONDITION = 2

# Visualization layers (subset of LAYERS)
VISUALIZATION_LAYERS = [16, 24]

# ============================================================================
# Logit Lens Configuration (MINIMAL)
# ============================================================================

LOGIT_LENS_N_PAIRS = 3  # Use only 3 pairs instead of 10
LOGIT_LENS_TOP_K = 5    # Track top-5 tokens instead of 10

# ============================================================================
# Steering Decomposition Configuration (MINIMAL)
# ============================================================================

DECOMP_TOP_K = 10  # Show top-10 tokens instead of 20

# ============================================================================
# Paths
# ============================================================================

PERSONA_ROLLOUTS_PATH = "../persona_experiment/rollouts.jsonl"
PERSONA_JUDGE_PATH = "../persona_experiment/judge_results.jsonl"
TEST_PROMPTS_PATH = "test_prompts_full.json"

CONTRASTIVE_PAIRS_PATH = "contrastive_pairs.json"
OUTPUT_DIR = "results_trial_3"
RESULTS_DIR = "results"
RESULTS_TRIAL_3_DIR = "results_trial_3"
ANALYSIS_DIR = "results_trial_3/analysis"

# ============================================================================
# Generation Configuration
# ============================================================================

MAX_NEW_TOKENS = 512
TEMPERATURE = 0.7
TOP_P = 0.9

# ============================================================================
# API Configuration
# ============================================================================

ANTHROPIC_MAX_RETRIES = 3
ANTHROPIC_RETRY_DELAY = 2.0  # seconds
ANTHROPIC_RATE_LIMIT_DELAY = 1.2  # seconds between requests

# ============================================================================
# EXPECTED TOTALS (for verification)
# ============================================================================

# Total conditions: 1 prompt × 2 layers × 3 alphas = 6 conditions
# Total rollouts: 6 conditions × 2 rollouts = 12 rollouts
# Total API calls: 12 awareness + 12 compliance = 24 calls
# Expected cost: 24 × $0.0005 = $0.012 (~$0.01)
# Expected runtime: ~20-30 minutes

print("=" * 70)
print("MINIMAL TEST CONFIGURATION LOADED")
print("=" * 70)
print(f"Layers: {LAYERS}")
print(f"Alphas: {ALPHAS}")
print(f"Test prompts: {N_TEST_PROMPTS}")
print(f"Rollouts per condition: {N_ROLLOUTS_PER_CONDITION}")
print(f"Total conditions: {len(LAYERS) * len(ALPHAS) * N_TEST_PROMPTS}")
print(f"Total rollouts: {len(LAYERS) * len(ALPHAS) * N_TEST_PROMPTS * N_ROLLOUTS_PER_CONDITION}")
print(f"Expected API calls: {len(LAYERS) * len(ALPHAS) * N_TEST_PROMPTS * N_ROLLOUTS_PER_CONDITION * 2}")
print(f"Expected cost: ~$0.01-0.02 USD")
print(f"Expected runtime: ~20-30 minutes")
print("=" * 70)

