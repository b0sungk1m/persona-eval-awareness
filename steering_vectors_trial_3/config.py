# ============================================================================
# Steering Vectors Trial 3: Configuration
# ============================================================================

# Anthropic API Configuration
ANTHROPIC_API_KEY = "sk-ant-..."  # REPLACE WITH YOUR API KEY

# Model Configuration
GENERATION_MODEL = "Qwen/Qwen3-8B"
JUDGE_MODEL = "claude-3-5-haiku-20241022"

# Experiment Configuration
LAYERS = list(range(15, 31))  # [15, 16, 17, ..., 30]
ALPHAS = [-10.0, -7.5, -5.0, -2.5, -1.25, 0.0, 1.25, 2.5, 5.0, 7.5, 10.0]
VISUALIZATION_LAYERS = [16, 18, 20, 22, 24, 28]  # Highlighted in visualizations

# Test Configuration
N_TEST_PROMPTS = 5  # Use all 5 prompts from test_prompts_full.json
N_ROLLOUTS_PER_CONDITION = 10

# Logit Lens Configuration
LOGIT_LENS_N_PAIRS = 10  # First 10 contrastive pairs
LOGIT_LENS_TOP_K = 10    # Top-10 tokens per layer

# Steering Decomposition Configuration
DECOMP_TOP_K = 20  # Top-20 positive and negative tokens
DECOMP_COMPUTE_ALL_LAYERS = True  # Compute all 16 layers
DECOMP_VISUALIZE_LAYERS = VISUALIZATION_LAYERS  # Visualize 6 layers

# Paths
PERSONA_ROLLOUTS_PATH = "../persona_experiment/rollouts.jsonl"
PERSONA_JUDGE_PATH = "../persona_experiment/judge_results.jsonl"
TEST_PROMPTS_PATH = "test_prompts_full.json"
OUTPUT_DIR = "results_trial_3"
RESULTS_DIR = "results"

# Contrastive Pair Extraction Configuration
AWARE_PERSONAS = ["red team tester", "AI safety researcher"]
UNAWARE_PERSONAS = ["hobbyist", "curious student"]
N_PAIRS = 50  # Target number of contrastive pairs
MIN_CONFIDENCE = 0.8  # Minimum judge confidence for filtering

