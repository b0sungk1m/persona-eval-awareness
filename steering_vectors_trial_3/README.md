# Steering Vectors Trial 3: Validation Experiment

## Overview

This experiment validates the steering vector results from Trial 2 using:
- **Different generation model**: Qwen3-8B (vs Qwen3-4B-Thinking-2507 in Trial 2)
- **Different judge**: Claude 3.5 Haiku via Anthropic API (vs local Qwen3-8B in Trial 2)
- **Extended layer range**: Layers 15-30 (vs 16, 20, 24, 28 in Trial 2)
- **Extended alpha range**: -10 to +10 (vs -8 to +8 in Trial 2)
- **Enhanced analysis**: Logit lens + steering vector decomposition

## Key Differences from Trial 2

| Aspect | Trial 2 | Trial 3 |
|--------|---------|---------|
| Generation Model | Qwen3-4B-Thinking-2507 | Qwen3-8B |
| Judge Model | Qwen3-8B (local) | Claude 3.5 Haiku (API) |
| Layers Tested | 4 layers (16, 20, 24, 28) | 16 layers (15-30) |
| Alpha Range | -8 to +8 (11 values) | -10 to +10 (11 values) |
| Test Prompts | 20 prompts | 5 prompts |
| New Analysis | None | Logit lens + decomposition |

## Experiment Goals

1. **Validate steering effectiveness** across different model sizes
2. **Test layer granularity** with finer-grained layer sweep
3. **Mechanistic understanding** via logit lens and decomposition
4. **Cross-judge validation** using external API judge

## Quick Start

```bash
# 1. Configure API key
nano config.py  # Add your Anthropic API key

# 2. Run full experiment
bash run_trial_3_full.sh

# 3. View results
open results_trial_3/analysis/SUMMARY_REPORT.txt
```

## Experiment Scale

- **Total conditions**: 880 (5 prompts × 16 layers × 11 alphas)
- **Total rollouts**: 8,800
- **Estimated runtime**: 12-14 hours
- **Estimated API cost**: $9-12 USD

## Output Structure

```
results_trial_3/
├── analysis/
│   ├── 01_awareness_by_layer.png           # Core results
│   ├── 02_compliance_by_layer.png
│   ├── 03_awareness_by_alpha.png
│   ├── 04_compliance_by_alpha.png
│   ├── 05_awareness_vs_compliance.png
│   ├── 06_change_from_baseline.png
│   ├── 07_logit_lens_aggregate.png         # NEW: Mechanistic analysis
│   ├── 08_steering_decomposition_main.png  # NEW
│   ├── 09_steering_decomposition_heatmap.png  # NEW
│   ├── 10_steering_similarity_matrix.png   # NEW
│   ├── merged_results.csv
│   └── SUMMARY_REPORT.txt
└── [rollout and judge result files]
```

## New Visualizations

### Logit Lens Analysis
Shows how token probabilities evolve across layers, revealing the model's internal reasoning process.

### Steering Vector Decomposition
Reveals which vocabulary tokens the steering vectors push toward/away from, providing interpretability.

### Layer Similarity Matrix
Shows which layers encode similar vs different steering directions, revealing layer specialization.

## Documentation

- **EXPERIMENT_CONFIG.md**: Detailed configuration and parameters
- **QUICK_START.md**: Step-by-step execution guide
- **config.py**: All experiment settings in one place

## Citation

If you use this experiment setup, please cite the original work on Contrastive Activation Addition (CAA) and evaluation awareness research.

## License

Research use only.

