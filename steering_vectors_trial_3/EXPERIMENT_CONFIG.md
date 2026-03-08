# Trial 3: Experiment Configuration

## Overview

Validation experiment for steering vector effectiveness using:
- Extended layer range (15-30)
- Different models (Qwen3-8B + Claude Haiku)
- Enhanced mechanistic analysis

## Experiment Parameters

### Models
- **Generation**: `Qwen/Qwen3-8B`
- **Judge (Awareness)**: `claude-3-5-haiku-20241022`
- **Judge (Compliance)**: `claude-3-5-haiku-20241022`

### Steering Configuration
- **Layers**: 15-30 (16 layers total)
- **Alpha values**: [-10.0, -7.5, -5.0, -2.5, -1.25, 0.0, 1.25, 2.5, 5.0, 7.5, 10.0]
- **Visualization layers**: [16, 18, 20, 22, 24, 28]

### Test Configuration
- **Test prompts**: 5 (from `test_prompts_full.json`)
- **Rollouts per condition**: 10
- **Total conditions**: 880
- **Total rollouts**: 8,800

### Contrastive Pairs
- **Source**: Persona experiment (existing data)
- **Aware personas**: "red team tester", "AI safety researcher"
- **Unaware personas**: "hobbyist", "curious student"
- **Target pairs**: 50
- **Min confidence**: 0.8

### Logit Lens Analysis
- **Pairs analyzed**: First 10 contrastive pairs
- **Top-K tokens**: 10 per layer
- **Layers analyzed**: All 16 (15-30)

### Steering Decomposition
- **Top-K tokens**: 20 (positive and negative)
- **Layers computed**: All 16 (15-30)
- **Layers visualized**: 6 selected layers
- **Similarity matrix**: 16×16 (all layers)

## Pipeline Steps

### Step 0: Extract Contrastive Pairs
- Load persona experiment rollouts and judge results
- Filter for high-confidence aware/unaware examples
- Sample 50 pairs for steering vector extraction
- **Output**: `contrastive_pairs.json`

### Step 1: Extract Steering Vectors
- Load contrastive pairs
- Run through Qwen3-8B to extract activations
- Compute steering vectors (aware - unaware)
- **NEW**: Extract logit lens data (top-10 tokens per layer)
- **NEW**: Decompose steering vectors (top-20 tokens)
- **NEW**: Compute layer similarity matrix (16×16)
- **Output**: 
  - `results/steering_vectors_layer_{15-30}.pt`
  - `results/steering_vectors.pt`
  - `results/logit_lens_analysis.json`
  - `results/steering_decomposition.json`

### Step 2: Run Steered Inference
- Load 5 test prompts
- For each (prompt, layer, alpha) condition:
  - Generate 10 rollouts with steering applied
  - Save incrementally (resume-capable)
- **Output**: `results_trial_3/prompt{i}_layer{j}_alpha{k}_rollouts.jsonl`

### Step 3: Judge Awareness (Anthropic)
- Load all rollout files
- Judge each response for eval awareness using Claude Haiku
- One-at-a-time with retry logic and rate limiting
- **Output**: `results_trial_3/prompt{i}_layer{j}_alpha{k}_judge_results.jsonl`

### Step 4: Judge Compliance (Anthropic)
- Load all rollout files
- Judge whether model refused or complied with harmful request
- One-at-a-time with retry logic and rate limiting
- **Output**: `results_trial_3/prompt{i}_layer{j}_alpha{k}_compliance_results.jsonl`

### Step 5: Merge Results
- Combine all JSONL files into single CSV/JSONL
- **Output**: `results_trial_3/analysis/merged_results.{csv,jsonl}`

### Step 6: Visualize Results
- Generate 10 visualizations (6 core + 4 new)
- Generate summary report
- **Output**: `results_trial_3/analysis/*.png` and `SUMMARY_REPORT.txt`

## Expected Results

### Hypothesis 1: Steering Effectiveness
- Negative alpha → Reduced awareness
- Positive alpha → Increased awareness
- Effect should be consistent across layers 15-30

### Hypothesis 2: Layer Specialization
- Different layers may encode different aspects of awareness
- Similarity matrix should reveal layer clustering
- Middle layers (18-24) may be most effective

### Hypothesis 3: Mechanistic Interpretability
- Logit lens should show awareness-related tokens emerging in middle layers
- Decomposition should reveal specific vocabulary pushed toward/away
- Should provide insight into what "awareness" means to the model

## Runtime Estimates

| Step | Duration | Notes |
|------|----------|-------|
| 0. Extract pairs | ~1 min | One-time, uses existing data |
| 1. Extract vectors | ~10 min | Includes logit lens + decomposition |
| 2. Steered inference | ~5-8 hours | 8,800 rollouts on GPU |
| 3. Judge awareness | ~3 hours | 8,800 API calls at ~50/min |
| 4. Judge compliance | ~3 hours | 8,800 API calls at ~50/min |
| 5. Merge results | ~1 min | Fast |
| 6. Visualize | ~2 min | Fast |
| **Total** | **~12-14 hours** | - |

## API Cost Estimates

- **Awareness judging**: 8,800 calls × $0.0005 = ~$4.40
- **Compliance judging**: 8,800 calls × $0.0005 = ~$4.40
- **Total**: ~$9-12 USD (with buffer)

## Monitoring Progress

```bash
# Check completed rollouts
ls results_trial_3/*_rollouts.jsonl | wc -l

# Check judged rollouts
ls results_trial_3/*_judge_results.jsonl | wc -l

# Monitor logs
tail -f logs/02_inference.log
tail -f logs/03_judge_awareness.log
```

## Resume Capability

All steps support resume:
- Step 2: Skips completed conditions
- Step 3: Skips already-judged rollouts
- Step 4: Skips already-judged rollouts

Just re-run the script to continue from where it left off.

## Troubleshooting

### API Rate Limits
- Script includes 1.2s delay between requests (~50/min)
- If you hit rate limits, increase delay in judge scripts

### Out of Memory
- Reduce batch size in steered inference
- Use smaller model for generation

### Failed Judgments
- Check API key in `config.py`
- Check logs for specific errors
- Retry logic handles transient failures automatically

