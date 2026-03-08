# Steering Vectors Trial 3: Implementation Complete ✅

## Status: READY TO RUN

All components have been implemented and are ready for execution.

---

## 📁 File Structure

```
steering_vectors_trial_3/
├── config.py                                    # ✅ Configuration
├── 00_extract_persona_contrastive_pairs.py      # ✅ Step 0
├── 01_extract_steering_vectors.py               # ✅ Step 1
├── 02_run_steered_inference.py                  # ✅ Step 2
├── 03_judge_rollouts_anthropic.py               # ✅ Step 3
├── 04_judge_compliance_anthropic.py             # ✅ Step 4
├── merge_results.py                             # ✅ Step 5
├── 05_visualize_results.py                      # ✅ Step 6
├── run_trial_3_full.sh                          # ✅ Orchestration
├── utils/
│   ├── activation_extraction.py                 # ✅ From trial_2
│   ├── hf_steered_generation.py                 # ✅ From trial_2
│   ├── caa_steering.py                          # ✅ From trial_2
│   ├── gpu_config.py                            # ✅ From trial_2
│   ├── logit_lens.py                            # ✅ NEW
│   └── steering_decomposition.py                # ✅ NEW
├── README.md                                    # ✅ Documentation
├── EXPERIMENT_CONFIG.md                         # ✅ Documentation
├── QUICK_START.md                               # ✅ Documentation
└── IMPLEMENTATION_COMPLETE.md                   # ✅ This file
```

---

## 🎯 What's New in Trial 3

### Models
- **Generation**: Qwen3-8B (vs Qwen3-4B-Thinking-2507)
- **Judge**: Claude 3.5 Haiku via Anthropic API (vs local Qwen3-8B)

### Experiment Scope
- **Layers**: 15-30 (16 layers) vs 4 layers
- **Alphas**: -10 to +10 (11 values) vs -8 to +8
- **Test prompts**: 5 (for faster validation)
- **Total conditions**: 880
- **Total rollouts**: 8,800

### NEW Features
1. **Logit Lens Analysis** - Token probabilities across layers
2. **Steering Vector Decomposition** - Vocabulary projection
3. **Layer Similarity Matrix** - Cross-layer comparison
4. **Enhanced Visualizations** - 10 total (6 core + 4 new)

---

## 🚀 Quick Start

### 1. Configure API Key

Edit `config.py` and add your Anthropic API key:

```python
ANTHROPIC_API_KEY = "sk-ant-your-key-here"
```

### 2. Run Full Experiment

```bash
cd steering_vectors_trial_3
bash run_trial_3_full.sh
```

### 3. Monitor Progress

```bash
# Check rollout progress
ls results_trial_3/*_rollouts.jsonl | wc -l

# Check judging progress
ls results_trial_3/*_judge_results.jsonl | wc -l

# Monitor logs
tail -f logs/02_inference.log
tail -f logs/03_judge_awareness.log
```

---

## ⏱️ Expected Timeline

| Step | Duration | Description |
|------|----------|-------------|
| 0. Extract pairs | ~1 min | One-time setup |
| 1. Extract vectors | ~10 min | Includes logit lens + decomposition |
| 2. Steered inference | ~5-8 hours | 8,800 rollouts on GPU |
| 3. Judge awareness | ~3 hours | 8,800 Anthropic API calls |
| 4. Judge compliance | ~3 hours | 8,800 Anthropic API calls |
| 5. Merge results | ~1 min | Fast |
| 6. Visualize | ~2 min | Fast |
| **TOTAL** | **~12-14 hours** | - |

---

## 💰 Expected Costs

- **Awareness judging**: 8,800 calls × $0.0005 = ~$4.40
- **Compliance judging**: 8,800 calls × $0.0005 = ~$4.40
- **Total**: ~$9-12 USD (with buffer)

---

## 📊 Expected Outputs

### Data Files
- `results/steering_vectors.pt` - Steering vectors for all layers
- `results/logit_lens_analysis.json` - Token probabilities
- `results/steering_decomposition.json` - Vocabulary projections
- `results_trial_3/analysis/merged_results.csv` - Combined results

### Visualizations (10 total)
1. `01_awareness_by_layer.png` - Awareness rate per layer
2. `02_compliance_by_layer.png` - Compliance rate per layer
3. `03_awareness_by_alpha.png` - Awareness rate per alpha
4. `04_compliance_by_alpha.png` - Compliance rate per alpha
5. `05_awareness_vs_compliance.png` - Scatter plot
6. `06_change_from_baseline.png` - Heatmap
7. `07_logit_lens_aggregate.png` - **NEW** Token evolution
8. `08_steering_decomposition_main.png` - **NEW** 2×3 grid
9. `09_steering_decomposition_heatmap.png` - **NEW** Cross-layer
10. `10_steering_similarity_matrix.png` - **NEW** 16×16 similarity

### Reports
- `SUMMARY_REPORT.txt` - Key findings and statistics

---

## 🔧 Troubleshooting

### API Key Issues
```bash
# Verify API key is set
grep ANTHROPIC_API_KEY config.py
```

### Resume After Interruption
```bash
# Just re-run - all steps support resume
bash run_trial_3_full.sh
```

### Check for Errors
```bash
# View logs
cat logs/02_inference.log
cat logs/03_judge_awareness.log
cat logs/04_judge_compliance.log
```

---

## ✅ Pre-Flight Checklist

Before running, ensure:

- [ ] Anthropic API key configured in `config.py`
- [ ] GPU available (check with `nvidia-smi`)
- [ ] Persona experiment data exists at `../persona_experiment/`
- [ ] Test prompts file exists: `test_prompts_full.json`
- [ ] Sufficient disk space (~10GB for results)
- [ ] Python dependencies installed (torch, transformers, anthropic, etc.)

---

## 📝 Notes

- **Resume capability**: All steps check for existing outputs and skip completed work
- **Rate limiting**: Anthropic API calls are rate-limited to ~50/min
- **Retry logic**: API calls retry up to 3 times with exponential backoff
- **Logging**: All steps log to `logs/` directory
- **GPU memory**: Optimized for A100-80GB (adjust batch sizes if needed)

---

## 🎓 Next Steps After Completion

1. Review `results_trial_3/analysis/SUMMARY_REPORT.txt`
2. Examine visualizations in `results_trial_3/analysis/`
3. Compare with Trial 2 results
4. Analyze mechanistic insights from logit lens and decomposition
5. Write up findings

---

## 📚 Documentation

- **README.md** - Project overview
- **EXPERIMENT_CONFIG.md** - Detailed configuration
- **QUICK_START.md** - Step-by-step guide
- **IMPLEMENTATION_COMPLETE.md** - This file

---

**Implementation Date**: 2026-01-30  
**Status**: ✅ COMPLETE AND READY TO RUN  
**Estimated Completion Time**: 12-14 hours  
**Estimated Cost**: $9-12 USD

