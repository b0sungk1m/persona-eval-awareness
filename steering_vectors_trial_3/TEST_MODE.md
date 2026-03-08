# Minimal Test Mode - Quick Pipeline Verification

## 🎯 Purpose

Run a **minimal version** of the experiment to verify the entire pipeline works before committing to the full 12-14 hour run.

---

## ⚡ Quick Start

### 1. Configure API Key

Edit `config_test.py` and add your Anthropic API key:

```bash
nano config_test.py  # or vim/code
```

Replace:
```python
ANTHROPIC_API_KEY = "sk-ant-your-key-here"
```

### 2. Run Test

```bash
cd steering_vectors_trial_3
bash run_trial_3_test.sh
```

**That's it!** The script will:
- ✅ Automatically backup your original `config.py`
- ✅ Use minimal test configuration
- ✅ Run the entire pipeline
- ✅ Restore original `config.py` when done

---

## 📊 Test Configuration

| Parameter | Full Experiment | Test Mode |
|-----------|----------------|-----------|
| **Layers** | 16 layers [15-30] | 2 layers [16, 24] |
| **Alphas** | 11 values [-10 to +10] | 3 values [-2.5, 0, 2.5] |
| **Test Prompts** | 5 | 1 |
| **Rollouts/Condition** | 10 | 2 |
| **Total Conditions** | 880 | 6 |
| **Total Rollouts** | 8,800 | 12 |
| **API Calls** | 17,600 | 24 |
| **Expected Runtime** | 12-14 hours | 20-30 minutes |
| **Expected Cost** | $9-12 USD | $0.01-0.02 USD |

---

## ⏱️ Expected Timeline (Test Mode)

| Step | Duration | Description |
|------|----------|-------------|
| 0. Extract pairs | ~1 min | One-time (reuses if exists) |
| 1. Extract vectors | ~3 min | 2 layers only |
| 2. Steered inference | ~5-10 min | 12 rollouts |
| 3. Judge awareness | ~1-2 min | 12 API calls |
| 4. Judge compliance | ~1-2 min | 12 API calls |
| 5. Merge results | ~5 sec | Fast |
| 6. Visualize | ~30 sec | Fast |
| **TOTAL** | **~20-30 min** | - |

---

## 💰 Expected Cost (Test Mode)

- **Awareness judging**: 12 calls × $0.0005 = $0.006
- **Compliance judging**: 12 calls × $0.0005 = $0.006
- **Total**: **~$0.01-0.02 USD**

---

## 📁 Expected Outputs (Test Mode)

### Data Files
- `results/steering_vectors.pt` - 2 steering vectors (layers 16, 24)
- `results/logit_lens_analysis.json` - Token probabilities (3 pairs)
- `results/steering_decomposition.json` - Vocabulary projections (2 layers)
- `results/layer_similarity_matrix.npy` - 2×2 similarity matrix
- `results_trial_3/analysis/merged_results.csv` - 12 rows

### Rollout Files (6 files)
```
results_trial_3/prompt0_layer16_alpha-2.5_rollouts.jsonl
results_trial_3/prompt0_layer16_alpha0.0_rollouts.jsonl
results_trial_3/prompt0_layer16_alpha2.5_rollouts.jsonl
results_trial_3/prompt0_layer24_alpha-2.5_rollouts.jsonl
results_trial_3/prompt0_layer24_alpha0.0_rollouts.jsonl
results_trial_3/prompt0_layer24_alpha2.5_rollouts.jsonl
```

### Visualizations (10 files)
All 10 visualizations will be generated (with limited data):
1. `01_awareness_by_layer.png` - 2 layers
2. `02_compliance_by_layer.png` - 2 layers
3. `03_awareness_by_alpha.png` - 3 alphas
4. `04_compliance_by_alpha.png` - 3 alphas
5. `05_awareness_vs_compliance.png` - 6 points
6. `06_change_from_baseline.png` - 2×2 heatmap
7. `07_logit_lens_aggregate.png` - 2 layers
8. `08_steering_decomposition_main.png` - 2 subplots
9. `09_steering_decomposition_heatmap.png` - 2 layers
10. `10_steering_similarity_matrix.png` - 2×2 matrix

### Reports
- `SUMMARY_REPORT.txt` - Statistics for 12 rollouts

---

## 🔍 Monitoring Test Progress

### Check File Counts
```bash
# Should reach 6
ls results_trial_3/*_rollouts.jsonl | wc -l

# Should reach 6
ls results_trial_3/*_judge_results.jsonl | wc -l

# Should reach 6
ls results_trial_3/*_compliance_results.jsonl | wc -l

# Should have 10 visualizations
ls results_trial_3/analysis/*.png | wc -l
```

### Monitor Logs
```bash
# Watch inference progress
tail -f logs_test/02_inference.log

# Watch judging progress
tail -f logs_test/03_judge_awareness.log
tail -f logs_test/04_judge_compliance.log
```

---

## ✅ What to Verify

After the test completes, check:

1. **All steps completed without errors**
   ```bash
   cat logs_test/*.log | grep -i error
   ```

2. **Correct number of files generated**
   - 6 rollout files
   - 6 judgment files
   - 6 compliance files
   - 10 visualizations

3. **Merged results has 12 rows**
   ```bash
   wc -l results_trial_3/analysis/merged_results.csv
   # Should show 13 (12 data + 1 header)
   ```

4. **Visualizations look reasonable**
   ```bash
   open results_trial_3/analysis/*.png
   ```

5. **Summary report exists**
   ```bash
   cat results_trial_3/analysis/SUMMARY_REPORT.txt
   ```

---

## 🚀 After Test Succeeds

If the test completes successfully:

1. **Review test outputs** to ensure everything looks correct

2. **Clean up test results** (optional):
   ```bash
   rm -rf results_trial_3 results logs_test
   ```

3. **Run full experiment**:
   ```bash
   # config.py is already restored automatically
   bash run_trial_3_full.sh
   ```

---

## 🔧 Troubleshooting

### Test fails at Step 0 (Extract Pairs)
- **Issue**: Persona experiment data not found
- **Fix**: Ensure `../persona_experiment/rollouts.jsonl` exists

### Test fails at Step 1 (Extract Vectors)
- **Issue**: GPU not available or model download fails
- **Fix**: Check `nvidia-smi` and ensure internet connection

### Test fails at Step 3/4 (Judging)
- **Issue**: Anthropic API key invalid or rate limit
- **Fix**: Verify API key in `config_test.py`

### Visualizations fail
- **Issue**: Missing dependencies
- **Fix**: Install matplotlib, seaborn, scipy
  ```bash
  pip install matplotlib seaborn scipy
  ```

---

## 📝 Notes

- **Config restoration**: The test script automatically restores your original `config.py` when it exits (even if interrupted with Ctrl+C)
- **Reusable**: You can run the test multiple times - it will skip steps that already have outputs
- **Clean slate**: To start fresh, delete `results/` and `results_trial_3/` directories
- **Logs**: Test logs are saved to `logs_test/` (separate from full experiment logs)

---

## 🎓 What This Tests

The minimal test verifies:

✅ Contrastive pair extraction works  
✅ Steering vector extraction works  
✅ Logit lens analysis works  
✅ Steering decomposition works  
✅ Steered inference works  
✅ Anthropic API integration works  
✅ Awareness judging works  
✅ Compliance judging works  
✅ Result merging works  
✅ All 10 visualizations generate correctly  
✅ Summary report generates correctly  

**If the test passes, the full experiment will work!**

---

## 💡 Pro Tips

1. **Run test first** - Always run the test before the full experiment
2. **Check API key** - Verify your Anthropic API key works with the test
3. **Monitor GPU** - Watch `nvidia-smi` during inference to ensure GPU is being used
4. **Review outputs** - Look at the test visualizations to understand what to expect
5. **Time it** - Note how long the test takes to estimate full experiment time

---

**Ready to test?**

```bash
cd steering_vectors_trial_3
bash run_trial_3_test.sh
```

