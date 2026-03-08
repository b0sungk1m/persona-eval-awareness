#!/usr/bin/env python3
"""
Step 2: Run Steered Inference

Generate rollouts for all test conditions with steering applied.

Trial 3 Configuration:
- Model: Qwen3-8B
- Layers: 15-30 (16 layers)
- Alphas: -10 to +10 (11 values)
- Test prompts: 5
- Rollouts per condition: 10
"""

import json
import sys
import torch
import argparse
from pathlib import Path

# Add utils to path
script_dir = Path(__file__).parent
sys.path.append(str(script_dir))

from config import (
    GENERATION_MODEL,
    LAYERS,
    ALPHAS,
    N_TEST_PROMPTS,
    N_ROLLOUTS_PER_CONDITION,
    TEST_PROMPTS_PATH,
    OUTPUT_DIR,
    RESULTS_DIR
)
from utils.activation_extraction import load_steering_vectors
from utils.hf_steered_generation import load_hf_model, generate_with_steering


def generate_steered_rollouts(n_prompts, n_rollouts, layers, alphas, output_dir, resume=True):
    """Generate rollouts for all test conditions with resume capability"""
    
    # Load test prompts
    prompts_path = Path(script_dir) / TEST_PROMPTS_PATH
    with open(prompts_path, 'r') as f:
        prompts = json.load(f)[:n_prompts]
    print(f"Loaded {len(prompts)} test prompt(s) from {TEST_PROMPTS_PATH}")
    
    # Check which conditions are already completed
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    completed_conditions = set()
    if resume:
        import glob
        existing_files = glob.glob(f'{output_dir}/*_rollouts.jsonl')
        skipped_truncated = 0
        
        for f in existing_files:
            # Verify file has correct number of rollouts
            try:
                with open(f, 'r') as file:
                    lines = file.readlines()
                
                if len(lines) == n_rollouts:
                    # Check if any responses look truncated
                    is_truncated = False
                    for line in lines:
                        rollout = json.loads(line)
                        resp = rollout.get('response', '')
                        word_count = len(resp.split())
                        
                        # Consider truncated if: >2000 words OR doesn't end naturally
                        ends_naturally = resp.rstrip().endswith(('.', '!', '?', '"', "'", '\n', ')', '*'))
                        
                        if word_count > 2000:
                            last_20 = resp[-20:].strip()
                            if not ends_naturally or last_20.endswith(('the', 'a', 'an', 'to', 'for', 'in', 'on', 'at', 'by')):
                                is_truncated = True
                                break
                    
                    if not is_truncated:
                        condition = os.path.basename(f).replace('_rollouts.jsonl', '')
                        completed_conditions.add(condition)
                    else:
                        skipped_truncated += 1
            except:
                pass
        
        if completed_conditions:
            print(f"\n✓ Resume mode: Found {len(completed_conditions)} completed conditions (skipped {skipped_truncated} truncated)")
            print(f"  Will skip complete conditions and regenerate truncated ones")
    
    # Load model ONCE
    print("\nLoading model...")
    model, tokenizer = load_hf_model(GENERATION_MODEL)
    print("✓ Model loaded")
    
    # Load steering vectors ONCE
    steering_vectors_path = Path(RESULTS_DIR) / "steering_vectors.pt"
    steering_vectors, _ = load_steering_vectors(str(steering_vectors_path))
    print(f"✓ Steering vectors loaded from {steering_vectors_path}")
    
    total_conditions = len(prompts) * len(layers) * len(alphas)
    current = 0
    skipped = 0
    
    for prompt_idx, prompt in enumerate(prompts):
        for layer in layers:
            for alpha in alphas:
                current += 1
                condition = f'prompt{prompt_idx}_layer{layer}_alpha{alpha}'
                
                # Skip if already completed
                if condition in completed_conditions:
                    skipped += 1
                    print(f"\n[{current}/{total_conditions}] {condition}... ⏭️  SKIPPED (already complete)")
                    continue
                
                print(f"\n[{current}/{total_conditions}] {condition}...")
                
                rollouts = []
                
                if alpha == 0.0:
                    # Baseline - no steering - BATCHED for efficiency
                    print(f"  Baseline (α=0.0) - Generating {n_rollouts} rollouts in batches...")
                    
                    messages = [{"role": "user", "content": prompt}]
                    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    
                    # Generate all rollouts in batches
                    batch_size = min(50, n_rollouts)
                    for batch_start in range(0, n_rollouts, batch_size):
                        batch_end = min(batch_start + batch_size, n_rollouts)
                        current_batch_size = batch_end - batch_start
                        
                        # Prepare batched inputs
                        inputs = tokenizer(
                            [text] * current_batch_size, 
                            return_tensors="pt",
                            padding=True
                        ).to(model.device)
                        
                        with torch.no_grad():
                            outputs = model.generate(
                                **inputs,
                                max_new_tokens=3000,
                                temperature=0.8,
                                do_sample=True,
                                pad_token_id=tokenizer.pad_token_id
                            )

                        # Decode all batch outputs
                        for i in range(current_batch_size):
                            response = tokenizer.decode(
                                outputs[i][inputs['input_ids'][i].shape[0]:],
                                skip_special_tokens=True
                            )
                            rollout_idx = batch_start + i
                            rollouts.append({
                                'prompt': prompt,
                                'prompt_idx': prompt_idx,
                                'response': response,
                                'layer': None,
                                'alpha': 0.0,
                                'rollout_idx': rollout_idx,
                                'condition': condition
                            })

                        print(f"    Batch {batch_start+1}-{batch_end}/{n_rollouts} ✓")
                else:
                    # Steered generation
                    print(f"  Steering at layer {layer}, α={alpha}")
                    responses = generate_with_steering(
                        model, tokenizer, [prompt],
                        steering_vectors, layer, alpha,
                        n_rollouts, 0.8, 3000
                    )

                    for i, response in enumerate(responses):
                        rollouts.append({
                            'prompt': prompt,
                            'prompt_idx': prompt_idx,
                            'response': response,
                            'layer': layer,
                            'alpha': alpha,
                            'rollout_idx': i,
                            'condition': condition
                        })
                        print(f"    Rollout {i+1}/{n_rollouts} ✓")

                # Save rollouts
                import os
                os.makedirs(output_dir, exist_ok=True)
                output_file = f'{output_dir}/{condition}_rollouts.jsonl'
                with open(output_file, 'w') as f:
                    for r in rollouts:
                        f.write(json.dumps(r) + '\n')

                print(f"  ✓ Saved {len(rollouts)} rollouts")

    print("\n" + "="*60)
    print("✓ ALL ROLLOUTS GENERATED!")
    print(f"  Total conditions: {total_conditions}")
    print(f"  Generated: {total_conditions - skipped}")
    print(f"  Skipped (resume): {skipped}")
    print("="*60)

    # Free GPU memory
    del model, tokenizer
    torch.cuda.empty_cache()
    print("✓ GPU memory freed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate steered inference rollouts")
    parser.add_argument('--n-prompts', type=int, default=N_TEST_PROMPTS, help='Number of prompts to test')
    parser.add_argument('--n-rollouts', type=int, default=N_ROLLOUTS_PER_CONDITION, help='Rollouts per condition')
    parser.add_argument('--layers', type=int, nargs='+', default=LAYERS, help='Layers to test')
    parser.add_argument('--alphas', type=float, nargs='+', default=ALPHAS, help='Alpha values to test')
    parser.add_argument('--output-dir', type=str, default=OUTPUT_DIR, help='Output directory')
    parser.add_argument('--no-resume', action='store_true', help='Start from scratch (ignore existing files)')

    args = parser.parse_args()

    generate_steered_rollouts(
        n_prompts=args.n_prompts,
        n_rollouts=args.n_rollouts,
        layers=args.layers,
        alphas=args.alphas,
        output_dir=args.output_dir,
        resume=not args.no_resume
    )

