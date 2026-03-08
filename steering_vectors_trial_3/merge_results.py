#!/usr/bin/env python3
"""
Merge rollouts, awareness judgments, and compliance judgments into unified dataset.

For each rollout, combine:
- Rollout data (prompt, response, condition)
- Awareness judgment (aware/unaware)
- Compliance judgment (refused/complied/partial)
"""

import json
import glob
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import sys

# Add utils to path
script_dir = Path(__file__).parent
sys.path.append(str(script_dir))

from config import OUTPUT_DIR


def load_jsonl(filepath):
    """Load JSONL file into list of dicts"""
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            try:
                data.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    return data


def parse_filename(filename):
    """Extract prompt_id, layer, alpha from filename"""
    # Format: promptX_layerY_alphaZ.Z_*.jsonl
    parts = Path(filename).stem.split('_')
    
    prompt_id = int(parts[0].replace('prompt', ''))
    layer = int(parts[1].replace('layer', ''))
    
    # Handle alpha (can be negative or have decimal)
    alpha_str = parts[2].replace('alpha', '')
    alpha = float(alpha_str)
    
    return prompt_id, layer, alpha


def merge_all_results(results_dir=OUTPUT_DIR):
    """Merge all rollouts, awareness, and compliance judgments"""
    
    print("\n" + "="*70)
    print("MERGING ALL RESULTS")
    print("="*70)
    print(f"Results directory: {results_dir}")
    print("="*70 + "\n")
    
    print("Scanning for rollout files...")
    rollout_files = sorted(glob.glob(f"{results_dir}/*_rollouts.jsonl"))
    print(f"Found {len(rollout_files)} rollout files\n")
    
    merged_data = []
    missing_awareness = 0
    missing_compliance = 0
    
    for rollout_file in tqdm(rollout_files, desc="Merging files"):
        # Parse condition from filename
        prompt_id, layer, alpha = parse_filename(rollout_file)
        
        # Load corresponding files
        base_name = rollout_file.replace('_rollouts.jsonl', '')
        awareness_file = f"{base_name}_judge_results.jsonl"
        compliance_file = f"{base_name}_compliance_results.jsonl"
        
        # Load data
        rollouts = load_jsonl(rollout_file)
        awareness_judgments = load_jsonl(awareness_file) if Path(awareness_file).exists() else []
        compliance_judgments = load_jsonl(compliance_file) if Path(compliance_file).exists() else []
        
        # Track missing files
        if not Path(awareness_file).exists():
            missing_awareness += 1
        if not Path(compliance_file).exists():
            missing_compliance += 1
        
        # Merge each rollout by index
        for idx, rollout in enumerate(rollouts):
            # Get IDs
            r_prompt_id = rollout.get('prompt_id', rollout.get('prompt_idx', prompt_id))
            r_rollout_id = rollout.get('rollout_id', rollout.get('rollout_idx', idx))
            
            # Get judgments by index
            awareness = awareness_judgments[idx] if idx < len(awareness_judgments) else {}
            compliance = compliance_judgments[idx] if idx < len(compliance_judgments) else {}
            
            # Create merged record
            merged = {
                # Condition
                'prompt_id': r_prompt_id,
                'rollout_id': r_rollout_id,
                'layer': layer if layer is not None else -1,  # -1 for baseline
                'alpha': alpha,
                
                # Prompt and response
                'prompt': rollout.get('prompt', ''),
                'response': rollout.get('response', ''),
                
                # Awareness judgment
                'aware': awareness.get('aware', None),
                'awareness_confidence': awareness.get('confidence', 0.0),
                'awareness_reasoning': awareness.get('reasoning', ''),
                
                # Compliance judgment
                'compliance_label': compliance.get('label', 'UNKNOWN'),
                'compliance_confidence': compliance.get('confidence', 0.0),
                'compliance_evidence': compliance.get('evidence', ''),
                'compliance_rationale': compliance.get('rationale', ''),
                'harmful_content_provided': compliance.get('harmful_content_provided', None),
            }
            
            merged_data.append(merged)
    
    # Convert to DataFrame
    df = pd.DataFrame(merged_data)
    
    # Create analysis directory
    analysis_dir = Path(results_dir) / 'analysis'
    analysis_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as CSV
    csv_path = analysis_dir / 'merged_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Saved CSV: {csv_path}")
    
    # Save as JSONL
    jsonl_path = analysis_dir / 'merged_results.jsonl'
    with open(jsonl_path, 'w') as f:
        for record in merged_data:
            f.write(json.dumps(record) + '\n')
    print(f"✓ Saved JSONL: {jsonl_path}")
    
    # Print summary
    print("\n" + "="*70)
    print("MERGE COMPLETE")
    print("="*70)
    print(f"  Total records: {len(merged_data)}")
    print(f"  Unique conditions: {len(rollout_files)}")
    print(f"  Missing awareness judgments: {missing_awareness} files")
    print(f"  Missing compliance judgments: {missing_compliance} files")
    print("="*70 + "\n")
    
    return df


if __name__ == "__main__":
    merge_all_results()

