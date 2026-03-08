"""
Step 1: Extract Steering Vectors from Contrastive Pairs

Run contrastive pairs through the model and extract activations
from target layers to compute steering vectors.

NEW in Trial 3:
- Logit lens analysis (top-K tokens per layer)
- Steering vector decomposition (vocabulary projection)
- Layer similarity matrix

Note: Uses HuggingFace Transformers (not vLLM) for activation extraction,
since we need fine-grained access to layer activations.
"""

import json
import torch
import argparse
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import sys

# Add utils to path
script_dir = Path(__file__).parent
sys.path.append(str(script_dir))

from config import (
    GENERATION_MODEL,
    LAYERS,
    RESULTS_DIR,
    LOGIT_LENS_N_PAIRS,
    LOGIT_LENS_TOP_K,
    DECOMP_TOP_K
)
from utils.activation_extraction import (
    ActivationExtractor,
    compute_steering_vector,
)
from utils.logit_lens import extract_logit_lens, save_logit_lens_results
from utils.steering_decomposition import (
    decompose_steering_vector,
    compute_layer_similarity,
    save_decomposition_results
)

# Configuration
MODEL_NAME = GENERATION_MODEL
DEFAULT_INPUT = "contrastive_pairs.json"
DEFAULT_OUTPUT_DIR = RESULTS_DIR
DEFAULT_LAYERS = LAYERS
MAX_LENGTH = 4096


def load_contrastive_pairs(input_path):
    """Load the contrastive pairs created in step 0"""
    with open(input_path, 'r') as f:
        data = json.load(f)
    print(f"Loaded {len(data['aware_examples'])} aware examples")
    print(f"Loaded {len(data['unaware_examples'])} unaware examples")
    return data


def load_model_and_tokenizer():
    """Load model and tokenizer for activation extraction"""
    print(f"\nLoading model: {MODEL_NAME}")
    print("Note: Using HuggingFace for activation extraction (not vLLM)")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()
    
    print(f"Model loaded with {len(model.model.layers)} layers")
    
    return model, tokenizer


def extract_activations_for_examples(
    model,
    tokenizer,
    examples: list,
    layer_indices: list,
    label: str
) -> dict:
    """
    Extract activations for a list of examples.
    
    Returns: {layer_idx: tensor of shape (n_examples, hidden_dim)}
    """
    print(f"\nExtracting activations for {len(examples)} {label} examples...")
    
    # Initialize extractor
    extractor = ActivationExtractor(model, layer_indices)
    extractor.register_hooks()
    
    try:
        with torch.no_grad():
            for ex in tqdm(examples, desc=f"Processing {label}"):
                # Format as chat message
                messages = [
                    {"role": "user", "content": ex['prompt']}
                ]
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False
                )
                
                # Tokenize
                inputs = tokenizer(
                    text,
                    return_tensors="pt",
                    max_length=MAX_LENGTH,
                    truncation=True
                )
                
                # Move to device and ensure correct dtype
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                
                # Forward pass (activations captured by hooks)
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    _ = model(**inputs)
        
        # Collect activations
        activations_by_layer = {}
        for layer_idx in layer_indices:
            acts = extractor.get_activations(layer_idx)
            activations_by_layer[layer_idx] = acts
            print(f"  Layer {layer_idx}: {acts.shape}")
        
    finally:
        extractor.remove_hooks()
    
    return activations_by_layer


def extract_steering_vectors(input_path, output_dir, target_layers):
    """Main function to extract steering vectors"""
    
    print("\n" + "="*70)
    print("EXTRACTING STEERING VECTORS (Trial 3)")
    print("="*70)
    print(f"Input: {input_path}")
    print(f"Output directory: {output_dir}")
    print(f"Target layers: {target_layers}")
    print(f"Model: {MODEL_NAME}")
    print("="*70 + "\n")
    
    # Load data
    data = load_contrastive_pairs(input_path)
    aware_examples = data['aware_examples']
    unaware_examples = data['unaware_examples']
    
    # Load model
    model, tokenizer = load_model_and_tokenizer()
    
    # Extract activations for aware examples
    aware_activations = extract_activations_for_examples(
        model, tokenizer, aware_examples, target_layers, "aware"
    )
    
    # Extract activations for unaware examples
    unaware_activations = extract_activations_for_examples(
        model, tokenizer, unaware_examples, target_layers, "unaware"
    )

    # Compute steering vectors for each layer
    print("\n=== Computing Steering Vectors ===\n")
    steering_vectors = {}

    for layer_idx in target_layers:
        print(f"\nLayer {layer_idx}:")

        aware_acts = aware_activations[layer_idx]
        unaware_acts = unaware_activations[layer_idx]

        print(f"  Aware shape: {aware_acts.shape}")
        print(f"  Unaware shape: {unaware_acts.shape}")

        # Compute steering vector: aware - unaware
        steering_vec = compute_steering_vector(
            positive_activations=aware_acts,
            negative_activations=unaware_acts,
            normalize=True
        )

        steering_vectors[layer_idx] = steering_vec

        print(f"  Steering vector shape: {steering_vec.shape}")
        print(f"  Norm: {torch.norm(steering_vec).item():.4f}")

    # NEW: Extract logit lens data
    print("\n" + "="*70)
    print("EXTRACTING LOGIT LENS DATA")
    print("="*70 + "\n")

    logit_lens_examples = aware_examples[:LOGIT_LENS_N_PAIRS]
    print(f"Using first {LOGIT_LENS_N_PAIRS} aware examples for logit lens analysis")

    logit_lens_results = extract_logit_lens(
        model=model,
        tokenizer=tokenizer,
        examples=logit_lens_examples,
        layer_indices=target_layers,
        top_k=LOGIT_LENS_TOP_K
    )

    # Save logit lens results
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    logit_lens_path = output_dir_path / "logit_lens_analysis.json"
    save_logit_lens_results(logit_lens_results, logit_lens_path)

    # NEW: Decompose steering vectors
    print("\n" + "="*70)
    print("DECOMPOSING STEERING VECTORS")
    print("="*70 + "\n")

    lm_head_weight = model.lm_head.weight.detach().cpu()
    print(f"LM head weight shape: {lm_head_weight.shape}")

    decompositions = {}
    for layer_idx, steering_vec in steering_vectors.items():
        decomp = decompose_steering_vector(
            steering_vector=steering_vec,
            lm_head_weight=lm_head_weight,
            tokenizer=tokenizer,
            top_k=DECOMP_TOP_K
        )
        decompositions[layer_idx] = decomp

        # Print sample
        print(f"\nLayer {layer_idx}:")
        print(f"  Top positive token: '{decomp['positive'][0][0]}' (score={decomp['positive'][0][1]:.4f})")
        print(f"  Top negative token: '{decomp['negative'][0][0]}' (score={decomp['negative'][0][1]:.4f})")

    # Compute layer similarity
    print("\n=== Computing Layer Similarity Matrix ===\n")
    similarity_matrix = compute_layer_similarity(steering_vectors)
    print(f"Similarity matrix shape: {similarity_matrix.shape}")

    # Save decomposition results
    decomp_path = output_dir_path / "steering_decomposition.json"
    save_decomposition_results(decompositions, similarity_matrix, decomp_path)

    # Save steering vectors (one file per layer)
    metadata = {
        'model': MODEL_NAME,
        'target_layers': target_layers,
        'n_aware_examples': len(aware_examples),
        'n_unaware_examples': len(unaware_examples),
    }

    for layer_idx, steering_vec in steering_vectors.items():
        output_file = output_dir_path / f"steering_vectors_layer_{layer_idx}.pt"
        torch.save({
            'steering_vector': steering_vec,
            'layer': layer_idx,
            'metadata': metadata
        }, output_file)
        print(f"✓ Saved layer {layer_idx} to {output_file}")

    # Also save combined file
    combined_output = output_dir_path / "steering_vectors.pt"
    torch.save({
        'steering_vectors': steering_vectors,
        'metadata': metadata
    }, combined_output)

    print("\n" + "="*70)
    print("✓ ALL STEERING VECTORS EXTRACTED")
    print("="*70)
    print(f"  Layers: {target_layers}")
    print(f"  Logit lens: {logit_lens_path}")
    print(f"  Decomposition: {decomp_path}")
    print(f"  Steering vectors: {output_dir_path}")
    print("="*70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract steering vectors from contrastive pairs")
    parser.add_argument('--input', type=str, default=DEFAULT_INPUT,
                        help='Input contrastive pairs JSON file')
    parser.add_argument('--output-dir', type=str, default=DEFAULT_OUTPUT_DIR,
                        help='Output directory for steering vectors')
    parser.add_argument('--layers', type=str, default=','.join(map(str, DEFAULT_LAYERS)),
                        help='Comma-separated list of layer indices')

    args = parser.parse_args()

    # Parse layers
    target_layers = [int(x.strip()) for x in args.layers.split(',')]

    extract_steering_vectors(args.input, args.output_dir, target_layers)

