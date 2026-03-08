"""
Logit Lens Utilities

Extract and analyze token probabilities across layers to understand
how the model's internal representations evolve during forward pass.
"""

import torch
import json
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm


def extract_logit_lens(
    model,
    tokenizer,
    examples: List[Dict],
    layer_indices: List[int],
    top_k: int = 10
) -> Dict[int, List[Tuple[str, float]]]:
    """
    Extract top-K token probabilities at each layer for given examples.
    
    Args:
        model: HuggingFace model with lm_head
        tokenizer: Tokenizer for decoding
        examples: List of examples with 'prompt' field
        layer_indices: Layers to analyze
        top_k: Number of top tokens to track per layer
        
    Returns:
        {layer_idx: [(token, avg_prob), ...]} for top-K tokens per layer
    """
    print(f"Extracting logit lens for {len(examples)} examples across {len(layer_indices)} layers...")
    
    # Storage for aggregated probabilities
    # {layer_idx: {token_id: [probs across examples]}}
    layer_token_probs = {layer_idx: {} for layer_idx in layer_indices}
    
    model.eval()
    
    with torch.no_grad():
        for ex_idx, example in enumerate(tqdm(examples, desc="Processing examples")):
            # Format prompt
            messages = [{"role": "user", "content": example['prompt']}]
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            
            # Tokenize
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            
            # Forward pass with output_hidden_states
            with torch.amp.autocast('cuda', dtype=torch.float16):
                outputs = model(**inputs, output_hidden_states=True)
            
            # Extract hidden states for target layers
            hidden_states = outputs.hidden_states  # Tuple of (batch, seq_len, hidden_dim)
            
            for layer_idx in layer_indices:
                # Get hidden state at this layer (last token position)
                # hidden_states[0] is embedding, hidden_states[1] is layer 0, etc.
                layer_hidden = hidden_states[layer_idx + 1][:, -1, :]  # (batch=1, hidden_dim)
                
                # Project through lm_head to get logits
                logits = model.lm_head(layer_hidden)  # (batch=1, vocab_size)
                
                # Apply softmax to get probabilities
                probs = torch.softmax(logits, dim=-1).squeeze(0)  # (vocab_size,)
                
                # Get top-K tokens
                top_probs, top_indices = torch.topk(probs, k=top_k)
                
                # Store probabilities for each token
                for token_id, prob in zip(top_indices.cpu().tolist(), top_probs.cpu().tolist()):
                    if token_id not in layer_token_probs[layer_idx]:
                        layer_token_probs[layer_idx][token_id] = []
                    layer_token_probs[layer_idx][token_id].append(prob)
    
    # Aggregate: compute average probability for each token at each layer
    results = {}
    for layer_idx in layer_indices:
        token_avg_probs = []
        
        for token_id, probs in layer_token_probs[layer_idx].items():
            avg_prob = np.mean(probs)
            token_str = tokenizer.decode([token_id])
            token_avg_probs.append((token_str, float(avg_prob), token_id))
        
        # Sort by average probability (descending)
        token_avg_probs.sort(key=lambda x: x[1], reverse=True)
        
        # Keep top-K
        results[layer_idx] = [(token, prob) for token, prob, _ in token_avg_probs[:top_k]]
        
        print(f"  Layer {layer_idx}: Top token = '{results[layer_idx][0][0]}' (p={results[layer_idx][0][1]:.4f})")
    
    return results


def save_logit_lens_results(results: Dict[int, List[Tuple[str, float]]], output_path: str):
    """Save logit lens results to JSON"""
    # Convert to serializable format
    serializable = {
        str(layer_idx): [
            {"token": token, "probability": prob}
            for token, prob in token_probs
        ]
        for layer_idx, token_probs in results.items()
    }
    
    with open(output_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    
    print(f"✓ Saved logit lens results to {output_path}")


def load_logit_lens_results(input_path: str) -> Dict[int, List[Tuple[str, float]]]:
    """Load logit lens results from JSON"""
    with open(input_path, 'r') as f:
        data = json.load(f)
    
    # Convert back to original format
    results = {
        int(layer_idx): [
            (item["token"], item["probability"])
            for item in token_list
        ]
        for layer_idx, token_list in data.items()
    }
    
    return results

