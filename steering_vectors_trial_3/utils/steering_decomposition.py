"""
Steering Vector Decomposition Utilities

Decompose steering vectors into vocabulary space to understand
which tokens they push toward/away from.
"""

import torch
import json
import numpy as np
from typing import List, Dict, Tuple


def decompose_steering_vector(
    steering_vector: torch.Tensor,
    lm_head_weight: torch.Tensor,
    tokenizer,
    top_k: int = 20
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Decompose steering vector by projecting onto vocabulary space.
    
    Args:
        steering_vector: Steering vector (hidden_dim,)
        lm_head_weight: LM head weight matrix (vocab_size, hidden_dim)
        tokenizer: Tokenizer for decoding token IDs
        top_k: Number of top tokens to return
        
    Returns:
        {
            'positive': [(token, score), ...],  # Top-K pushed toward
            'negative': [(token, score), ...]   # Top-K pushed away
        }
    """
    # Ensure tensors are on CPU and float32
    steering_vector = steering_vector.cpu().float()
    lm_head_weight = lm_head_weight.cpu().float()
    
    # Compute projection: scores = lm_head_weight @ steering_vector
    # Shape: (vocab_size, hidden_dim) @ (hidden_dim,) = (vocab_size,)
    scores = torch.matmul(lm_head_weight, steering_vector)
    
    # Get top-K positive scores
    top_pos_scores, top_pos_indices = torch.topk(scores, k=top_k)
    positive_tokens = [
        (tokenizer.decode([idx.item()]), score.item())
        for idx, score in zip(top_pos_indices, top_pos_scores)
    ]
    
    # Get top-K negative scores (bottom-K)
    top_neg_scores, top_neg_indices = torch.topk(scores, k=top_k, largest=False)
    negative_tokens = [
        (tokenizer.decode([idx.item()]), score.item())
        for idx, score in zip(top_neg_indices, top_neg_scores)
    ]
    
    return {
        'positive': positive_tokens,
        'negative': negative_tokens
    }


def compute_layer_similarity(
    steering_vectors: Dict[int, torch.Tensor]
) -> np.ndarray:
    """
    Compute pairwise cosine similarity between steering vectors across layers.
    
    Args:
        steering_vectors: {layer_idx: steering_vector}
        
    Returns:
        Similarity matrix (n_layers, n_layers)
    """
    layer_indices = sorted(steering_vectors.keys())
    n_layers = len(layer_indices)
    
    # Create similarity matrix
    similarity_matrix = np.zeros((n_layers, n_layers))
    
    # Normalize all vectors
    normalized_vectors = {}
    for layer_idx in layer_indices:
        vec = steering_vectors[layer_idx].cpu().float()
        norm = torch.norm(vec)
        if norm > 0:
            normalized_vectors[layer_idx] = vec / norm
        else:
            normalized_vectors[layer_idx] = vec
    
    # Compute pairwise cosine similarity
    for i, layer_i in enumerate(layer_indices):
        for j, layer_j in enumerate(layer_indices):
            vec_i = normalized_vectors[layer_i]
            vec_j = normalized_vectors[layer_j]
            
            # Cosine similarity = dot product of normalized vectors
            similarity = torch.dot(vec_i, vec_j).item()
            similarity_matrix[i, j] = similarity
    
    return similarity_matrix


def save_decomposition_results(
    decompositions: Dict[int, Dict[str, List[Tuple[str, float]]]],
    similarity_matrix: np.ndarray,
    output_path: str
):
    """Save decomposition results and similarity matrix to JSON"""
    # Convert to serializable format
    serializable_decomp = {
        str(layer_idx): {
            'positive': [
                {"token": token, "score": score}
                for token, score in decomp['positive']
            ],
            'negative': [
                {"token": token, "score": score}
                for token, score in decomp['negative']
            ]
        }
        for layer_idx, decomp in decompositions.items()
    }
    
    data = {
        'decompositions': serializable_decomp,
        'similarity_matrix': similarity_matrix.tolist(),
        'layer_indices': sorted([int(k) for k in decompositions.keys()])
    }
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"✓ Saved decomposition results to {output_path}")


def load_decomposition_results(
    input_path: str
) -> Tuple[Dict[int, Dict[str, List[Tuple[str, float]]]], np.ndarray]:
    """Load decomposition results from JSON"""
    with open(input_path, 'r') as f:
        data = json.load(f)
    
    # Convert back to original format
    decompositions = {
        int(layer_idx): {
            'positive': [
                (item["token"], item["score"])
                for item in decomp['positive']
            ],
            'negative': [
                (item["token"], item["score"])
                for item in decomp['negative']
            ]
        }
        for layer_idx, decomp in data['decompositions'].items()
    }
    
    similarity_matrix = np.array(data['similarity_matrix'])
    
    return decompositions, similarity_matrix

