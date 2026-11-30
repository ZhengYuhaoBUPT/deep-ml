def count_gpt_parameters(cfg: dict) -> list:
    """Return [total_params, tied_params] for the GPT-style model.

    cfg keys:
        vocab_size, context_length, emb_dim, n_heads, n_layers,
        drop_rate, qkv_bias
    """
    V = cfg["vocab_size"]
    C = cfg["context_length"]
    E = cfg["emb_dim"]
    L = cfg["n_layers"]
    qkv_bias = cfg["qkv_bias"]
    
    # 1. Embeddings
    tok_emb = V * E
    pos_emb = C * E
    
    # 2. Single Transformer Block
    # QKV Projections
    qkv_weights = 3 * (E * E)
    qkv_biases = (3 * E) if qkv_bias else 0
    
    # Attention Output Projection (always has bias)
    attn_out_weights = E * E
    attn_out_bias = E
    
    # LayerNorms (2 per block, each has scale + shift)
    ln_params = 2 * (2 * E)
    
    # FFN (Linear E->4E with bias, Linear 4E->E with bias)
    ffn_weights = (E * 4 * E) + (4 * E * E)
    ffn_biases = (4 * E) + E
    
    # Total params per block
    block_params = qkv_weights + qkv_biases + attn_out_weights + attn_out_bias + ln_params + ffn_weights + ffn_biases
    total_block_params = block_params * L
    
    # 3. Final Layers
    final_ln = 2 * E
    lm_head = E * V
    
    # 4. Total without tying
    total_params = tok_emb + pos_emb + total_block_params + final_ln + lm_head
    
    # 5. Total with tying (lm_head shares weights with token embedding)
    tied_params = total_params - lm_head
    
    return [total_params, tied_params]

# # 测试题目给的例子
# cfg = {"vocab_size": 100, "context_length": 16, "emb_dim": 8, "n_heads": 2, "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False}
# print(count_parameters(cfg))
