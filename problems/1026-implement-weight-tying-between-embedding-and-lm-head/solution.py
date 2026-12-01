import numpy as np

def tie_weights(token_embedding, lm_head_weight):
    """
    Return the LM head weight matrix, tying to the token embedding if lm_head_weight is None.

    Args:
        token_embedding: np.ndarray of shape (vocab_size, hidden_dim)
        lm_head_weight: np.ndarray of shape (vocab_size, hidden_dim) or None

    Returns:
        np.ndarray to use as the LM head weight matrix
    """
    # Your code here
    # 1. 如果 lm_head_weight 是 None，直接返回 token_embedding 对象本身
    if lm_head_weight is None:
        return token_embedding
    
    # 2. 检查形状是否匹配
    if token_embedding.shape != lm_head_weight.shape:
        raise ValueError(f"Shape mismatch: token_embedding is {token_embedding.shape}, but lm_head_weight is {lm_head_weight.shape}")
    
    # 3. 形状匹配，原样返回
    return lm_head_weight