import torch

def top_p_sampling(logits: list[float], p: float) -> torch.Tensor:
    logits_tensor = torch.tensor(logits, dtype=torch.float32)
    probs = torch.softmax(logits_tensor, dim=-1)
    
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    
    # 核心修正 1：使用 >= 而不是 >
    sorted_indices_to_remove = cumulative_probs >= p
    
    # 核心修正 2：整体向右移动一位，保证跨过 p 的那个词被保留
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    # 永远保留概率最高的第一个词（防崩溃机制）
    sorted_indices_to_remove[..., 0] = False
    
    sorted_probs[sorted_indices_to_remove] = 0.0
    
    # 重新归一化（加上 1e-12 防止极端情况下除 0）
    sorted_probs = sorted_probs / (sorted_probs.sum() + 1e-12)
    
    filtered_probs = torch.zeros_like(probs)
    filtered_probs.scatter_(0, sorted_indices, sorted_probs)
    
    return filtered_probs