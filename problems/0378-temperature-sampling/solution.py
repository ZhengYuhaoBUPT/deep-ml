import torch
import torch.nn.functional as F

def temperature_sampling(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Compute temperature-scaled softmax probabilities from logits.
    
    Args:
        logits: 1D torch.Tensor of raw model output scores
        temperature: float controlling distribution sharpness
    
    Returns:
        torch.Tensor of probabilities after temperature scaling
    """
    # Your code here
    # pass
    if temperature == 0:
        probs = torch.zeros_like(logits)
        probs[logits.argmax()] = 1.0
        return probs
    scale_logits = logits/temperature
    prob = F.softmax(scale_logits,dim=-1)
    return prob

