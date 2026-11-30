# --- cell 1 ---
import math
from collections import defaultdict  # 加上这一行

def train(text: str):
    """Return anything; logprob() gets it back. This starter only records the alphabet."""
    # 用字典记录 N-gram 的频次 (N=1,2,3,4)
    counts = {
        1: defaultdict(int),
        2: defaultdict(int),
        3: defaultdict(int),
        4: defaultdict(int)
    }
    
    # 统计
    for i in range(len(text)):
        counts[1][text[i]] += 1
        if i >= 1: counts[2][text[i-1:i+1]] += 1
        if i >= 2: counts[3][text[i-2:i+1]] += 1
        if i >= 3: counts[4][text[i-3:i+1]] += 1
            
    return {
        "counts": counts,
        "vocab_size": len(counts[1]) + 1  # +1 用于处理未见过的字符
    }
    # return {"vocab": sorted(set(text))}

def logprob(model, seq: str):
    """One natural-log probability per character of seq: log p(seq[i] | seq[:i])."""
    # Uniform over the alphabet plus one slot for unseen characters: about 6.3 bits/char.
    
    counts = model["counts"]
    V = model["vocab_size"]
    lp = []
    
    for i in range(len(seq)):
        # 截取前文（最长为 3 个字符的上下文）
        context = seq[max(0, i-3):i]
        char = seq[i]
        
        # 简单的回退逻辑（Backoff）
        prob = 0.0
        if len(context) == 3 and (context + char) in counts[4]:
            prob = counts[4][context + char] / counts[3][context]
        elif len(context) >= 2 and (context[-2:] + char) in counts[3]:
            prob = counts[3][context[-2:] + char] / counts[2][context[-2:]]
        elif len(context) >= 1 and (context[-1:] + char) in counts[2]:
            prob = counts[2][context[-1:] + char] / counts[1][context[-1:]]
        else:
            # 没查到，用 1-gram 加平滑
            prob = (counts[1].get(char, 0) + 1) / (sum(counts[1].values()) + V)
            
        # 确保概率不会为 0（加微小平滑）
        prob = max(prob, 1e-9)
        lp.append(math.log(prob))
        
    return lp

    # lp = -math.log(len(model["vocab"]) + 1)
    # return [lp] * len(seq)