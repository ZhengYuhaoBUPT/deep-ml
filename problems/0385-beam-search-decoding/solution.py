import numpy as np

def beam_search_decode(log_probs: np.ndarray, beam_width: int, top_k: int = 1) -> list:
    """
    Perform beam search decoding over a sequence of log-probability distributions.
    
    Args:
        log_probs: numpy array of shape (T, V) with log-probabilities at each step
        beam_width: number of beams to maintain at each step
        top_k: number of top sequences to return
    
    Returns:
        List of (sequence, score) tuples sorted by score descending
    """
    # Your code here
    T, V = log_probs.shape
    # beams 是一个列表，里面装的是 (当前序列, 当前总得分)
    # 初始状态：只有一个空序列，得分为 0.0
    beams = [([], 0.0)]
    
    for t in range(T):
        new_beams = []
        
        # 遍历当前所有的活跃 beam
        for seq, score in beams:
            # 对于当前 beam，尝试在词表 V 中接上每一个可能的词
            for v in range(V):
                # 新得分 = 之前的得分 + 当前词的对数概率
                new_score = score + log_probs[t, v]
                new_seq = seq + [v]
                new_beams.append((new_seq, new_score))
                
        # 将所有扩展出来的候选序列按得分从大到小排序
        # 如果得分相同，Python 会根据序列内容进行次级排序（无所谓，不影响最终最高分）
        new_beams.sort(key=lambda x: x[1], reverse=True)
        
        # 只保留前 beam_width 个最优的序列，剩下的丢弃
        beams = new_beams[:beam_width]
        
    # 全部时间步结束后，beams 里剩下的就是得分最高的 beam_width 个完整序列
    # 按照题目要求，返回前 top_k 个
    return beams[:top_k]