import numpy as np

def chances(scores, temperature):
    # scores: one number per word, higher = more likely
    # temperature: how bold to be (1 = the model as it is)
    # return one chance per word
    scores = np.array(scores, dtype=float)
    # 1. 缩放分数 (Temperature Scaling)
    scaled_scores = scores / temperature
    
    # 2. 数值稳定性技巧：减去当前行最大的分数
    # 这样最大的分数变成 0，exp(0)=1；其他的变成负数，exp 不会溢出
    scaled_scores = scaled_scores - np.max(scaled_scores)
    
    # 3. 计算指数
    exp_scores = np.exp(scaled_scores)
    
    # 4. 归一化，得到概率
    chances = exp_scores / np.sum(exp_scores)
    
    return chances
