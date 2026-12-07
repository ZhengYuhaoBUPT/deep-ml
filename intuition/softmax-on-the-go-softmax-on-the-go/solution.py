import math

def update(state, score):
    # 初始状态：如果前面没有分数，当前分数就是最大值，总和中它自己的贡献是 exp(0) = 1.0
    if state is None:
        return [score, 1.0]
    
    biggest, total = state
    
    if score <= biggest:
        # 情况 1：新分数没有超过当前最大值
        # 最大值保持不变，直接累加新分数的 exp(score - biggest)
        new_biggest = biggest
        new_total = total + math.exp(score - biggest)
    else:
        # 情况 2：新分数超过了当前最大值
        # 最大值变成新分数。因为底数变了，之前所有的累积项都要乘以 exp(old_biggest - new_biggest) 来缩放
        new_biggest = score
        new_total = total * math.exp(biggest - score) + 1.0  # 1.0 是新分数的 exp(score - score)
        
    return [new_biggest, new_total]