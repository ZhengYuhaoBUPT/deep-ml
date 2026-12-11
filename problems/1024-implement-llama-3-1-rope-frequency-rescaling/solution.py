import math

def llama3_rope_rescale(inv_freq, original_context_length, low_freq_factor, high_freq_factor, scaling_factor):
    """
    Apply Llama 3.1 style piecewise rescaling to a set of RoPE inverse frequencies.
    """
    # 计算低频和高频的波长阈值
    low_freq_wavelen = original_context_length / low_freq_factor
    high_freq_wavelen = original_context_length / high_freq_factor
    
    rescaled_freqs = []
    
    for freq in inv_freq:
        # 1. 计算当前频率对应的波长
        wavelen = 2 * math.pi / freq
        
        # 2. 根据波长所在区间应用不同策略
        if wavelen > low_freq_wavelen:
            # 低频段：波长比低频阈值还长，直接缩放
            new_freq = freq / scaling_factor
            
        elif wavelen < high_freq_wavelen:
            # 高频段：波长比高频阈值还短，保持原样
            new_freq = freq
            
        else:
            # 中频段：进行线性平滑插值
            # 计算平滑因子 smooth，范围在 [0, 1] 之间
            smooth = (original_context_length / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
            # 线性组合缩放后的值和原值
            new_freq = (1 - smooth) * (freq / scaling_factor) + smooth * freq
            
        # 3. 四舍五入到 6 位小数并加入结果列表
        rescaled_freqs.append(round(float(new_freq), 6))
        
    return rescaled_freqs