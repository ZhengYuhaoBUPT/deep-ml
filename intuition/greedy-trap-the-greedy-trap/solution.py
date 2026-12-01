def best_sentence(first_chances, second_chances):
    # first_chances[i]: chance the sentence starts with word i
    # second_chances[i][j]: chance word j comes next, after word i
    # return [i, j], the most likely sentence
    best_i, best_j = -1, -1
    max_prob = -1.0
    
    # 遍历所有可能的第一个词 i
    for i in range(len(first_chances)):
        # 遍历所有可能的第二个词 j
        for j in range(len(second_chances[i])):
            # 计算当前组合 [i, j] 的联合概率
            prob = first_chances[i] * second_chances[i][j]
            
            # 如果发现更大的概率，就更新最优解
            if prob > max_prob:
                max_prob = prob
                best_i, best_j = i, j
                
    return [best_i, best_j]
