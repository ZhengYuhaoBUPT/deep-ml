def keep(chances, share):
    # chances: one per word, adding up to 1
    # share: how much of the chance the kept words should cover
    # return the indexes of the words to keep
    # pass
    # 1. 把索引和概率绑定，并按概率从大到小排序
    # enumerate(chances) 会产生 (0, p0), (1, p1), ...
    sorted_pairs = sorted(enumerate(chances), key=lambda x: x[1], reverse=True)
    
    ans = []
    total = 0.0
    
    # 2. 依次累加概率，直到覆盖 share
    for idx, p in sorted_pairs:
        ans.append(idx)
        total += p
        if total >= share:
            break
            
    # （可选）如果测试要求返回的索引是按原顺序，可以排个序
    return sorted(ans)