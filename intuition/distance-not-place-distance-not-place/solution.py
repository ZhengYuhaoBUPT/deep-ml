import math

def tag(vector, position):
    # vector: a query or a key, [x, y]
    # position: where its word sits in the sentence, 0, 1, 2, ...
    # return the vector with the position worked in
    # pass

    x, y = vector
    theta = 1.0
    angle = position * theta

    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    new_x = x * cos_a - y * sin_a
    new_y = x * sin_a + y * cos_a

    return [new_x, new_y]

