def pochhammer(theta, alpha):
    result = 1
    for k in range(0, 3):  # Iterate for 3 values
        result *= (theta + k * alpha)
    return result

# Set the alpha range to integers from -100 to 100 (excluding 0)
alpha_range = [alpha for alpha in range(-100, 101) if alpha != 0]
