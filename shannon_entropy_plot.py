import numpy as np
import matplotlib.pyplot as plt

# Parameters for the Shannon entropy calculation
θ = 1.0  # Example value for θ

# Function to calculate the product
def calculate_product(theta, alpha, k):
    product = 1
    for i in range(k):
        product *= (theta + i * alpha)
    return product

# Function to calculate Shannon entropy for a given alpha
def shannon_entropy(alpha, theta, k):
    product = calculate_product(theta, alpha, k)
    # Shannon entropy formula
    entropy = -np.log(product)  # Example; replace with the actual entropy calculation
    return entropy

# Generate alpha values from -100 to 100 (excluding 0)
alpha_values = np.arange(-100, 101)
alpha_values = alpha_values[alpha_values != 0]

# Calculate and plot Shannon entropy for each alpha
entropies = []
for alpha in alpha_values:
    entropies.append(shannon_entropy(alpha, θ, 10))  # Example with k=10

plt.plot(alpha_values, entropies)
plt.title('Shannon Entropy vs Alpha')
plt.xlabel('Alpha')
plt.ylabel('Shannon Entropy')
plt.grid()
plt.axhline(0, color='red', linestyle='--')  # Adding a horizontal line at y=0
plt.show()