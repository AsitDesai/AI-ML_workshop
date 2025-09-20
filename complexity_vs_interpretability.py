import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Create complex visualization
plt.figure(figsize=(12, 8))
plt.style.use('seaborn-v0_8')

# Model Complexity vs Interpretability
models = [
    'Linear Regression',
    'Logistic Regression',
    'Decision Tree',
    'Random Forest',
    'Gradient Boosting',
    'Support Vector Machine',
    'Neural Network',
    'Deep Neural Network'
]

# Simulated complexity and interpretability scores
complexity = [1, 2, 3, 4, 5, 6, 7, 8]
interpretability = [9, 8, 7, 6, 5, 4, 3, 2]
performance = [3, 4, 5, 6, 7, 8, 9, 10]

# Create plot
plt.figure(figsize=(15, 10))

# Complexity vs Interpretability
plt.subplot(2, 2, 1)
plt.plot(complexity, interpretability, marker='o', linestyle='-', color='blue', label='Interpretability')
plt.plot(complexity, complexity, marker='o', linestyle='--', color='red', label='Complexity')
plt.title('Model Complexity vs Interpretability')
plt.xlabel('Model Complexity')
plt.ylabel('Score')
plt.legend()
plt.grid(True)

# Performance vs Interpretability
plt.subplot(2, 2, 2)
plt.scatter(interpretability, performance, 
            c=complexity, 
            cmap='viridis', 
            s=200, 
            alpha=0.7)
plt.colorbar(label='Model Complexity')
plt.title('Performance vs Interpretability')
plt.xlabel('Interpretability')
plt.ylabel('Performance')

# Detailed Model Comparison
plt.subplot(2, 2, 3)
sns.barplot(x=models, y=complexity, color='blue', alpha=0.7)
plt.title('Model Complexity Comparison')
plt.xticks(rotation=45, ha='right')
plt.ylabel('Complexity Score')

# Interpretability Comparison
plt.subplot(2, 2, 4)
sns.barplot(x=models, y=interpretability, color='green', alpha=0.7)
plt.title('Model Interpretability Comparison')
plt.xticks(rotation=45, ha='right')
plt.ylabel('Interpretability Score')

plt.tight_layout()
plt.show()

# Detailed Explanation DataFrame
import pandas as pd

model_comparison = pd.DataFrame({
    'Model': models,
    'Complexity': complexity,
    'Interpretability': interpretability,
    'Performance': performance
})

print(model_comparison)