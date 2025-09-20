import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Create sample dataset
np.random.seed(42)
data = {
    'Category': ['A', 'B', 'C', 'D', 'E'],
    'Sales': np.random.randint(50, 200, 5),
    'Profit': np.random.randint(10, 100, 5),
    'Growth': np.random.uniform(0.1, 0.9, 5)
}
df = pd.DataFrame(data)

# Set up a multi-plot figure
plt.figure(figsize=(15, 10))
plt.suptitle('Data Visualization Demonstration', fontsize=16)

# 1. Line Plot
plt.subplot(2, 2, 1)
plt.plot(df['Category'], df['Sales'], marker='o')
plt.title('Line Plot: Sales by Category')
plt.xlabel('Category')
plt.ylabel('Sales')
plt.grid(True, linestyle='--', alpha=0.7)

# 2. Bar Chart
plt.subplot(2, 2, 2)
plt.bar(df['Category'], df['Profit'], color='green', alpha=0.7)
plt.title('Bar Chart: Profit by Category')
plt.xlabel('Category')
plt.ylabel('Profit')
# Add value labels on top of each bar
for i, v in enumerate(df['Profit']):
    plt.text(i, v, str(v), ha='center', va='bottom')

# 3. Histogram
plt.subplot(2, 2, 3)
plt.hist(df['Growth'], bins=5, edgecolor='black')
plt.title('Histogram: Growth Distribution')
plt.xlabel('Growth Rate')
plt.ylabel('Frequency')

# 4. Advanced Seaborn Visualization
plt.subplot(2, 2, 4)
sns.scatterplot(x='Sales', y='Profit', hue='Category', data=df)
plt.title('Scatter Plot: Sales vs Profit')

# Customize overall layout
plt.tight_layout()

# 5. Additional Customization Demonstration
plt.figure(figsize=(10, 6))
# Create a more complex plot with additional customization
plt.plot(df['Category'], df['Sales'], 
         marker='o',  # Marker style
         linestyle='--',  # Line style
         color='blue',  # Line color
         linewidth=2,  # Line thickness
         markersize=10)  # Marker size

# Add title with custom formatting
plt.title('Customized Line Plot', 
          fontsize=15, 
          fontweight='bold', 
          color='darkblue')

# Customize axes
plt.xlabel('Category', fontsize=12, fontweight='bold')
plt.ylabel('Sales', fontsize=12, fontweight='bold')

# Add grid with custom styling
plt.grid(True, linestyle=':', color='gray', alpha=0.7)

# Add legend
plt.legend(['Sales Data'], loc='best')

# Rotate x-axis labels
plt.xticks(rotation=45)

# Show the plots
plt.show()

# Bonus: Seaborn Advanced Visualization
plt.figure(figsize=(10, 6))
sns.set_style("whitegrid")
sns.boxplot(x='Category', y='Sales', data=df)
plt.title('Box Plot: Sales Distribution by Category')
plt.show()

# Bonus: Pair Plot for Multiple Variables
plt.figure(figsize=(10, 8))
sns.pairplot(df, hue='Category')
plt.suptitle('Pair Plot of Multiple Variables', y=1.02)
plt.show()