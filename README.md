# AI/ML Workshop Code Collection

This repository contains a comprehensive collection of machine learning and data science code examples, including both Python scripts and Jupyter notebooks.

## 📁 File Structure

### Python Scripts
- **`complexity_vs_interpretability.py`** - Visualization comparing model complexity vs interpretability
- **`explainability.py`** - Comprehensive demonstration of ML model explainability techniques (LIME, SHAP)
- **`matplotlib_demo.py`** - Data visualization examples using matplotlib and seaborn
- **`pandas_demo.py`** - Data cleaning and manipulation examples using pandas
- **`shapnlime.py`** - Advanced explainability techniques for house price prediction

### Jupyter Notebooks
- **`Decision tree.ipynb`** - DIY implementation of decision trees with visualization
- **`EDA.ipynb`** - Exploratory Data Analysis using Titanic dataset
- **`K Means.ipynb`** - DIY implementation of K-Means clustering
- **`Linear Regression.ipynb`** - DIY implementation of linear regression
- **`Logistic regression.ipynb`** - DIY implementation of logistic regression
- **`PCA.ipynb`** - Principal Component Analysis (if present)

## 🚀 Getting Started

### Prerequisites
- Python 3.7 or higher
- pip (Python package installer)

### Installation

1. **Clone or download this repository**
2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Code

#### Python Scripts
```bash
# Run individual scripts
python pandas_demo.py
python matplotlib_demo.py
python complexity_vs_interpretability.py
python explainability.py
python shapnlime.py
```

#### Jupyter Notebooks
```bash
# Start Jupyter Notebook
jupyter notebook

# Or use Jupyter Lab
jupyter lab
```

## 📚 Code Descriptions

### Machine Learning Algorithms (DIY Implementations)
- **Linear Regression**: From scratch implementation with gradient descent
- **Logistic Regression**: Binary classification with sigmoid activation
- **Decision Trees**: Recursive tree building with Gini impurity
- **K-Means Clustering**: Unsupervised learning for data grouping

### Data Science Tools
- **Pandas**: Data cleaning, missing value handling, duplicate removal
- **Matplotlib/Seaborn**: Statistical visualizations and plots
- **Exploratory Data Analysis**: Titanic dataset analysis

### Explainable AI (XAI)
- **LIME**: Local Interpretable Model-agnostic Explanations
- **SHAP**: SHapley Additive exPlanations
- **Feature Importance**: Model-specific and model-agnostic methods
- **Partial Dependence Plots**: Understanding feature effects

## 🔧 Troubleshooting

### Common Issues

1. **Missing Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Matplotlib Backend Issues**
   - For headless environments, add: `matplotlib.use('Agg')`
   - For GUI environments, ensure proper display settings

3. **SHAP/LIME Compatibility**
   - Some explainability features require specific environments
   - Error handling has been added for graceful fallbacks

4. **Seaborn Style Warnings**
   - Updated to use `seaborn-v0_8` style for newer matplotlib versions

### Environment-Specific Notes

- **Windows**: Ensure matplotlib backend is properly configured
- **Linux/Mac**: May need additional GUI libraries for interactive plots
- **Jupyter**: Some notebooks may require kernel restarts for proper execution

## 📊 Key Features

- **Educational Focus**: DIY implementations for learning purposes
- **Comprehensive Coverage**: From basic data cleaning to advanced XAI
- **Error Handling**: Robust code with fallback options
- **Visualization**: Rich plotting and interactive examples
- **Real Datasets**: Uses actual datasets (Titanic, California Housing, etc.)

## 🎯 Learning Objectives

After working through this codebase, you should understand:
- Core ML algorithms and their implementations
- Data preprocessing and cleaning techniques
- Model explainability and interpretability
- Statistical visualization methods
- Best practices for ML code organization

## 📝 Notes

- All code includes detailed comments and explanations
- Error handling has been implemented for better robustness
- Some advanced features may require additional setup
- The code is designed for educational purposes and learning

## 🤝 Contributing

Feel free to:
- Report issues or bugs
- Suggest improvements
- Add new examples
- Enhance documentation

## 📄 License

This code is provided for educational purposes. Feel free to use and modify as needed.
