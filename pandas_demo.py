import pandas as pd
import numpy as np

# Sample messy dataset
data = {
    'Name': ['John', 'Emma', 'Michael', 'Sophia', 'John'],
    'Age': [25, np.nan, 30, 22, 25],
    'Salary': [50000, 60000, np.nan, 45000, 50000],
    'Department': ['IT', 'HR', 'Finance', 'Marketing', 'IT']
}

# Create DataFrame
df = pd.DataFrame(data)

# Slide Content with Live Coding

# 1. Identifying Missing Values
print("Missing Value Detection:")
print(df.isnull())
print("\nMissing Value Counts:")
print(df.isnull().sum())

# 2. Handling Missing Values
# Strategy 1: Drop rows with missing values
df_cleaned_drop = df.dropna()
print("\nAfter Dropping Missing Values:")
print(df_cleaned_drop)

# Strategy 2: Fill missing values
# Fill numeric columns with mean
df_filled_mean = df.fillna({
    'Age': df['Age'].mean(),
    'Salary': df['Salary'].mean()
})
print("\nAfter Filling with Mean:")
print(df_filled_mean)

# 3. Removing Duplicates
print("\nDuplicate Rows:")
print(df[df.duplicated()])

# Remove duplicate rows
df_unique = df.drop_duplicates()
print("\nAfter Removing Duplicates:")
print(df_unique)

# 4. Data Type Conversion
# Convert Age to integer
df_converted = df_filled_mean.copy()
df_converted['Age'] = df_converted['Age'].astype(int)
df_converted['Salary'] = df_converted['Salary'].astype(int)

print("\nData Types After Conversion:")
print(df_converted.dtypes)

# 5. Advanced Cleaning Workflow
def clean_dataframe(df):
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Fill missing numeric values with median
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())
    
    # Fill missing categorical values with mode
    categorical_columns = df.select_dtypes(include=['object']).columns
    df[categorical_columns] = df[categorical_columns].fillna(df[categorical_columns].mode().iloc[0])
    
    return df

# Apply comprehensive cleaning
df_final = clean_dataframe(df)
print("\nFinal Cleaned DataFrame:")
print(df_final)