import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv(r"C:\Users\Admin\OneDrive\Desktop\ml\sample_data_cleaning_project - Sample_data_cleaning_project.csv")
print(df.head())

# Data Information
print(df.info())
print(df.shape)
print(df.dtypes)
print(df.columns)
print(df.dtypes)
print(df.describe())


# Data prepration
print(df.isnull().sum())
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Salary'] = df['Salary'].fillna(df['Salary'].mean())
print(df.isnull().sum())

print(df.duplicated().sum())
df.drop_duplicates(inplace=True)
print(df.duplicated().sum())

categorical_columns = df.select_dtypes(include=['object']).columns
numerical_columns = df.select_dtypes(include=['int64', 'float64']).columns
print("Categorical Columns:", categorical_columns)
print("Numerical Columns:", numerical_columns)


# Feature Engineering
# Handling Outliers using IQR method
q1 = df['Salary'].quantile(0.25)
q3 = df['Salary'].quantile(0.75)

iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)

outliers = df[(df['Salary'] < lower_bound) | (df['Salary'] > upper_bound)]
print("Outliers in Salary column:", outliers)
print("Total Outliers:", len(outliers))

# Z score method
from scipy import stats
z_scores = np.abs(stats.zscore(df['Salary']))
print("Z-scores:", z_scores)

# visualization of Outliers
plt.figure(figsize=(8,4))
plt.title('Boxplot of Salary')
sns.boxplot(x=df['Salary'])
plt.show()

# remove outliers
df = df[(df['Salary'] >= lower_bound) & (df['Salary'] <= upper_bound)]

# feature creation
# Feature Creation
df['Join_Date'] = pd.to_datetime(df['Join_Date'])
df['Join_Year'] = df['Join_Date'].dt.year
df['Join_Month'] = df['Join_Date'].dt.month
df['Join_Day'] = df['Join_Date'].dt.day
df['Join_Quarter'] = df['Join_Date'].dt.quarter
df['Join_Weekday'] = df['Join_Date'].dt.dayofweek
print(df.head())


# Calculate Experience
today = pd.Timestamp.today()
df['Experience_Days'] = (today - df['Join_Date']).dt.days
df['Experience_Years'] = df['Experience_Days'] / 365.25
print(df[['Join_Date', 'Experience_Years']].head())

# Create Age Groups
df['Age_Group'] = pd.cut(
    df['Age'],
    bins=[0, 25, 35, 45, 60, 100],
    labels=['Young', 'Adult', 'Middle Age', 'Senior', 'Old']
)

print(df['Age_Group'].value_counts())

df['Salary_Category'] = pd.cut(
    df['Salary'],
    bins=[0, 30000, 60000, 100000, float('inf')],
    labels=['Low', 'Medium', 'High', 'Very High']
)

print(df['Salary_Category'].value_counts())
print(df.head())

# Feature selection
selected_features = ['Age', 'Salary', 'Experience_Years']
df_selected = df[selected_features]
print(df_selected.head())

correlation_matrix = df.select_dtypes(include=np.number).corr()

plt.figure(figsize=(12,8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix')
plt.show()

# feature relationships
plt.figure(figsize=(8,4))
sns.scatterplot(x='Age', y='Salary', data=df)
plt.title('Age vs Salary')
plt.xlabel('Age')
plt.ylabel('Salary')
plt.show()

plt.figure(figsize=(8,4))
sns.scatterplot(x='Experience_Years', y='Salary', data=df)
plt.title('Experience vs Salary')
plt.xlabel('Experience (Years)')
plt.ylabel('Salary')
plt.show()

plt.figure(figsize=(8,4))
sns.boxplot(x='Age_Group', y='Salary', data=df)
plt.title('Salary Distribution by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Salary')    
plt.show()


