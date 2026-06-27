
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Loading the dataset
df = pd.read_csv('Advertising.csv')

# 2. Data Cleaning & Preprocessing
# Droping  the index column if it exists automatically named 'Unnamed: 0'
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

print("--- Dataset Overview ---")
print(df.head())
print("\nMissing Values:\n", df.isnull().sum())

# 3. Feature Selection
# Features: Budget spent on TV, Radio, and Newspaper
X = df[['TV', 'Radio', 'Newspaper']]
# Target: Sales generated
y = df['Sales']

# 4. Train-Test Split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Model Training (Linear Regression)
print("\n--- Training Linear Regression Model ---")
model = LinearRegression()
model.fit(X_train, y_train)

# Output model coefficients to see feature importance
coefficients = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print("\nModel Coefficients:\n", coefficients)
print(f"Intercept: {model.intercept_:.4f}")

# 6. Model Evaluation
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMean Squared Error (MSE): {mse:.4f}")
print(f"R-squared (R2) Score: {r2:.4f} ({r2 * 100:.2f}% variance explained)")

# 7. Visualizations
sns.set_theme(style="whitegrid")

# Plot 1: Correlation Matrix Heatmap
plt.figure(figsize=(6, 4))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Advertising Channel Correlation Matrix', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('advertising_correlation.png')
plt.show()

# Plot 2: Actual vs Predicted Sales Scatter Plot
plt.figure(figsize=(7, 4.5))
plt.scatter(y_test, y_pred, color='#1f77b4', alpha=0.7, edgecolors='k', s=50)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
plt.title('Actual vs Predicted Sales Performance', fontsize=12, fontweight='bold')
plt.xlabel('Actual Sales Units')
plt.ylabel('Predicted Sales Units')
plt.legend()
plt.tight_layout()
plt.savefig('sales_actual_vs_predicted.png')
plt.show()


# In[ ]:




