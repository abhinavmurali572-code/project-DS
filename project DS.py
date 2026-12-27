# MODULE END ASSIGNMENT 4 - CAR PRICE PREDICTION

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 1. LOADING AND PREPROCESSING (5 marks)
df = pd.read_csv('CarPrice.csv')  # change name if your file is different
print("Shape:", df.shape)
print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.describe())

# Price distribution
plt.figure(figsize=(8,5))
sns.histplot(df['price'], kde=True)
plt.title('Car Price Distribution')
plt.show()

# Extract Car Brand from CarName
df['CarBrand'] = df['CarName'].apply(lambda x: x.split()[0].lower())
# Fix spelling mistakes in brand names
df['CarBrand'] = df['CarBrand'].replace({
    'maxda':'mazda', 'porcshce':'porsche', 'toyouta':'toyota',
    'vokswagen':'volkswagen', 'vw':'volkswagen'
})
print(df['CarBrand'].value_counts())

# Drop useless columns
df = df.drop(['car_ID', 'CarName'], axis=1)

# Correlation heatmap for numeric columns
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# One-Hot Encoding
X = df.drop('price', axis=1)
y = df['price']
X = pd.get_dummies(X, drop_first=True)
print("After encoding:", X.shape)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling (needed for Linear Regression and SVR)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. MODEL IMPLEMENTATION (10 marks) + 3. EVALUATION (5 marks)
models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree Regressor': DecisionTreeRegressor(random_state=42),
    'Random Forest Regressor': RandomForestRegressor(n_estimators=200, random_state=42),
    'Gradient Boosting Regressor': GradientBoostingRegressor(random_state=42),
    'Support Vector Regressor': SVR(kernel='rbf', C=1000)
}

results = []

for name, model in models.items():
    # SVR and Linear need scaled data, tree models don't
    if name in ['Linear Regression', 'Support Vector Regressor']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    results.append([name, r2, mse, mae])
    print(f"\n{name}")
    print(f"R2 Score: {r2:.4f}")
    print(f"MSE: {mse:.2f}")
    print(f"MAE: {mae:.2f}")

# Comparison Table
results_df = pd.DataFrame(results, columns=['Model', 'R2 Score', 'MSE', 'MAE'])
print("\n--- MODEL COMPARISON ---")
print(results_df.sort_values(by='R2 Score', ascending=False))

plt.figure(figsize=(10,5))
sns.barplot(x='R2 Score', y='Model', data=results_df)
plt.title('Model Comparison - R2 Score')
plt.show()

# 4. FEATURE IMPORTANCE ANALYSIS (2 marks)
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

importances = pd.Series(rf.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(15)
print("\nTop 15 Important Features:")
print(top_features)

plt.figure(figsize=(10,6))
top_features.plot(kind='barh')
plt.title('Feature Importance - Random Forest')
plt.xlabel('Importance')
plt.show()

# Actual vs Predicted for best model
y_pred_rf = rf.predict(X_test)
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred_rf)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Actual vs Predicted Price - Random Forest')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linestyle='--')
plt.show()

# 5. HYPERPARAMETER TUNING (2 marks)
print("\n--- Hyperparameter Tuning Random Forest ---")
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}

grid = GridSearchCV(RandomForestRegressor(random_state=42), param_grid, cv=3, scoring='r2', n_jobs=-1)
grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)
print("Best CV R2 Score:", grid.best_score_)

best_model = grid.best_estimator_
y_pred_tuned = best_model.predict(X_test)
print("\nAfter Tuning:")
print("R2 Score:", r2_score(y_test, y_pred_tuned))
print("MSE:", mean_squared_error(y_test, y_pred_tuned))
print("MAE:", mean_absolute_error(y_test, y_pred_tuned))

print("\nBefore Tuning R2:", r2_score(y_test, y_pred_rf))
print("After Tuning R2:", r2_score(y_test, y_pred_tuned))
