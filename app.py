import pandas as pd
from sklearn import linear_model
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# 1. Create the Dataset
data = {
    'Experience': [1.1, 3.5, 5.0, 2.2, 8.4, 1.5, 6.2],
    'Languages': [2, 4, 5, 3, 6, 2, 4],
    'Certifications': [1, 2, 3, 1, 5, 0, 4],
    'Salary': [45000, 68000, 95000, 52000, 120000, 42000, 105000]
}

df = pd.DataFrame(data)

# 2. Features (X) and Target (y)
X = df[['Experience', 'Languages', 'Certifications']]
y = df['Salary']

# 3. Scale the Features
# This ensures that 'Salary' is not biased toward large-number inputs
scale = StandardScaler()
X_scaled = scale.fit_transform(X)

# 4. Train/Test Split
# We use 80% of data to train and 20% to test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 5. Build the Multiple Regression Model
regr = linear_model.LinearRegression()
regr.fit(X_train, y_train)

# 6. Predict & Evaluate
y_pred = regr.predict(X_test)
print(f"R-squared Score: {r2_score(y_test, y_pred)}")

# 7. Real-world Prediction
# Predict salary for 4 years exp, 3 languages, 2 certifications
new_dev = scale.transform([[4, 3, 2]])
predicted_salary = regr.predict(new_dev)

print(f"Predicted Salary for new developer: ${predicted_salary[0]:.2f}")