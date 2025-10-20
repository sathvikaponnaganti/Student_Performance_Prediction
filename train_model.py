# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1️⃣ Load dataset
df = pd.read_csv("dataset/StudentsPerformance.csv")

# 2️⃣ Encode categorical columns (if any)
for col in df.select_dtypes(include=['object']).columns:
    df[col] = LabelEncoder().fit_transform(df[col])

# 3️⃣ Define features and target
# Replace 'math score' with your target column if different
target_column = 'math score'
X = df.drop(target_column, axis=1)
y = df[target_column]

# 4️⃣ Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5️⃣ Define multiple regression models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor(),
    "Gradient Boosting": GradientBoostingRegressor()
}

# 6️⃣ Train models and evaluate
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results.append({
        "Model": name,
        "R2 Score": round(r2_score(y_test, y_pred), 3),
        "MAE": round(mean_absolute_error(y_test, y_pred), 3),
        "MSE": round(mean_squared_error(y_test, y_pred), 3)
    })

# 7️⃣ Display results
results_df = pd.DataFrame(results)
print("\nModel Comparison:\n")
print(results_df)
import pickle

# Save the best model (for example, Random Forest)
best_model = models["Random Forest"]
with open("best_model.pkl", "wb") as file:
    pickle.dump(best_model, file)

print("Best model saved as best_model.pkl")