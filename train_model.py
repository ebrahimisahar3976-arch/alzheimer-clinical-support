# ============================================================
# آموزش و ذخیره مدل‌های تشخیص آلزایمر
# ============================================================

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def generate_alzheimer_data(n_samples=2000, random_state=42):
    np.random.seed(random_state)
    data = {
        'Age': np.random.randint(55, 90, n_samples),
        'Gender': np.random.randint(0, 2, n_samples),
        'Education_Years': np.random.randint(0, 20, n_samples),
        'BMI': np.round(np.random.normal(26, 4, n_samples), 1),
        'Family_History': np.random.randint(0, 2, n_samples),
        'MMSE_Score': np.random.randint(10, 30, n_samples),
        'CDR_Score': np.random.choice([0, 0.5, 1, 2, 3], n_samples),
        'ADAS_Cog': np.round(np.random.normal(20, 8, n_samples), 1),
        'Memory_Test': np.random.randint(0, 20, n_samples),
        'Attention_Test': np.random.randint(0, 20, n_samples),
        'Hippocampus_Volume': np.round(np.random.normal(3000, 500, n_samples), 0),
        'Brain_Volume': np.round(np.random.normal(1200, 100, n_samples), 0),
        'Cortical_Thickness': np.round(np.random.normal(2.5, 0.3, n_samples), 2),
        'White_Matter_Hyperintensities': np.random.randint(0, 50, n_samples),
        'Ventricle_Size': np.round(np.random.normal(30, 8, n_samples), 1),
        'Amyloid_Beta': np.round(np.random.normal(600, 150, n_samples), 1),
        'Tau_Protein': np.round(np.random.normal(300, 100, n_samples), 1),
        'APOE_e4': np.random.randint(0, 2, n_samples),
        'Depression_Score': np.random.randint(0, 15, n_samples),
        'Physical_Activity': np.random.randint(0, 7, n_samples),
    }
    df = pd.DataFrame(data)

    risk = (
        (df['Age'] - 55) * 0.08 +
        df['Family_History'] * 1.2 +
        df['APOE_e4'] * 1.5 +
        (30 - df['MMSE_Score']) * 0.15 +
        df['CDR_Score'] * 1.0 +
        (df['ADAS_Cog'] - 20) * 0.05 +
        (3000 - df['Hippocampus_Volume']) / 1000 +
        (df['Amyloid_Beta'] - 600) / 300 +
        (df['Tau_Protein'] - 300) / 200 +
        (df['Ventricle_Size'] - 30) * 0.05
    )
    noise = np.random.normal(0, 0.5, n_samples)
    df['Alzheimer'] = ((risk + noise) > risk.median()).astype(int)
    return df


print("Generating data...")
df = generate_alzheimer_data(2000)
df.to_csv('alzheimer_dataset.csv', index=False)

X = df.drop('Alzheimer', axis=1)
y = df['Alzheimer']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=150, random_state=42),
}

results = {}
trained_models = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_scaled))
    results[name] = acc
    trained_models[name] = model
    print(f"{name}: {acc*100:.2f}%")

best_name = max(results, key=results.get)
print(f"\nBest model: {best_name} ({results[best_name]*100:.2f}%)")

# ذخیره همه چیز
joblib.dump(trained_models['Random Forest'], 'rf_model.pkl')
joblib.dump(trained_models['Logistic Regression'], 'lr_model.pkl')
joblib.dump(trained_models['Gradient Boosting'], 'gb_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(list(X.columns), 'feature_names.pkl')
joblib.dump(results, 'model_results.pkl')

print("\nModels and scaler saved successfully!")