# ============================================================
# پلتفرم تشخیص بیماری آلزایمر با یادگیری ماشین
# ============================================================

import matplotlib
matplotlib.use('Agg')   # جلوگیری از باز شدن پنجره (ذخیره مستقیم فایل)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')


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


print("Starting data generation...")
df = generate_alzheimer_data(n_samples=2000)
print(f"Samples: {df.shape[0]}, Features: {df.shape[1] - 1}")
df.to_csv('alzheimer_dataset.csv', index=False)
print("Dataset saved.")

X = df.drop('Alzheimer', axis=1)
y = df['Alzheimer']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training models...")
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=150, random_state=42),
}

results = {}
best_model = None
best_acc = 0

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name}: {acc*100:.2f}%")
    if acc > best_acc:
        best_acc = acc
        best_model = (name, model)

print(f"Best model: {best_model[0]} ({best_acc*100:.2f}%)")
y_pred_best = best_model[1].predict(X_test_scaled)
print(classification_report(y_test, y_pred_best))
# نمودار 1: Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=100)
plt.close()

# نمودار 2: Model Comparison
plt.figure(figsize=(8, 5))
plt.bar(results.keys(), [v*100 for v in results.values()],
        color=['#3498db', '#2ecc71', '#e74c3c'])
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy (%)')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=100)
plt.close()

# نمودار 3: Feature Importance
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train_scaled, y_train)
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=True).tail(10)

plt.figure(figsize=(10, 6))
importances.plot(kind='barh', color='#3498db')
plt.title('Top 10 Important Features')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=100)
plt.close()

print("DONE! All files created successfully.")
print("Files: alzheimer_dataset.csv, confusion_matrix.png, model_comparison.png, feature_importance.png")