
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE
# LOAD DATA
# ==============================
df = pd.read_csv("data.csv")

print("Dataset Shape:", df.shape)
print("\nClass Distribution:\n", df['Class'].value_counts())

# ==============================
# 🎨 GRAPH 1: CLASS IMBALANCE
# ==============================
plt.figure(figsize=(6,4))
sns.countplot(x='Class', data=df, palette=['#2ecc71', '#e74c3c'])
plt.title("Class Imbalance (Normal vs Fraud)", fontsize=14, fontweight='bold')
plt.xlabel("Class (0 = Normal, 1 = Fraud)")
plt.ylabel("Count")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.show()

# ==============================
# FEATURES & TARGET
# ==============================
X = df.drop(columns='Class', axis=1)
y = df['Class']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# ==============================
# UNDERSAMPLING
# ==============================
train_df = pd.DataFrame(X_train)
train_df['Class'] = y_train.values

fraud = train_df[train_df['Class'] == 1]
normal = train_df[train_df['Class'] == 0].sample(len(fraud), random_state=42)

undersampled = pd.concat([fraud, normal])

X_under = undersampled.drop('Class', axis=1)
y_under = undersampled['Class']

# ==============================
# SMOTE
# ==============================
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_train, y_train)

# ==============================
# MODEL FUNCTION
# ==============================
def evaluate_model(model, X_tr, y_tr, X_te, y_te, name):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    precision = precision_score(y_te, y_pred)
    recall = recall_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred)
    roc_auc = roc_auc_score(y_te, y_prob)

    cm = confusion_matrix(y_te, y_pred)

    print(f"\n=== {name} ===")
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("ROC-AUC:", roc_auc)
    print("Confusion Matrix:\n", cm)

    fp = cm[0][1]
    fn = cm[1][0]
    print(f"False Positives: {fp} | False Negatives: {fn}")

    return y_prob, f1

# ==============================
# TRAIN MODELS
# ==============================
lr = LogisticRegression(max_iter=1000, class_weight='balanced')
rf = RandomForestClassifier(n_estimators=100, random_state=42)

# Undersampling
lr_prob_u, f1_lr_u = evaluate_model(lr, X_under, y_under, X_test, y_test, "LR + Undersampling")
rf_prob_u, f1_rf_u = evaluate_model(rf, X_under, y_under, X_test, y_test, "RF + Undersampling")

# SMOTE
lr_prob_s, f1_lr_s = evaluate_model(lr, X_smote, y_smote, X_test, y_test, "LR + SMOTE")
rf_prob_s, f1_rf_s = evaluate_model(rf, X_smote, y_smote, X_test, y_test, "RF + SMOTE")

# ==============================
# 🌈 GRAPH 2: ROC CURVE
# ==============================
plt.figure(figsize=(7,5))

colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']

for (probs, label), color in zip([
    (lr_prob_u, "LR + Under"),
    (rf_prob_u, "RF + Under"),
    (lr_prob_s, "LR + SMOTE"),
    (rf_prob_s, "RF + SMOTE")
], colors):
    
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.plot(fpr, tpr, label=label, color=color, linewidth=2)

plt.plot([0,1], [0,1], linestyle='--', color='black', label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison", fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# ==============================
# 📊 GRAPH 3: F1 SCORE BAR CHART
# ==============================
plt.figure(figsize=(7,5))

labels = ["LR+Under", "RF+Under", "LR+SMOTE", "RF+SMOTE"]
f1_scores = [f1_lr_u, f1_rf_u, f1_lr_s, f1_rf_s]

colors = ['#9b59b6', '#1abc9c', '#f1c40f', '#e67e22']

bars = plt.bar(labels, f1_scores, color=colors)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, round(yval, 3),
             ha='center', fontsize=10, fontweight='bold')

plt.title("F1 Score Comparison", fontsize=14, fontweight='bold')
plt.ylabel("F1 Score")
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.show()