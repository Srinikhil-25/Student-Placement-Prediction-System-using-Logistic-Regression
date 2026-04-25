# -------------------- IMPORT LIBRARIES --------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc

console = Console()

# -------------------- LOAD DATA --------------------
data = pd.read_csv("placement_data.csv")

X = data[['cgpa', 'internships', 'projects', 'aptitude_score',
          'communication_skills', 'technical_skills']]
y = data['placement']

# -------------------- SPLIT DATA --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42)

# -------------------- SCALING --------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------- MODELS --------------------
lr = LogisticRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

rf = RandomForestClassifier()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

cv_scores = cross_val_score(lr, X_train, y_train, cv=3)

# -------------------- PERFORMANCE TABLE --------------------
console.print("\n[bold cyan]=== MODEL PERFORMANCE SUMMARY ===[/bold cyan]")

table = Table(title="Model Evaluation")

table.add_column("Metric", style="cyan")
table.add_column("Value", style="green")

table.add_row("Logistic Regression Accuracy", f"{accuracy_score(y_test, y_pred):.2f}")
table.add_row("Random Forest Accuracy", f"{accuracy_score(y_test, rf_pred):.2f}")
table.add_row("Cross Validation Score", f"{np.mean(cv_scores):.2f}")

console.print(table)

# -------------------- CONFUSION MATRIX --------------------
console.print("\n[bold cyan]=== CONFUSION MATRIX ===[/bold cyan]")
console.print(confusion_matrix(y_test, y_pred))

# -------------------- CLASSIFICATION REPORT --------------------
console.print("\n[bold cyan]=== CLASSIFICATION REPORT ===[/bold cyan]")
console.print(classification_report(y_test, y_pred))

# -------------------- GRAPHS --------------------

# Accuracy Comparison
models = ['Logistic Regression', 'Random Forest']
accuracies = [accuracy_score(y_test, y_pred), accuracy_score(y_test, rf_pred)]

plt.figure()
plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.show()

# Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.show()

# Feature Importance
features = ['cgpa', 'internships', 'projects', 'aptitude_score',
            'communication_skills', 'technical_skills']

importance = rf.feature_importances_

plt.figure()
plt.barh(features, importance)
plt.title("Feature Importance")
plt.show()

# ROC Curve
y_prob = lr.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"ROC curve (area = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle='--')
plt.title("ROC Curve")
plt.legend()
plt.show()

# -------------------- USER INPUT --------------------
console.print("\n[bold yellow]=== ENTER STUDENT DETAILS ===[/bold yellow]")

cgpa = float(input("CGPA (0-10): "))
internships = int(input("Internships: "))
projects = int(input("Projects: "))
aptitude = float(input("Aptitude Score (0-100): "))
communication = float(input("Communication Skills (1-10): "))
technical = float(input("Technical Skills (1-10): "))

user_data = pd.DataFrame([[cgpa, internships, projects, aptitude, communication, technical]],
                         columns=['cgpa', 'internships', 'projects', 'aptitude_score',
                                  'communication_skills', 'technical_skills'])

user_scaled = scaler.transform(user_data)

result = lr.predict(user_scaled)

# -------------------- INPUT DISPLAY TABLE --------------------
input_table = Table(title="Student Input Data")

input_table.add_column("Feature", style="cyan")
input_table.add_column("Value", style="magenta")

input_table.add_row("CGPA", str(cgpa))
input_table.add_row("Internships", str(internships))
input_table.add_row("Projects", str(projects))
input_table.add_row("Aptitude Score", str(aptitude))
input_table.add_row("Communication Skills", str(communication))
input_table.add_row("Technical Skills", str(technical))

console.print(input_table)

# -------------------- FINAL RESULT --------------------
if result[0] == 1:
    console.print(Panel("STUDENT IS LIKELY TO BE PLACED", style="bold green"))
else:
    console.print(Panel("STUDENT IS NOT LIKELY TO BE PLACED", style="bold red"))