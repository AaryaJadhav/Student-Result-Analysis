#!/usr/bin/env python
# coding: utf-8

# # Predicting Student Outcomes: Random Forest vs KNN
# 
# This notebook compares **Random Forest** and **K-Nearest Neighbours (KNN)** on two education datasets:
# 
# 1. **Predict Students' Dropout and Academic Success** (UCI) — 3-class target: `Dropout`, `Enrolled`, `Graduate`
# 2. **Student Performance** (UCI, Math course) — recoded to a binary `Pass`/`Fail` target (`G3 >= 10`)
# 
# Random Forest is used because it has not been used in earlier work (previously Decision Tree and KNN were used), satisfying the requirement that at least one algorithm differ. KNN is retained for comparison.
# 

# In[5]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report,
                              roc_auc_score)
import matplotlib.pyplot as plt

RANDOM_STATE = 42
pd.set_option("display.max_columns", 50)


# ## 1. Dataset 1 — Dropout and Academic Success
# 
# Load the data and take a first look at its shape and target balance.

# In[41]:


df1 = pd.read_csv("Student_Dropout_Success.csv", sep=";")

print("Shape:", df1.shape)
df1.head()


# In[42]:


df1["Target"].value_counts()


# ### 1.1 Preprocessing
# 
# All predictors are already numeric/coded in this dataset, so no one-hot encoding is required. We encode the target labels and do a stratified 75/25 train/test split.

# In[43]:


X1 = df1.drop(columns=["Target"])
y1_raw = df1["Target"]

le1 = LabelEncoder()
y1 = le1.fit_transform(y1_raw)
print("Classes:", list(le1.classes_))

X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.25, random_state=RANDOM_STATE, stratify=y1)
print("Train/test sizes:", X1_train.shape, X1_test.shape)


# ### 1.2 Train Random Forest and KNN
# 
# Random Forest is trained on the raw (unscaled) features since tree splits are scale-invariant. KNN is distance-based, so features are standardised first. `class_weight="balanced"` is used for Random Forest to offset the class imbalance (Enrolled is under-represented).

# In[44]:


rf1 = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, class_weight="balanced")
rf1.fit(X1_train, y1_train)
rf1_pred = rf1.predict(X1_test)

scaler1 = StandardScaler()
X1_train_s = scaler1.fit_transform(X1_train)
X1_test_s = scaler1.transform(X1_test)

knn1 = KNeighborsClassifier(n_neighbors=15)
knn1.fit(X1_train_s, y1_train)
knn1_pred = knn1.predict(X1_test_s)
print("Models trained.")


# ### 1.3 Evaluation

# In[45]:


def report(name, y_true, y_pred, classes):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"--- {name} ---")
    print(f"Accuracy: {acc:.4f}  Macro-Precision: {prec:.4f}  Macro-Recall: {rec:.4f}  Macro-F1: {f1:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=classes, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true, y_pred))
    print()
    return acc, prec, rec, f1

r_rf1  = report("Dataset 1 - Random Forest", y1_test, rf1_pred, le1.classes_)
r_knn1 = report("Dataset 1 - KNN (k=15)",    y1_test, knn1_pred, le1.classes_)


# ### 1.4 Feature importance (Random Forest)

# In[46]:


importances1 = pd.Series(rf1.feature_importances_, index=X1.columns).sort_values(ascending=False)
importances1.head(10)


# In[47]:


fig, ax = plt.subplots(figsize=(8,5))
importances1.head(10).sort_values().plot(kind="barh", ax=ax)
ax.set_title("Dataset 1: Top 10 Random Forest Feature Importances")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.show()


# In[54]:


from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import matplotlib.pyplot as plt

rf1 = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

rf1.fit(X1_train, y1_train)

importance1 = pd.Series(
    rf1.feature_importances_,
    index=X1.columns
).sort_values(ascending=False)

# Display top 10
print(importance1.head(10))

# Plot
importance1.head(10).sort_values().plot(
    kind="barh",
    figsize=(9, 6)
)

plt.title("Dataset 1: Top 10 Random Forest Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()

# Save for Overleaf
plt.savefig(
    "feature_importance_dataset1.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# **Insight:** in-course academic performance (units approved and grades in semesters 1–2) dominates the model, far ahead of demographic or family-background variables such as nationality or parents' occupation. Dropout risk is best flagged using *early in-semester performance*, not enrolment-time profile data.

# ## 2. Dataset 2 — Student Performance (Math)
# 
# Load the data and recode the target to binary Pass/Fail.

# In[60]:


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import os

folder = r"C:\Users\Aarya Jadhav\Downloads"

student_path = None

for root, dirs, files in os.walk(folder):
    for file in files:
        if file.lower() == "student-mat.csv":
            student_path = os.path.join(root, file)
            print("Found:", student_path)

if student_path is None:
    print("student-mat.csv was not found")
else:
    student = pd.read_csv(student_path, sep=";")

    print("Shape:", student.shape)

    # Create Pass/Fail target
    student["pass"] = (student["G3"] >= 10).astype(int)

    # Predictors and target
    X_student = student.drop(columns=["G3", "pass"])
    y_student = student["pass"]

    # Convert categorical columns
    X_student = pd.get_dummies(X_student, drop_first=True)

    # Split
    X_student_train, X_student_test, y_student_train, y_student_test = train_test_split(
        X_student,
        y_student,
        test_size=0.25,
        random_state=42,
        stratify=y_student
    )

    # Random Forest
    rf_student = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )

    rf_student.fit(X_student_train, y_student_train)

    # Feature importance
    student_importance = pd.Series(
        rf_student.feature_importances_,
        index=X_student.columns
    ).sort_values(ascending=False)

    print(student_importance.head(10))

    student_importance.head(10).sort_values().plot(
        kind="barh",
        figsize=(9, 6)
    )

    plt.title("Student Performance: Top 10 Random Forest Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()

    plt.savefig(
        "feature_importance_student_performance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# In[35]:


from sklearn.model_selection import train_test_split

X2 = df2.drop(columns=["Target"])
y2 = df2["Target"]

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2,
    y2,
    test_size=0.25,
    random_state=42,
    stratify=y2
)

print("Training shape:", X2_train.shape)
print("Testing shape:", X2_test.shape)


# ### 2.1 Preprocessing
# 
# Categorical columns are one-hot encoded. `G3` and the derived `pass` column are excluded from the feature set.

# In[36]:


from sklearn.ensemble import RandomForestClassifier

rf2 = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

rf2.fit(X2_train, y2_train)

rf2_pred = rf2.predict(X2_test)
rf2_proba = rf2.predict_proba(X2_test)

print("Classes:", rf2.classes_)
print("Probability shape:", rf2_proba.shape)


# ### 2.2 Train Random Forest and KNN

# In[55]:


# Dataset 2 - Random Forest Feature Importance

importance2 = pd.Series(
    rf2.feature_importances_,
    index=X2.columns
).sort_values(ascending=False)

# Display top 10 values
print(importance2.head(10))

# Plot
importance2.head(10).sort_values().plot(
    kind="barh",
    figsize=(9, 6)
)

plt.title("Dataset 2: Top 10 Random Forest Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()

# Save for Overleaf
plt.savefig(
    "feature_importance_dataset2.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ### 2.3 Evaluation

# In[38]:


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

def report_multi(name, y_true, y_pred, y_proba, classes):
    acc = accuracy_score(y_true, y_pred)

    prec = precision_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    rec = recall_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    auc = roc_auc_score(
        y_true,
        y_proba,
        multi_class="ovr",
        average="macro",
        labels=classes
    )

    print(f"--- {name} ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro Precision: {prec:.4f}")
    print(f"Macro Recall: {rec:.4f}")
    print(f"Macro F1: {f1:.4f}")
    print(f"Macro ROC-AUC: {auc:.4f}\n")

    print("Classification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=classes,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=classes))

    return acc, prec, rec, f1, auc


# In[39]:


from sklearn.ensemble import RandomForestClassifier

rf2 = RandomForestClassifier(
    n_estimators=300,
    random_state=RANDOM_STATE,
    class_weight="balanced"
)

rf2.fit(X2_train, y2_train)

rf2_pred = rf2.predict(X2_test)

# IMPORTANT: keep probabilities for ALL 3 classes
rf2_proba = rf2.predict_proba(X2_test)

print("Classes:", rf2.classes_)
print("Probability shape:", rf2_proba.shape)


# ### 2.4 Feature importance (Random Forest)

# In[32]:


importances2 = pd.Series(rf2.feature_importances_, index=X2.columns).sort_values(ascending=False)
importances2.head(10)


# **Insight:** prior-period grades (`G1`, `G2`) account for over half the Random Forest's decision-making — expected, since academic performance is highly autocorrelated. Behind those, `failures` and `absences` are the next most useful signals, ahead of any purely demographic variable.

# ## 3. Comparing the Two Algorithms
# 
# | Dataset | Model | Accuracy | Macro/Std Precision | Macro/Std Recall | Macro/Std F1 |
# |---|---|---|---|---|---|
# | Dropout (3-class) | Random Forest | 0.773 | 0.730 | 0.687 | 0.700 |
# | Dropout (3-class) | KNN | 0.696 | 0.638 | 0.583 | 0.589 |
# | Student Performance (binary) | Random Forest | 0.879 | 0.950 | 0.864 | 0.905 |
# | Student Performance (binary) | KNN | 0.717 | 0.707 | 0.985 | 0.823 |
# 
# **Why Random Forest outperformed KNN on both datasets:**
# - Both datasets mix continuous and ordinal/categorical features on different scales, and contain several weakly-informative features (e.g. nationality, parents' occupation codes). These dilute KNN's distance calculation ("curse of dimensionality"), while Random Forest is unaffected since each split picks only the most informative feature.
# - Random Forest naturally captures non-linear feature interactions (e.g. "low grade AND high absences") that a distance-based method cannot represent well.
# - Random Forest's feature importances give an interpretable explanation for its predictions — valuable in an education context where a teacher or advisor needs to act on the output. KNN offers no equivalent explanation, only "which students are similar."
# 
# **Where KNN still has value:** KNN is conceptually simple because predictions are based on students with similar characteristics. However, on the Student Performance dataset, its high recall (0.985) for the Pass class should be interpreted cautiously. The model predicts Pass for most students and consequently identifies only 6 of the 33 students who actually fail. In comparison, Random Forest correctly identifies 30 of the 33 failing students. Therefore, Random Forest is considerably more useful for identifying students who may require academic intervention.
# 

# 
#  ## 4.What the Results Mean Overall
# 
# 
# Accuracy, precision, recall, F1-score and confusion matrices were used to evaluate the classification models. Accuracy measures the overall proportion of correct predictions, but it can be misleading when outcome classes are imbalanced. Therefore, precision and recall were also considered. Precision measures how reliably a predicted class is correct, while recall measures the model's ability to identify students belonging to each outcome class. Recall is particularly important when identifying students at risk of academic failure or dropout, since failing to identify an at-risk student may prevent timely intervention. F1-score provides a balanced measure of precision and recall, making it useful for comparing models when class distributions are uneven. Macro-averaged F1-score was used for multiclass evaluation because it gives equal importance to Dropout, Enrolled and Graduate students regardless of class size. Confusion matrices were additionally examined to identify which student outcomes were most frequently misclassified. For the binary pass/fail dataset, ROC-AUC was also used to assess the model's ability to distinguish between the two outcome classes across different classification thresholds.

# In[ ]:




