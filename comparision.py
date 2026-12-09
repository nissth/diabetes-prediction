import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

os.makedirs("comparison_graphs", exist_ok=True)

def print_metrics(x,y):
    # accuracy score
    accuracy = accuracy_score(x,y) * 100
    print(f"Model Accuracy: {accuracy:.2f}%")

    # confusion matrix
    cm = confusion_matrix(x,y)
    print("Confusion Matrix: ")
    print(cm)

    # classification report
    print(classification_report(x,y))

def plot_correlation_heatmap(x):
    corr = x.corr()
    plt.figure(figsize=(10,10))
    sns.heatmap(corr, annot=True, fmt=".2f")
    plt.title("Correlation of Features")
    plt.savefig("comparison_graphs/correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.show(block=False)

# read dataset
datas = pd.read_csv('diabetes_binary_health_indicators_BRFSS2015.csv')

# print(datas.describe())
# datas.info()
# Diabetes_binary:
# 0.0    218334
# 1.0     35346

plot_correlation_heatmap(datas)

# print(datas.isna().sum()) # null value count is equal to 0

# create data frames
definitive = datas.iloc[:,1:]
target = datas.iloc[:,0]

# print(definitive.head())
# print(target.head())

# Class Distribution
plt.figure(figsize=(7, 5))
ax = sns.countplot(x=target, hue=target, palette="viridis", legend=False)
plt.xticks([0, 1], ["No Diabetes", "Diabetes"])
plt.xlabel("Diabetes Status")
plt.ylabel("Number of Samples")
plt.title("Class Distribution in Dataset")

for container in ax.containers:
    ax.bar_label(container, fmt="%d")

plt.tight_layout()
plt.savefig("comparison_graphs/class_distribution.png", dpi=300, bbox_inches="tight")
plt.show(block=False)

# split the datas into train and test
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(definitive,target,test_size=0.33,random_state=0)

# standardization
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

from sklearn.feature_selection import SelectKBest, f_classif
selected = SelectKBest(score_func=f_classif, k=20) #AnyHealthcare not used for training
selected.fit_transform(x_train,y_train)
print(selected.get_support())
print(selected.pvalues_)
# print(selected.scores_)

x_train_selected = selected.fit_transform(x_train, y_train)
x_test_selected = selected.transform(x_test)

# logistic regression
from sklearn.linear_model import LogisticRegression

# normal logistic regression
lr = LogisticRegression(max_iter=1000)
lr.fit(x_train_selected,y_train)

lr_pred = lr.predict(x_test_selected)

print("Logistic Regression (Normal)")
print_metrics(y_test,lr_pred)

# balanced logistic regression
lr_balanced = LogisticRegression(class_weight="balanced", max_iter=1000)
lr_balanced.fit(x_train_selected, y_train)

lr_balanced_pred = lr_balanced.predict(x_test_selected)

print("Logistic Regression (Balanced)")
print_metrics(y_test, lr_balanced_pred)

# decision tree
from sklearn.tree import DecisionTreeClassifier
dt = DecisionTreeClassifier(random_state=0)
dt.fit(x_train_selected,y_train)

dt_pred = dt.predict(x_test_selected)

print("Decision Tree")
print_metrics(y_test,dt_pred)

# balanced decision tree
dt_balanced = DecisionTreeClassifier(random_state=0, class_weight="balanced")
dt_balanced.fit(x_train_selected, y_train)

dt_balanced_pred = dt_balanced.predict(x_test_selected)

print("Decision Tree (Balanced)")
print_metrics(y_test, dt_balanced_pred)

# support vector machine (SVM)
from sklearn.svm import LinearSVC
svm_model = LinearSVC(random_state=0)
svm_model.fit(x_train_selected, y_train)

svm_pred = svm_model.predict(x_test_selected)

print("Support Vector Machine")
print_metrics(y_test,svm_pred)

# balanced support vector machine
svm_balanced = LinearSVC(random_state=0, class_weight="balanced", max_iter=5000)
svm_balanced.fit(x_train_selected, y_train)

svm_balanced_pred = svm_balanced.predict(x_test_selected)

print("Support Vector Machine (Balanced)")
print_metrics(y_test, svm_balanced_pred)

# random forest
from sklearn.ensemble import RandomForestClassifier
rf_base = RandomForestClassifier(random_state=0,criterion='entropy')

from sklearn.model_selection import GridSearchCV
params = [{'n_estimators': [50,100,200], 
            'max_depth' : [10,20]},
    ]
gs = GridSearchCV(estimator=rf_base, param_grid=params, scoring='accuracy', cv=5, n_jobs=-1)

grid_search = gs.fit(x_train_selected,y_train)
bestresult = grid_search.best_score_
bestparameters = grid_search.best_params_

print(bestresult)
print(bestparameters)

rf = grid_search.best_estimator_
rf_pred = rf.predict(x_test_selected)

print("Random Forest")
print_metrics(y_test,rf_pred)

# balanced random forest
rf_balanced_base = RandomForestClassifier(random_state=0, criterion="entropy", class_weight="balanced")

gs_balanced = GridSearchCV(estimator=rf_balanced_base, param_grid=params, scoring="accuracy", cv=5, n_jobs=-1)

gs_balanced.fit(x_train_selected, y_train)

print("Best CV Accuracy (Balanced Random Forest):", gs_balanced.best_score_)
print("Best Parameters (Balanced Random Forest):", gs_balanced.best_params_)

rf_balanced = gs_balanced.best_estimator_
rf_balanced_pred = rf_balanced.predict(x_test_selected)

print("Random Forest (Balanced)")
print_metrics(y_test, rf_balanced_pred)

# polynomial logistic regression
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2, include_bias=False)
x_train_poly = poly.fit_transform(x_train_selected)
x_test_poly = poly.transform(x_test_selected)

poly_lr = LogisticRegression(max_iter=1000)
poly_lr.fit(x_train_poly, y_train)

poly_pred = poly_lr.predict(x_test_poly)

print("Polynomial Logistic Regression")
print_metrics(y_test,poly_pred)

# balanced polynomial logistic regression
poly_lr_balanced = LogisticRegression(class_weight="balanced", max_iter=1000)
poly_lr_balanced.fit(x_train_poly, y_train)
poly_balanced_pred = poly_lr_balanced.predict(x_test_poly)

print("Polynomial Logistic Regression (Balanced)")
print_metrics(y_test, poly_balanced_pred)

# xgboost
from xgboost import XGBClassifier
xgb = XGBClassifier()
xgb.fit(x_train_selected,y_train)

xgb_pred = xgb.predict(x_test_selected)

print("XGBoost")
print_metrics(y_test,xgb_pred)

from sklearn.ensemble import VotingClassifier
voting_clf = VotingClassifier(
    estimators=[
        ('lr', lr),
        ('rf', rf),
        ('svm', svm_model)], 
    voting='hard')
voting_clf.fit(x_train_selected, y_train)
v_pred = voting_clf.predict(x_test_selected)

print("Voting Classifier (lr,svm,rf - hard)")
print_metrics(y_test,v_pred)

# balanced xgboost
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_balanced = XGBClassifier(scale_pos_weight=scale_pos_weight)
xgb_balanced.fit(x_train_selected, y_train)
xgb_balanced_pred = xgb_balanced.predict(x_test_selected)

print("XGBoost (Balanced)")
print_metrics(y_test, xgb_balanced_pred)

# k-fold cross validation
from sklearn.model_selection import cross_val_score
cvs = cross_val_score(estimator= rf, X=x_train_selected, y=y_train, cv=5, scoring='accuracy') 
# cv = cross-validation splitting strategy
print(f"K-Fold Cross Validation Accuracy: {cvs.mean() * 100:.2f}%")
print(f"K-Fold Standart Deviation: {cvs.std():.4f}")

# roc curve, auc
from sklearn.metrics import roc_curve, auc
models_for_roc = {
    "Polynomial LR": poly_lr,
    "Polynomial LR (Balanced)": poly_lr_balanced,
    "XGBoost": xgb,
    "XGBoost (Balanced)": xgb_balanced,
    "Random Forest": rf,
    "Random Forest (Balanced)": rf_balanced,
    "Logistic Regression": lr,
    "Logistic Regression (Balanced)": lr_balanced,
}
plt.figure(figsize=(9, 7))
# for name, model in models_for_roc.items():
#    if name == 'Polynomial LR':
#        y_prob = model.predict_proba(x_test_poly)[:, 1]
#    else:
#        y_prob = model.predict_proba(x_test_selected)[:, 1]

#    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
#    roc_auc = auc(fpr, tpr)
#    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})', linewidth=2)

for model_name, model in models_for_roc.items():

    if model_name.startswith("Polynomial LR"):
        X_test = x_test_poly
    else:
        X_test = x_test_selected

    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.3f})")

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Guess (AUC = 0.500)')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (FPR)', fontsize=12)
plt.ylabel('True Positive Rate (TPR)', fontsize=12)
plt.title('ROC Curve Comparsion of Most Succesful Models', fontsize=14)
plt.legend(loc="lower right", fontsize=11)
plt.grid(True)
plt.savefig("comparison_graphs/roc_curve.png", dpi=300, bbox_inches="tight")
plt.show(block=False)

# Model comparison table
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

models = {
    "Logistic Regression": (lr, x_test_selected),
    "Logistic Regression (Balanced)": (lr_balanced, x_test_selected),
    "Decision Tree": (dt, x_test_selected),
    "Decision Tree (Balanced)": (dt_balanced, x_test_selected),
    "SVM": (svm_model, x_test_selected),
    "SVM (Balanced)": (svm_balanced, x_test_selected),
    "Random Forest": (rf, x_test_selected),
    "Random Forest (Balanced)": (rf_balanced, x_test_selected),
    "Polynomial Logistic Regression": (poly_lr, x_test_poly),
    "Polynomial Logistic Regression (Balanced)": (poly_lr_balanced, x_test_poly),
    "XGBoost": (xgb, x_test_selected),
    "XGBoost (Balanced)": (xgb_balanced, x_test_selected),
    "Voting Classifier": (voting_clf, x_test_selected),
}

results = []

for name, (model, X_test) in models.items():
    predictions = model.predict(X_test)

    results.append(
        {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision (Class 1)": precision_score(
                y_test, predictions, pos_label=1, zero_division=0
            ),
            "Recall (Class 1)": recall_score(
                y_test, predictions, pos_label=1, zero_division=0
            ),
            "F1-score (Class 1)": f1_score(
                y_test, predictions, pos_label=1, zero_division=0
            ),
        }
    )

results_df = pd.DataFrame(results)
print(results_df.round(4).to_string(index=False))


# Model comparison graphs

# 1-Accuracy comparison
accuracy_df = results_df.copy()
accuracy_df["Accuracy (%)"] = accuracy_df["Accuracy"] * 100

plt.figure(figsize=(12, 7))
ax = sns.barplot(
    data=accuracy_df,
    x="Accuracy (%)",
    y="Model",
    hue="Model",
    palette="viridis",
    legend=False,
)

plt.title("Model Comparison - Accuracy")
plt.xlabel("Accuracy (%)")
plt.ylabel("Model")
plt.xlim(0, 100)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f%%", padding=3)

plt.tight_layout()
plt.savefig("comparison_graphs/accuracy_comparison.png", dpi=300, bbox_inches="tight")
plt.show(block=False)


# 2-Recall comparison
plt.figure(figsize=(12, 7))
ax = sns.barplot(
    data=results_df,
    x="Recall (Class 1)",
    y="Model",
    hue="Model",
    palette="viridis",
    legend=False,
)

plt.title("Model Comparison - Recall (Diabetes Class)")
plt.xlabel("Recall")
plt.ylabel("Model")
plt.xlim(0, 1)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=3)

plt.tight_layout()
plt.savefig("comparison_graphs/recall_comparison.png", dpi=300, bbox_inches="tight")
plt.show(block=False)


# 3-F1-score comparison
plt.figure(figsize=(12, 7))
ax = sns.barplot(
    data=results_df,
    x="F1-score (Class 1)",
    y="Model",
    hue="Model",
    palette="viridis",
    legend=False,
)

plt.title("Model Comparison - F1-score (Diabetes Class)")
plt.xlabel("F1-score")
plt.ylabel("Model")
plt.xlim(0, 1)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=3)

plt.tight_layout()
plt.savefig("comparison_graphs/f1_score_comparison.png", dpi=300, bbox_inches="tight")
plt.show(block=False)

'''
                          Model  Accuracy  Precision (Class 1)  Recall (Class 1)  F1-score (Class 1)
Logistic Regression (Balanced)    0.7297               0.3147            0.7724              0.4472
      Decision Tree (Balanced)    0.7992               0.2899            0.2889              0.2894
                SVM (Balanced)    0.7255               0.3116            0.7767              0.4447
      Random Forest (Balanced)    0.7980               0.3688            0.6010              0.4571
'''
