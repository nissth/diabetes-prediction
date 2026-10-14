import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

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
    plt.show()

# read dataset
datas = pd.read_csv('diabetes_binary_health_indicators_BRFSS2015.csv')

# print(datas.describe())
# datas.info()

plot_correlation_heatmap(datas)

# print(datas.isna().sum()) # null value count is equal to 0

# create data frames 
definitive = datas.iloc[:,1:]
target = datas.iloc[:,0]

# print(definitive.head())
# print(target.head())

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
lr = LogisticRegression()
lr.fit(x_train_selected,y_train)

lr_pred = lr.predict(x_test_selected)

print("Linear Regression")
print_metrics(y_test,lr_pred)

# decision tree
from sklearn.tree import DecisionTreeClassifier
dt = DecisionTreeClassifier(random_state=0)
dt.fit(x_train_selected,y_train)

dt_pred = dt.predict(x_test_selected)

print("Decision Tree")
print_metrics(y_test,dt_pred)

# support vector machine (SVM)
from sklearn.svm import LinearSVC
svm_model = LinearSVC(random_state=0)
svm_model.fit(x_train_selected, y_train)

svm_pred = svm_model.predict(x_test_selected)

print("Support Vector Machine")
print_metrics(y_test,svm_pred)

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


# polynomial regression
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2, include_bias=False)
x_train_poly = poly.fit_transform(x_train_selected)
x_test_poly = poly.transform(x_test_selected)

poly_lr = LogisticRegression(max_iter=1000)
poly_lr.fit(x_train_poly, y_train)

poly_pred = poly_lr.predict(x_test_poly)

print("Polynomial Logistic Regression")
print_metrics(y_test,poly_pred)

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

# k-fold cross validation
from sklearn.model_selection import cross_val_score
cvs = cross_val_score(estimator= rf, X=x_train_selected, y=y_train, cv=5, scoring='accuracy') 
# cv = cross-validation splitting strategy
print(f"K-Fold Cross Validation Accuracy: {cvs.mean() * 100:.2f}%")
print(f"K-Fold Standart Deviation: {cvs.std():.4f}")

# --------------------------------------------------

# Linear Regression Model Accuracy: 86.33%
# Decision Tree Model Accuracy: 79.49%
# Support Vector Machine Accuracy: 86.17%
# Random Forest Model Accuracy: 86.37%
# Polynomial Logistic Regression Accuracy: 86.64%
# XGBoost Accuracy: 86.39%
# Voting Classifier Accuracy: 86.31% (lr,svm,rf - hard)
# K-Fold Cross Validation Accuracy: 86.62%

# --------------------------------------------------

# roc curve, auc
from sklearn.metrics import roc_curve, auc
models_for_roc = {
    'Polynomial LR': poly_lr,
    'XGBoost': xgb,
    'Random Forest': rf,
    'Logistic Regression': lr
}
plt.figure(figsize=(9, 7))
for name, model in models_for_roc.items():
    if name == 'Polynomial LR':
        y_prob = model.predict_proba(x_test_poly)[:, 1]
    else:
        y_prob = model.predict_proba(x_test_selected)[:, 1]
        
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})', linewidth=2)

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Guess (AUC = 0.500)')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (FPR)', fontsize=12)
plt.ylabel('True Positive Rate (TPR)', fontsize=12)
plt.title('ROC Curve Comparsion of Most Succesful Models', fontsize=14)
plt.legend(loc="lower right", fontsize=11)
plt.grid(True)
plt.show()

# accuracy comparision
model_names = ['Log. Reg.', 'Decision Tree', 'SVM', 'Random Forest', 'Poly. LR', 'XGBoost', 'Voting Clf']
accuracies = [86.33, 79.49, 86.17, 86.37, 86.64, 86.39, 86.31]

plt.figure(figsize=(10, 6))
barplot = sns.barplot(x=model_names, y=accuracies, palette='viridis')

plt.title('Model Comparision - Accuracy', fontsize=14)
plt.xlabel('Models', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.ylim([75, 90])

for p in barplot.patches:
    barplot.annotate(f"%{p.get_height():.2f}", 
                     (p.get_x() + p.get_width() / 2., p.get_height()), 
                     ha='center', va='center', 
                     xytext=(0, 8), 
                     textcoords='offset points', fontsize=10)

plt.xticks(rotation=15)
plt.tight_layout()
plt.show()