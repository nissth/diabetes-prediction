import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix

def print_confusion_matrix(x,y):
    cm = confusion_matrix(x,y)
    print("Confusion Matrix: ")
    print(cm)

# read dataset
datas = pd.read_csv('diabetes_binary_health_indicators_BRFSS2015.csv')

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
selected = SelectKBest(score_func=f_classif, k='all')
selected.fit_transform(x_train,y_train)
# print(selected.get_support())
# print(selected.pvalues_)
# print(selected.scores_)

x_train_selected = selected.fit_transform(x_train, y_train)
x_test_selected = selected.transform(x_test)

# logistic regression
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression()
lr.fit(x_train_selected,y_train)

lr_pred = lr.predict(x_test_selected)

# accuracy score
lr_accuracy = accuracy_score(y_test,lr_pred) * 100
print(f"Linear Regression Model Accuracy: {lr_accuracy:.2f}%")

# confusion matrix
print_confusion_matrix(y_test,lr_pred)

# classification report
from sklearn.metrics import classification_report
print(classification_report(y_test,lr_pred))

# decision tree
from sklearn.tree import DecisionTreeClassifier
dt = DecisionTreeClassifier(random_state=0)
dt.fit(x_train_selected,y_train)

dt_pred = dt.predict(x_test_selected)

dt_accuracy = accuracy_score(y_test,dt_pred) * 100
print(f"Decision Tree Model Accuracy: {dt_accuracy:.2f}%")

print_confusion_matrix(y_test,dt_pred)
print(classification_report(y_test,dt_pred))

# support vector machine (SVM)
from sklearn.svm import LinearSVC
svm_model = LinearSVC(random_state=0)
svm_model.fit(x_train_selected, y_train)

svm_pred = svm_model.predict(x_test_selected)

svm_accuracy = accuracy_score(y_test, svm_pred) * 100
print(f"Support Vector Machine Accuracy: {svm_accuracy:.2f}%")

print_confusion_matrix(y_test,svm_pred)
print(classification_report(y_test,svm_pred))

# random forest
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=100,random_state=0,criterion='entropy')
rf.fit(x_train_selected, y_train)

rf_pred = rf.predict(x_test_selected)

rf_accuracy = accuracy_score(y_test, rf_pred) * 100
print(f"Random Forest Model Accuracy: {rf_accuracy:.2f}%")

print_confusion_matrix(y_test,rf_pred)
print(classification_report(y_test,rf_pred))

"""
from sklearn.model_selection import GridSearchCV
params = [{'n_estimators': [50], 'criterion' : ['entropy']},
          {'n_estimators': [100], 'criterion' : ['entropy']},
          {'n_estimators': [200], 'criterion' : ['entropy']}
    ]
gs = GridSearchCV(estimator=rf, param_grid=params, scoring='accuracy', cv=10, n_jobs=-1)

grid_search = gs.fit(x_train,y_train)
bestresult = grid_search.best_score_
bestparameters = grid_search.best_params_

print(bestresult)
print(bestparameters)

"""

# polynomial regression
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2, include_bias=False)
x_train_poly = poly.fit_transform(x_train_selected)
x_test_poly = poly.transform(x_test_selected)

poly_lr = LogisticRegression(max_iter=1000)
poly_lr.fit(x_train_poly, y_train)

poly_pred = poly_lr.predict(x_test_poly)

poly_accuracy = accuracy_score(y_test, poly_pred) * 100
print(f"Polynomial Logistic Regression Accuracy: {poly_accuracy:.2f}%")

print_confusion_matrix(y_test,poly_pred)
print(classification_report(y_test,poly_pred))

# from xgboost import XGBClassifier

from sklearn.ensemble import VotingClassifier
voting_clf = VotingClassifier(
    estimators=[
        ('lr', lr),
        ('rf', rf),
        ('svm', svm_model)], 
    voting='hard')
voting_clf.fit(x_train_selected, y_train)
v_pred = voting_clf.predict(x_test_selected)
print(f"Voting Classifier Accuracy: {accuracy_score(y_test, v_pred) * 100:.2f}%")

print_confusion_matrix(y_test,v_pred)
print(classification_report(y_test,v_pred))


# --------------------------------------------------

# Linear Regression Model Accuracy: 86.32%
# Decision Tree Model Accuracy: 79.46%
# Support Vector Machine Accuracy: 86.17%
# Random Forest Model Accuracy: 85.90%
# Polynomial Logistic Regression Accuracy: 86.63%
# Voting Classifier Accuracy: 86.38% (lr,svm,rf - hard)

# --------------------------------------------------