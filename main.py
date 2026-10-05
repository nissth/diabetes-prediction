import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

from sklearn.feature_selection import SelectKBest, f_classif
selected = SelectKBest(score_func=f_classif, k="all")
selected.fit_transform(x_train,y_train)
# print(selected.pvalues_)
# print(selected.scores_)

# logistic regression
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression()
lr.fit(x_train,y_train)

lr_pred = lr.predict(x_test)

# accuracy score
from sklearn.metrics import accuracy_score
lr_accuracy = accuracy_score(y_test,lr_pred) * 100
print(f"Linear Regression Model Accuracy: {lr_accuracy:.2f}%\n")

# decision tree
from sklearn.tree import DecisionTreeClassifier
dt = DecisionTreeClassifier(random_state=0)
dt.fit(x_train,y_train)

dt_pred = dt.predict(x_test)

dt_accuracy = accuracy_score(y_test,dt_pred) * 100
print(f"Decision Tree Model Accuracy: {dt_accuracy:.2f}%\n")

# support vector machine (SVM)
from sklearn.svm import LinearSVC
svm_model = LinearSVC(random_state=0)
svm_model.fit(x_train, y_train)

svm_pred = svm_model.predict(x_test)

svm_accuracy = accuracy_score(y_test, svm_pred) * 100
print(f"Support Vector Machine Accuracy: {svm_accuracy:.2f}%\n")

# random forest
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=100,random_state=0,criterion='entropy')
rf.fit(x_train, y_train)

rf_pred = rf.predict(x_test)

rf_accuracy = accuracy_score(y_test, rf_pred) * 100
print(f"Random Forest Model Accuracy: {rf_accuracy:.2f}%\n")

# polynomial regression
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2, include_bias=False)
x_train_poly = poly.fit_transform(x_train)
x_test_poly = poly.transform(x_test)

poly_lr = LogisticRegression(max_iter=1000)
poly_lr.fit(x_train_poly, y_train)

poly_pred = poly_lr.predict(x_test_poly)

poly_accuracy = accuracy_score(y_test, poly_pred) * 100
print(f"Polynomial Logistic Regression Accuracy: {poly_accuracy:.2f}%\n")