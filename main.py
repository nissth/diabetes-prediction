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

#sns.pairplot(datas,hue = "Diabetes_binary")
#plt.show()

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
rf = RandomForestClassifier(n_estimators=100,random_state=0,criterion='entropy')
rf.fit(x_train_selected, y_train)

rf_pred = rf.predict(x_test_selected)

print("Random Forest")
print_metrics(y_test,rf_pred)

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

-----------------------------------------------------------------------------------------------

# grid search, parameter optimization and model selection
# parameters
p = [{'C':[1,2,3,4,5], 'kernel': ['linear']},
     {'C': [1,10,100,1000], 'kernel':['rbf'], 'gamma':[1,0.5,0.1,0.01,0.001]}]

from sklearn.model_selection import GridSearchCV
gs = GridSearchCV(estimator=classifier, param_grid=p, scoring='accuracy', cv=10, n_jobs=-1)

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

print("Polynomial Logistic Regression")
print_metrics(y_test,poly_pred)

"""
from xgboost import XGBClassifier
xgb = XGBClassifier()
xgb.fit(x_train_selected,y_train)

xgb_pred = xgb.predict(x_test_selected)

print("XGBoost")
print_metrics(y_test,xgb_pred)

"""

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

# --------------------------------------------------

# Linear Regression Model Accuracy: 86.32%
# Decision Tree Model Accuracy: 79.46%
# Support Vector Machine Accuracy: 86.17%
# Random Forest Model Accuracy: 85.90%
# Polynomial Logistic Regression Accuracy: 86.63%
# Voting Classifier Accuracy: 86.38% (lr,svm,rf - hard)

# --------------------------------------------------


"""
# k-fold cross validation
from sklearn.model_selection import cross_val_score
cvs = cross_val_score(estimator= classifier, X=x_train, y=y_train, cv=4) 
# cv = cross-validation splitting strategy, in tis example dataset splits into 4 parts
print(cvs.mean())
print(cvs.std())


from sklearn.model_selection import KFold
"""