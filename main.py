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
