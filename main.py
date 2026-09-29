import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# read dataset
datas = pd.read_csv('diabetes_binary_health_indicators_BRFSS2015.csv')

# create data frames 
target = datas.iloc[:,0].values
definitive = datas.iloc[:,1:].values

# split the datas into train and test 
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(target,definitive,test_size=0.33,random_state=0)

