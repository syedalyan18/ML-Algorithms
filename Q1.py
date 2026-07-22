import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score

data=load_iris()
X,Y=data.data,data.target

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.fit_transform(X_test)

log_model=LogisticRegression()
dt_model=DecisionTreeClassifier()
knn_model=KNeighborsClassifier()

log_model.fit(X_train,Y_train)
dt_model.fit(X_train,Y_train)
knn_model.fit(X_train,Y_train)

ensemble_model=VotingClassifier(
    estimators=[
       ( 'log_reg',log_model),
       ( 'decision_tree',dt_model),
        ('knn_model',knn_model)
    ],
    voting='hard'
)


ensemble_model.fit(X_train,Y_train)

y_pred_ensemble=ensemble_model.predict(X_test)

accuracy=accuracy_score(Y_test,y_pred_ensemble)
print(f"Ensemble Model Accuracy :{accuracy:.2f}")

y_pred_log=log_model.predict(X_test)
y_pred_dt=dt_model.predict(X_test)
y_pred_knn=knn_model.predict(X_test)

print(f"Log Model Accuracy :{accuracy_score(Y_test,y_pred_log):.2f}")
print(f"Decison Tree Model Accuracy :{accuracy_score(Y_test,y_pred_dt):.2f}")
print(f"K-NN Model Accuracy :{accuracy_score(Y_test,y_pred_knn):.2f}")