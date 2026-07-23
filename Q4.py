from sklearn.metrics import accuracy_score,classification_report
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.datasets import load_breast_cancer
from xgboost import XGBClassifier
from sklearn.ensemble import GradientBoostingClassifier

data=load_breast_cancer()
X,Y=data.data,data.target

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

print("Features : ",data.feature_names)
print("Classes : ",data.target_names)

dtrain=xgb.DMatrix(X_train,label=Y_train)
dtest=xgb.DMatrix(X_test,label=Y_test)

params={
    'objective':'binary:logistic',
    'eval_matric':'logloss',
    'max_depth':3,
    'eta':0.1
}

xgb_model=xgb.train(params, dtrain, num_boost_round=100)

Y_pred=(xgb_model.predict(dtest) > 0.5 ).astype(int)

accuracy=accuracy_score(Y_test,Y_pred)
print(f"Gboost Accuracy : {accuracy:.2f}")

print("\n Classificaton Report : \n",classification_report(Y_test,Y_pred))


param_grid = {
    'learning_rate':[0.01,0.1,0.2],
    'max_depth':[3,5,7],
    'subsample':[0.8,1.0],
    'colsample_bytree':[0.8,1.0]
}

xgb_clf=XGBClassifier(eval_metric='logloss', random_state=42)
grid_search=GridSearchCV(estimator=xgb_clf,param_grid=param_grid,cv=4,scoring='accuracy')

grid_search.fit(X_train,Y_train)

print(f"Best Parameters : {grid_search.best_params_}")
print(f"Best Cross-Validation Accuracy : {grid_search.best_score_:.2f}")

gb_model=GradientBoostingClassifier()
gb_model.fit(X_train,Y_train)

Y_pred_gb=gb_model.predict(X_test)

accuracy_gb=accuracy_score(Y_test,Y_pred_gb)
print(f"Gradient Boosting Accuracy : {accuracy_gb:.2f}")