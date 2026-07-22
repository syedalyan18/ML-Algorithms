from sklearn.metrics import accuracy_score,classification_report
import numpy as np
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer

data=load_breast_cancer()
X,Y=data.data,data.target

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

print("Features : ",data.feature_names)
print("classes : ",data.target_names)

rf_model=RandomForestClassifier()
rf_model.fit(X_train,Y_train)

y_pred=rf_model.predict(X_test)

accuracy=accuracy_score(Y_test,y_pred)
print("Accuracy : ",accuracy)

classification_report=classification_report(Y_test,y_pred)
print("Classification Report : ",classification_report)

param_grid = {
    'n_estimators':[50,100,200],
    'max_depth':[None,50,100],
    'max_features':['sqrt','log2',None]
}

grid_search=GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

grid_search.fit(X_train,Y_train)

print(f"Best Parameters : {grid_search.best_params_}")
print(f"Best Cross-Validation Accuracy : {grid_search.best_score_}")
