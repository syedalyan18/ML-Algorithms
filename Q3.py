from sklearn.metrics import accuracy_score,classification_report
import numpy as np
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier,RandomForestClassifier
from sklearn.datasets import load_breast_cancer

data=load_breast_cancer()
X,Y=data.data,data.target

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

print("Features : ",data.feature_names)
print("Classes : ",data.target_names)

model_gb=GradientBoostingClassifier(random_state=42)
model_gb.fit(X_train,Y_train)

Y_pred_gb=model_gb.predict(X_test)

accuracy_gb=accuracy_score(Y_test,Y_pred_gb)
print(f"Gradient Boosting Accuracy : {accuracy_gb:.2f}")
print("\n Classification Report :\n ",classification_report(Y_test,Y_pred_gb))


param_grid = {
    'learning_rate':[0.01,0.1,0.2],
    'n_estimators':[50,100,200],
    'max_depth':[3,5,7]
}
grid_search=GridSearchCV(
    estimator=GradientBoostingClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

grid_search.fit(X_train,Y_train)

print(f"Best Parameters : {grid_search.best_params_}")
print(f"Best Cross-Validation Accuracy : {grid_search.best_score_}")


model_rf=RandomForestClassifier(random_state=42)
model_rf.fit(X_train,Y_train)

Y_pred_rf=model_rf.predict(X_test)

accuracy_rf=accuracy_score(Y_test,Y_pred_rf)
print(f"Random Forest Accuracy : {accuracy_rf}:.2f")
print("\n Classification Report :\n ",classification_report(Y_test,Y_pred_rf))