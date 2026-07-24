import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report,roc_auc_score
from imblearn.over_sampling import SMOTE

url="https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df=pd.read_csv(url)

print("Dataset Info  : \n",df.info())

print("Class Distribution: ",df["Class"].value_counts())

X=df.drop(columns=['class'])
Y=df['Class']

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

rf_model=RandomForestClassifier(random_state=42,class_weight="balanced")
rf_model.fit(X_train,Y_train)

y_pred=rf_model.predict(X_test)

print("Classification Report : ",classification_report(Y_test,y_pred))

ruc_accuracy=roc_auc_score(Y_test,rf_model.predict_proba(X_test)[:,1])
print(f"Ruc-Accuracy Score : {ruc_accuracy:.2f}")


smote=SMOTE(random_state=42)
X_resampled,Y_resampled = smote._fit_resample(X_train,Y_train)

print("Class Distribution After SMOTE : ")
print(pd.series(Y_resampled).value_counts())

rf_model_smote=RandomForestClassifier(random_state=42)
rf_model_smote.fit(X_resampled,Y_resampled)

y_pred_smote=rf_model_smote.predict(X_test)

print("Classification Report (SMOTE) : ",classification_report(Y_test,y_pred_smote))

ruc_accuracy_smote=roc_auc_score(Y_test,rf_model_smote.predict_proba(X_test)[:,1])
print(f"Ruc-Accuracy Score (SMOTE): {ruc_accuracy_smote:.2f}")
