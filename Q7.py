import pandas as pd
from sklearn.preprocessing import LabelEncoder,StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report,roc_auc_score

df=pd.read_csv("Telco-Customer-Churn.csv")

print("Dataset Info : \n",df.info())
print("Class Distribution :\n",df['churn'].value_counts())
print("Sample Data : \n",df.head())

df['TotalCharges']=pd.to_numeric(df['TotalCharges'],errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].median(),inplace=True)

label_encoder=LabelEncoder()
for column in df.select_dtypes(include=['object']).columns():
    if column!='Churn':
       df[column]=label_encoder.fit_transform(df[column])

df['Churn']=label_encoder.fit_transform(df['Churn'])

scaler=StandardScaler()
numerical_features=['Tenure','MonthlyCharges','TotalCharge']

df['TotalCharges']=scaler.fit_transform(df['TotalCharges'])

X=df.drop(columns='Churn')
Y=df['Churn']

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

smote=SMOTE(random_state=42)
X_train_resampled,Y_train_resampled=smote._fit_resample(X_train,Y_train)


print("\n Class Distribution After SMOTE : \n")
print(pd.series(Y_train_resampled).value_counts())


# Random Foreest Classsifier

rf_model=RandomForestClassifier(random_state=42)
rf_model.fit(X_train_resampled,Y_train_resampled)

y_pred_rf=rf_model.predict(X_test)
roc_auc_rf=roc_auc_score(Y_test,rf_model.predict_proba(X_test)[:,1])


# XGBoost Classifier

xgb_model=XGBClassifier(random_state=42)
xgb_model.fit(X_train_resampled,Y_train_resampled)

y_pred_xgb=xgb_model.predict(X_test)
roc_auc_xgb=roc_auc_score(Y_test,xgb_model.predict_proba(X_test)[:,1])

# LightGBM Classifier

lgb_model=LGBMClassifier(random_state=42)
lgb_model.fit(X_train_resampled,Y_train_resampled)

y_pred_lgb=lgb_model.predict(X_test)
roc_auc_lgb=roc_auc_score(Y_test,lgb_model.predict_proba(X_test)[:,1])


# Classification Reports of all Classifiers

print("\n Random Forest Report : \n",classification_report(Y_test,y_pred_rf))
print("\n XGBoost Report : \n",classification_report(Y_test,y_pred_xgb))
print("\n LGB Report : \n",classification_report(Y_test,y_pred_lgb))

# Roc-Auc-Scores 

print("\n Roc-Auc-Scores : \n")
print(f"Random_Forest : {roc_auc_rf:.2f}")
print(f"XGBoost : {roc_auc_xgb:.2f}")
print(f"LightGBM : {roc_auc_lgb:.2f}")