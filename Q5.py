import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

url="https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df=pd.read_csv(url)

features=['Pclass','Sex','Age','Fare','Embarked','Survived']
target=['Survived']
df.fillna({'Age':df['Age'].median()},inplace=True)
df.fillna({'Embarked':df['Embarked'].mode()},inplace=True)

label_encoders={}
for col in ['Sex','Embarked']:
    le=LabelEncoder()
    df[col]=le.fit_transform(df[col])
    label_encoders[col]=le

X=df[features]
Y=df[target]

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

print("Training Data Shape : ",X_train.shape)
print("Testing Data Shape : ",X_test.shape)

lgb_model=lgb.LGBMClassifier()
lgb_model.fit(X_train,Y_train)

lgb_pred=lgb_model.predict(X_test)

print(f"LightGBM Accuracy Score : {accuracy_score(Y_test,lgb_pred):.2f}")


cat_features=['Pclass','Sex','Embarked']
cat_model=CatBoostClassifier(cat_features=cat_features,verbose=0)
cat_model.fit(X_train,Y_train)

cat_model_pred=cat_model.predict(X_test)

accuracy_score_cat_model=accuracy_score(Y_test,cat_model_pred)

print(f"CatBoost Accuracy : {accuracy_score_cat_model:.2f}")


xgb_model=XGBClassifier(eval_metric='logloss')
xgb_model.fit(X_train,Y_train)
xgb_pred=xgb_model.predict(X_test)

accuracy_xgb=accuracy_score(Y_test,xgb_pred)
print(f"XGBoost Accuracy : {accuracy_xgb:.2f}")

cat_model_native=CatBoostClassifier(cat_features=['Sex','Embarked'],verbose=0)
cat_model_native.fit(X_train,Y_train)
cat_model_native_pred=cat_model_native.predict(X_test)

accuracy_cat_native=accuracy_score(Y_test,cat_model_native_pred)

print(f"Cat Model Native Accuracy : {accuracy_cat_native:.2f}")