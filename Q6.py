import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report,roc_auc_score

url="https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df=pd.read_csv(url)

print("Dataset Info  : \n",df.info())

print("Classes : ",df["Class"].value_counts())

X=df.drop(columns=['class'])
Y=df['Class']

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)


