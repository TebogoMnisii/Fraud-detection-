#core
import numpy as np
import pandas as pd

# visualization
import matplotlib.pyplot as plt
import seaborn as sns

#ML
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report,confusion_matrix,roc_auc_score,roc_curve)

#imbalanced data

df = pd.read_csv("Creditcard.csv")


df['Class'].value_counts(normalize=True)

sns.countplot(x='Class', data = df)
plt.title("Fraud vs Normal Transaction")
plt.show()

sns.boxenplot(x='Class', y='Amount',data = df)
plt.title("Transaction Amount vs Fraud")
plt.show()

x = df.drop('Class',axis = 1)
y = df['Class']

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size= 0.3,random_state=42,stratify=y)
Scaler = StandardScaler()
x_train['Amount'] = Scaler.fit_transform(x_train[['Amount']])
x_test['Amount']= Scaler.fit_transform(x_test[['Amount']])

log_model = LogisticRegression(
    max_iter=1000,
    solver="saga",
    class_weight={0:1,1:50}
)
log_model.fit(x_train,y_train)

y_pred_log = log_model.predict(x_test)
y_prob_log = log_model.predict_proba(x_test)[:,1]

print(classification_report(y_test,y_pred_log))
roc_auc_score(y_test,y_prob_log)
rf_model= RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight={0:1, 1:50}
)
rf_model.fit(x_train,y_train)


y_pred_rf = rf_model.predict(x_test)
y_prob_rf = rf_model.predict_proba(x_test)[:,1]

print(classification_report(y_test,y_pred_rf))
roc_auc_score(y_test,y_prob_rf)

y_prob = 

cm = confusion_matrix(y_test,y_pred_rf)

sns.heatmap(cm,annot=True,fmt='d',cmap='Blues')
plt.title("Confusion Matrix - My fraud Detection Model")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

importances = rf_model.feature_importances_
pd.Series(importances, index= x.columns).sort_values(ascending=False).head(10)

results = x_test.copy()
results['Actual']=y_test.values
results['Fraud_Probility'] = y_prob