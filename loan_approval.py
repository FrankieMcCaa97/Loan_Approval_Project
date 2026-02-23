import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import numpy as np 

#sample datatset 
data = {
    'income': [50000, 60000, 35000, 80000, 120000, 40000, 30000, 90000, 75000, 100000],
    'cibil_score': [700, 750, 650, 800, 820, 680, 600, 790, 770, 810],
    'loan_amount': [200000, 250000, 150000, 300000, 500000, 180000, 120000, 350000, 280000, 400000],
    'assets_value': [100000, 150000, 80000, 200000, 400000, 90000, 50000, 250000, 180000, 300000],
    'approved': [1, 1, 0, 1, 1, 0, 0, 1, 1, 1]  # 1 = Approved, 0 = Rejected
}

df = pd.DataFrame(data)

#features and target variable
x = df[['income', 'cibil_score', 'loan_amount', 'assets_value']]
y = df['approved']

#train-test split 
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

#feature scaling
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

#model training 
model = LogisticRegression()
model.fit(x_train_scaled, y_train)

#predictions
y_pred = model.predict(x_test_scaled)

#evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

#predicting for a new applicant
new_applicant = np.array([[85000, 780, 250000, 200000]])  # Example applicant data
new_applicant_scaled = scaler.transform(new_applicant)
prediction = model.predict(new_applicant_scaled)

print("\nLoan Approval Prediction for New Applicant:", 
      "Approved" if prediction[0] == 1 else "Not Approved")

#plot chart
plt.figure()
plt.scatter(df['income'], df['approved'])
plt.xlabel('Income')
plt.ylabel('Approved (0 = No, 1 = Yes)')
plt.title('Income vs Loan Approval')
plt.show()

#featurn importance (Logistic Regression coefficients)
feature_names = pd.Series(model.coef_[0], index=x.columns)
coefficients = model.coef_[0]

plt.figure()
plt.bar(feature_names, coefficients)
plt.xlabel('Features')
plt.ylabel('Coefficient Value')
plt.title('Feature Importance in Logistic Regression')
plt.xticks(rotation=45)
plt.show()