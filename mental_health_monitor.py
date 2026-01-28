import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

df = pd.read_csv('Dataset-Mental-Disorders.csv')
# df.head()

df = df.drop(columns=['Patient Number'])
# df.head()

freq_map = {
    'Seldom': 1, 
    'Sometimes': 2,
    'Usually': 3,
    'Most-Often': 3
}

# Binary mapping
binary_map = {
    'Yes': 1,
    'No': 0
}

# Columns
freq_columns = ['Sadness', 'Euphoric', 'Exhausted', 'Sleep dissorder']
binary_columns = [
    'Mood Swing', 'Suicidal thoughts', 'Anorxia', 'Authority Respect', 
    'Try-Explanation', 'Aggressive Response', 'Ignore & Move-On', 
    'Nervous Break-down', 'Admit Mistakes', 'Overthinking'
]
numeric_columns = ['Sexual Activity', 'Concentration', 'Optimisim']

for col in freq_columns + binary_columns:
    df[col] = df[col].astype(str).str.strip().str.capitalize()

for col in freq_columns:
    df[col] = df[col].astype(str).str.strip().str.capitalize()
    df[col] = df[col].replace({'Most often': 'Most-Often'})
    df[col] = df[col].map(freq_map)
    df[col] = df[col].fillna(0)

for col in binary_columns:
    df[col] = df[col].astype(str).str.strip().str.capitalize()
    df[col] = df[col].map(binary_map)
    df[col] = df[col].fillna(0)

for col in numeric_columns:
    # extract first number
    df[col] = df[col].astype(str).str.extract(r'(\d+)')[0]
    # convert to integer
    df[col] = pd.to_numeric(df[col], errors='coerce')
    # fill NaN with 0 just in case
    df[col] = df[col].fillna(0).astype(int)

X = df.drop(columns=['Expert Diagnose'])
y = df['Expert Diagnose']

# print(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numeric_columns] = scaler.fit_transform(X_train[numeric_columns])
X_test_scaled[numeric_columns] = scaler.transform(X_test[numeric_columns])

# model = LogisticRegression(max_iter=1000)
model = RandomForestClassifier(n_estimators=200, random_state=42)

model.fit(X_train_scaled, y_train)

y_predict = model.predict(X_test_scaled)

# print(f"Accuracy Score: {accuracy_score(y_predict, y_test)}")

def predict_mental_health(input_data):
    input_df = pd.DataFrame([input_data])
    
    for col in freq_columns:
        input_df[col] = input_df[col].astype(str).str.strip().str.capitalize()
        input_df[col] = input_df[col].replace({'Most often': 'Most-Often'})
        input_df[col] = input_df[col].map(freq_map)
        input_df[col] = input_df[col].fillna(0)

    for col in binary_columns:
        input_df[col] = input_df[col].astype(str).str.strip().str.capitalize()
        input_df[col] = input_df[col].map(binary_map)
        input_df[col] = input_df[col].fillna(0)

    for col in numeric_columns:
        input_df[col] = input_df[col].astype(str).str.extract(r'(\d+)')[0]
        input_df[col] = pd.to_numeric(input_df[col], errors='coerce')
        input_df[col] = input_df[col].fillna(0).astype(int)

    input_scaled = input_df.copy()
    input_scaled[numeric_columns] = scaler.transform(input_df[numeric_columns])

    prediction = model.predict(input_scaled)
    return prediction[0]

sample_input = {
    'Sadness': 'Sometimes',
    'Euphoric': 'Seldom',
    'Exhausted': 'Usually',
    'Sleep dissorder': 'Sometimes',
    'Mood Swing': 'Yes',
    'Suicidal thoughts': 'No',
    'Anorxia': 'No',
    'Authority Respect': 'Yes',
    'Try-Explanation': 'Yes',
    'Aggressive Response': 'No',
    'Ignore & Move-On': 'Yes',
    'Nervous Break-down': 'No',
    'Admit Mistakes': 'Yes',
    'Overthinking': 'Yes',
    'Sexual Activity': 3,
    'Concentration': 4,
    'Optimisim': 2
}
prediction = predict_mental_health(sample_input)
print(f"Predicted Expert Diagnose: {prediction}")

