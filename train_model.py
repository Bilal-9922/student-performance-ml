import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

# Load dataset
data = pd.read_csv("dataset/student_data.csv", sep=';')

# Select important features
data = data[['studytime', 'absences', 'G1', 'G2', 'G3']]

# Create target (Pass/Fail)
data['result'] = data['G3'].apply(lambda x: 1 if x >= 10 else 0)

# Features & target
X = data[['studytime', 'absences', 'G1', 'G2']]
y = data['result']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained & saved!")