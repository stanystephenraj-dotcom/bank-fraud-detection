import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
file_path = 'dataset/creditcard.csv'
data = pd.read_csv(file_path)

# Separate normal and fraud transactions
legit = data[data.Class == 0]
fraud = data[data.Class == 1]

# Take equal samples
legit_sample = legit.sample(n=len(fraud), random_state=2)

# Combine both
new_dataset = pd.concat([legit_sample, fraud], axis=0)

# Split features and target
X = new_dataset.drop(columns='Class', axis=1)
Y = new_dataset['Class']

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=2
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)

# Prediction
X_train_prediction = model.predict(X_train)
training_accuracy = accuracy_score(X_train_prediction, Y_train)

X_test_prediction = model.predict(X_test)
test_accuracy = accuracy_score(X_test_prediction, Y_test)

print('Training Accuracy:', training_accuracy)
print('Test Accuracy:', test_accuracy)

# Save model
joblib.dump(model, 'fraud_detection_model.pkl')

print('Model Saved Successfully')