
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.models.build_model import build_model

# 1. Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_emails.csv")

df["clean_email"] = df["clean_email"].fillna("")

# 2. Load saved Count Vectorizer
vectorizer = joblib.load("models/count_vectorizer.pkl")

# 3. Convert emails into numerical features
X = vectorizer.transform(df["clean_email"])
y = df["Category"]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# 5. Build and train model
model = build_model()

model.fit(X_train, y_train)

# 6. Predict test data
y_pred = model.predict(X_test)

# 7. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation")
print("-------------------------")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 8. Save trained model
joblib.dump(model, "models/spam_model.pkl")

print("\nTraining and Evaluation Completed!")
print("Model Saved Successfully!")
