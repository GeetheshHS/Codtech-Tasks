
# TASK 2: MACHINE LEARNING (PREDICTIVE ANALYSIS)


# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# STEP 1: LOAD DATASET


df = pd.read_csv("data.csv")

print("Dataset Preview:")
print(df.head())

print("\nColumns:")
print(df.columns)

# STEP 2: FEATURE SELECTION


# Selecting important features
df = df[[
    "therapeutic_group",
    "drug_type",
    "dosage_form",
    "route",
    "indication_category",
    "is_combination_drug"
]]


# STEP 3: HANDLE CATEGORICAL DATA


le = LabelEncoder()

for col in df.columns:
    df[col] = le.fit_transform(df[col])

# STEP 4: SPLIT DATA

X = df.drop("is_combination_drug", axis=1)
y = df["is_combination_drug"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))



# STEP 5: TRAIN MODEL

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


# STEP 6: PREDICTION

y_pred = model.predict(X_test)


# STEP 7: EVALUATION


accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# STEP 8: VISUALIZATION (CONFUSION MATRIX)


cm = confusion_matrix(y_test, y_pred)

plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.show()


# STEP 9: FEATURE IMPORTANCE (BONUS)

importance = model.feature_importances_

features = X.columns

plt.bar(features, importance)
plt.title("Feature Importance")
plt.xticks(rotation=45)
plt.show()

