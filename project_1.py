#  Import libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

#  Load dataset
df = pd.read_csv("student_marks.csv")

# Step 3: Inspect dataset
print("Dataset:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

#  Check invalid values
df = df.dropna(subset=["study_hours", "marks"])

df = df[
    (df["study_hours"] >= 0) &
    (df["marks"] >= 0) &
    (df["marks"] <= 100)
]

print("\nCleaned Dataset:")
print(df)

#  Select X and y
X = df[["study_hours"]]
y = df["marks"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

print("\nActual Marks:")
print(y_test.values)

print("\nPredicted Marks:")
print(y_pred)

# Evaluate the model
print("\nMean Absolute Error:")
print(mean_absolute_error(y_test, y_pred))

print("\nR2 Score:")
print(r2_score(y_test, y_pred))

# Predict marks for new input
hours = float(input("\nEnter study hours: "))

new_data = pd.DataFrame({"study_hours": [hours]})

predicted_marks = model.predict(new_data)

print("Predicted Marks:", predicted_marks[0])

# Visualize the results
plt.scatter(X, y, color="blue", label="Actual Marks")

plt.plot(X, model.predict(X), color="red", label="Regression Line")

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Student Marks Prediction")

plt.legend()
plt.show()