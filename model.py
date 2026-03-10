import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = pd.read_csv("Student_Performance.csv")

# Convert Yes/No to numeric
data['Extracurricular Activities'] = data['Extracurricular Activities'].map({
    'Yes':1,
    'No':0
})

# Features and target
X = data.drop("Performance Index", axis=1)
y = data["Performance Index"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("student_model.pkl","wb"))

print("Model trained and saved successfully")