
import joblib
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

# Load the Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

# Create the model
model = DecisionTreeClassifier(random_state=42)

# Train the model
model.fit(X, y)

# Save the model
joblib.dump(model, 'iris_model.pkl')

print("Model trained and saved successfully")
