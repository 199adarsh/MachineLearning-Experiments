import os 
os.environ["LOKY_MAX_CPU_COUNT"] = "1" 
 
# Step 1: Import the required libraries 
import matplotlib.pyplot as plt 
 
from sklearn.datasets import load_digits 
from sklearn.model_selection import train_test_split 
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix 
 
# Step 2: Load the handwritten digits dataset 
digits = load_digits() 
 
# Step 3: Extract the feature matrix (X) and target labels (y) 
X = digits.data 
y = digits.target 
 
# Step 4: Normalize the pixel values 
X = X / 16.0 
 
# Step 5: Split the dataset into training and testing sets 
X_train, X_test, y_train, y_test = train_test_split( 
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y 
) 
 
# Step 6: Create the K-Nearest Neighbors (KNN) classifier 
knn = KNeighborsClassifier(n_neighbors=5) 
 
# Step 7: Train the KNN model 
knn.fit(X_train, y_train) 
 
# Step 8: Predict the classes for the test dataset 
y_pred = knn.predict(X_test) 
 
# Step 9: Calculate and display the model accuracy 
accuracy = accuracy_score(y_test, y_pred) 
 
print("Accuracy:", accuracy)
