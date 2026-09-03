# Dataset: Built-in sklearn.datasets.load_digits (no Kaggle dataset required)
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
 
# Step 10: Generate and display the classification report 
print("\nClassification Report:") 
print(classification_report(y_test, y_pred)) 
 
# Step 11: Generate and display the confusion matrix 
cm = confusion_matrix(y_test, y_pred) 
 
print("\nConfusion Matrix:") 
print(cm) 
 
# Step 12: Plot and save the confusion matrix 
plt.figure(figsize=(8, 6)) 
plt.imshow(cm, interpolation="nearest", cmap="Blues") 
plt.title("KNN Confusion Matrix") 
plt.colorbar() 
 
plt.xlabel("Predicted Label") 
plt.ylabel("True Label") 
 
plt.xticks(range(10)) 
plt.yticks(range(10)) 
 
# Display values inside the matrix 
for i in range(10): 
    for j in range(10): 
        plt.text(j, i, cm[i, j], ha="center", va="center") 
 
plt.tight_layout() 
 
# Save the confusion matrix 
plt.savefig("knn_confusion_matrix.png", dpi=300) 
 
# Display the confusion matrix 
plt.show()


# --- Summary ---
# This program recognizes handwritten digits (0 to 9) using the K-Nearest
# Neighbors (KNN) algorithm, prints accuracy, and saves a confusion matrix image.
#
# Important Functions:
# - load_digits()          : Loads built-in 8x8 images of digits 0 to 9.
# - X / 16.0               : Scales pixel values to stay between 0 and 1.
# - train_test_split()     : Splits data into 80% training and 20% testing.
# - KNeighborsClassifier() : Looks at the 5 closest examples to guess the digit.
# - accuracy_score()       : Shows overall percentage of correct predictions.
# - classification_report(): Shows precision, recall, and F1 for each digit.
# - confusion_matrix()     : Shows which digits were predicted right or wrong.