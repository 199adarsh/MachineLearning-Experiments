# Kaggle Dataset: https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
# Experiment 6: K-Means Clustering for Customer Segmentation

# Step 1: Import Libraries

# Import pandas and matplotlib
import pandas as pd
import matplotlib.pyplot as plt

# Import clustering algorithm and feature-scaling class
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# Step 2: Load Dataset

# Load Mall_Customers.csv from the VPL execution directory
df = pd.read_csv("Mall_Customers.csv")

# Display the first five rows
print("First 5 rows of the dataset:")
print(df.head())

# Display dataset shape
print("\nShape of the dataset:")
print(df.shape)

# Display column names
print("\nColumn names:")
print(df.columns)


# Step 3: Select Features

# Select Annual Income (k$) and Spending Score (1-100)
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]


# Step 4: Scale Data

# Standardize the selected features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convert scaled data into a DataFrame for display
scaled_df = pd.DataFrame(
    X_scaled,
    columns=["Annual Income (Scaled)", "Spending Score (Scaled)"]
)

# Display a few rows of scaled data
print("\nScaled data:")
print(scaled_df.head())


# Step 5: Elbow Method

# Calculate inertia for k values from 1 to 10
inertia = []

for k in range(1, 11):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# Display inertia values
print("\nInertia values:")
for k, value in zip(range(1, 11), inertia):
    print("k =", k, "Inertia =", value)

# Plot the elbow curve
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertia, marker="o")

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal K")

plt.xticks(range(1, 11))
plt.grid(True)
plt.show()


# Step 6: Train Final K-Means Model

# Create the final K-Means model using k = 5
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

# Fit the model and obtain cluster labels
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels to the dataframe
df["Cluster"] = clusters

# Display cluster assignments
print("\nCustomer data with cluster labels:")
print(df.head())


# Step 7: Visualize Clusters

# Get cluster centroids
centroids = kmeans.cluster_centers_

# Plot customers using the original feature values
plt.figure(figsize=(9, 6))

plt.scatter(
    X["Annual Income (k$)"],
    X["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="viridis",
    s=60
)

# Convert scaled centroids back to original scale
centroids_original = scaler.inverse_transform(centroids)

# Display cluster centroids
plt.scatter(
    centroids_original[:, 0],
    centroids_original[:, 1],
    marker="X",
    s=200,
    c="red",
    label="Centroids"
)

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation using K-Means")
plt.legend()

plt.show()


# Step 8: Save Results

# Save the dataframe with cluster labels
df.to_csv(
    "Mall_Customers_with_clusters.csv",
    index=False
)

print("\nClustered dataset saved as:")
print("Mall_Customers_with_clusters.csv")


# --- Summary ---
# This program groups mall customers into 5 similar segments based on their
# income and spending score using K-Means clustering, and saves the result.
#
# Important Functions:
# - pd.read_csv()      : Loads customer data from Mall_Customers.csv.
# - StandardScaler()   : Scales income and spending score to the same range.
# - KMeans()           : Groups customers into clusters (first tests K=1 to 10
#                        for the Elbow plot, then creates 5 final clusters).
# - fit_predict()      : Finds clusters and assigns a cluster number to each row.
# - inverse_transform(): Converts cluster centers back to original dollar/score values.
# - plt.scatter()      : Draws the customer clusters and red cluster centers.
# - df.to_csv()        : Saves the clustered data to Mall_Customers_with_clusters.csv.