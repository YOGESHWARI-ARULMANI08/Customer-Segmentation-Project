import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

data = pd.read_csv("Mall_Customers.csv")

print("First Five Customer Records:")
print(data.head())

print("\nDataset Information:")
print(data.info())

print("\nDataset Shape:")
print(data.shape)
print("\nMissing Values:")
print(data.isnull().sum())
print("\nDuplicate Records:")
print(data.duplicated().sum())

print("\nStatistical Summary:")
print(data.describe())

print("\nGender Distribution:")
print(data["Gender"].value_counts())
plt.figure(figsize=(8, 5))
plt.hist(data["Age"], bins=10, edgecolor="black")
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.show()

plt.figure(figsize=(6, 5))
sns.countplot(x="Gender", data=data)
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")
plt.show()

plt.figure(figsize=(8, 5))
plt.scatter(data["Annual Income (k$)"],
            data["Spending Score (1-100)"])
plt.title("Annual Income vs Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.show()
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

X = data[["Annual Income (k$)", "Spending Score (1-100)"]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)

data["Cluster"] = kmeans.fit_predict(X_scaled)

print("\nCustomer Segmentation Results:")
print(data[["CustomerID", "Annual Income (k$)",
            "Spending Score (1-100)", "Cluster"]].head(10))

print("\nNumber of Customers in Each Cluster:")
print(data["Cluster"].value_counts().sort_index())

centers = scaler.inverse_transform(kmeans.cluster_centers_)

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=data,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="Set1",
    s=80
)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    color="black",
    marker="X",
    s=200,
    label="Centroids"
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.show()
cluster_analysis = data.groupby("Cluster").agg({
    "Age": "mean",
    "Annual Income (k$)": "mean",
    "Spending Score (1-100)": "mean",
    "CustomerID": "count"
})

cluster_analysis = cluster_analysis.rename(
    columns={"CustomerID": "Number of Customers"}
)

print("\nDetailed Customer Cluster Analysis:")
print(cluster_analysis.round(2))

data.to_csv("Segmented_Customers.csv", index=False)

cluster_analysis.to_csv("Cluster_Summary.csv")

print("\nFiles saved successfully!")
print("Segmented_Customers.csv")
print("Cluster_Summary.csv")