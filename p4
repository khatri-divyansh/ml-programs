import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
# 1️⃣ Load the Iris dataset
iris = datasets.load_iris()
X = iris.data[:, :2] # Take only the first 2 features for 2D visualization
y = iris.target

# 2️⃣ Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.3, random_state=42, stratify=y
)
# 3️⃣ Standardize the features for better k-NN performance
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)
# Function to plot decision boundaries for different k values
def plot_decision_boundaries(k_values):
h = 0.02 # step size in the mesh
cmap_light = ListedColormap([&#39;#FFAAAA&#39;, &#39;#AAFFAA&#39;, &#39;#AAAAFF&#39;])
cmap_bold = [&#39;red&#39;, &#39;green&#39;, &#39;blue&#39;]
x_min, x_max = X_train[:, 0].min() - 1, X_train[:, 0].max() + 1
y_min, y_max = X_train[:, 1].min() - 1, X_train[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
np.arange(y_min, y_max, h))
plt.figure(figsize=(15, 4))
for i, k in enumerate(k_values):
clf = KNeighborsClassifier(n_neighbors=k)
clf.fit(X_train, y_train)
Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
plt.subplot(1, len(k_values), i + 1)
plt.contourf(xx, yy, Z, alpha=0.4, cmap=cmap_light)
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train,
edgecolor=&#39;k&#39;, s=40, cmap=ListedColormap(cmap_bold))
plt.title(f&quot;k = {k}&quot;)
plt.suptitle(&quot;k-NN Decision Boundaries for Different k Values&quot;)
plt.show()
# 4️⃣ Experiment with different k values and visualize
k_values = [1, 5, 15]
plot_decision_boundaries(k_values)
# 5️⃣ Evaluate accuracy for different k
print(&quot;Accuracy on Test Set:&quot;)
for k in k_values:
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f&quot;k = {k}: {acc:.2f}&quot;)
