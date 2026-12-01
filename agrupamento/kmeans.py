import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

dados = pd.DataFrame({
    "cliente": [1, 2, 3, 4, 5, 6, 7, 8],
    'imc': [24, 27, 26, 30, 22, 33, 31, 29],
    'frequencia': [2, 3, 1, 5, 2, 6, 5, 4]
})

class KMeans:
    def __init__(self, n_clusters=3, max_iter=100, tol=0.0001):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.centroids = None

    def fit(self, X):
        n_samples, n_features = X.shape
        random_indices = np.random.choice(n_samples, self.n_clusters, replace=False)
        self.centroids = X[random_indices]

        for _ in range(self.max_iter):
            distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
            labels = np.argmin(distances, axis=1)

            new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(self.n_clusters)])

            if np.linalg.norm(new_centroids - self.centroids) < self.tol:
                break

            self.centroids = new_centroids

    def predict(self, X):
        distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
        return np.argmin(distances, axis=1)

n_clusters = 3
max_iter = 100
tol = 0.0001
centroids = 0

np.random.seed(42)

X = dados[["imc", "frequencia"]].values

modelo = KMeans(n_clusters=n_clusters, max_iter=max_iter, tol=tol)
modelo.fit(X)
labels = modelo.predict(X)
centroids = modelo.centroids

dados["cluster"] = labels
print(dados)
print("Centroides finais:")
print(centroids)


cores = ["blue", "red", "green"]

plt.figure(figsize=(8, 6))

for i in range(n_clusters):
    pontos_do_cluster = X[labels == i]  # só os clientes do cluster i
    plt.scatter(pontos_do_cluster[:, 0], pontos_do_cluster[:, 1],
                color=cores[i], label="Cluster " + str(i))

plt.scatter(centroids[:, 0], centroids[:, 1],
            color="black", marker="X", s=200, label="Centroides")

plt.xlabel("IMC")
plt.ylabel("Frequência")
plt.title("Clusters encontrados pelo K-Means")
plt.legend()
plt.grid(True)

plt.savefig("kmeans_clusters.png")  # salva a imagem
plt.show()                          # mostra o gráfico na tela