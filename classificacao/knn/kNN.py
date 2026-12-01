import numpy as np

METRICAS = ("euclidean", "manhattan", "chebyshev", "minkowski")


def distancias(X, x, metric="euclidean", p=3.0):
    dif = np.abs(np.asarray(X, dtype=float) - np.asarray(x, dtype=float))
    if metric == "euclidean":
        return np.sqrt(np.sum(dif ** 2, axis=1))
    if metric == "manhattan":
        return np.sum(dif, axis=1)
    if metric == "chebyshev":
        return np.max(dif, axis=1)
    if metric == "minkowski":
        return np.sum(dif ** p, axis=1) ** (1.0 / p)
    raise ValueError(f"Métrica desconhecida: {metric}. Use uma de {METRICAS}.")


class kNN:
    def __init__(self, k=3, metric="euclidean", p=3.0, weights="uniform"):
        if k < 1:
            raise ValueError("k deve ser >= 1.")
        if metric not in METRICAS:
            raise ValueError(f"Métrica desconhecida: {metric}. Use uma de {METRICAS}.")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights deve ser 'uniform' ou 'distance'.")
        if metric == "minkowski" and p <= 0:
            raise ValueError("p deve ser > 0.")
        self.k = int(k)
        self.metric = metric
        self.p = float(p)
        self.weights = weights
        self.X_train = None
        self.y_train = None
        self.classes = None

    def fit(self, X_train, y_train):
        X = np.atleast_2d(np.asarray(X_train, dtype=float))
        y = np.asarray(y_train).ravel()
        if len(X) != len(y):
            raise ValueError(f"X_train ({len(X)}) e y_train ({len(y)}) têm tamanhos diferentes.")
        if self.k > len(X):
            raise ValueError(f"k={self.k} é maior que o número de exemplos de treino ({len(X)}).")
        self.X_train = X
        self.y_train = y
        self.classes = np.unique(y)
        return self

    def predict(self, X_test):
        X = self._valida(X_test)
        return np.array([self._classifica(x) for x in X], dtype=self.y_train.dtype)

    def score(self, X_test, y_test):
        return acuracia(y_test, self.predict(X_test))

    def kneighbors(self, X_test):
        X = self._valida(X_test)
        dists, indices = [], []
        for x in X:
            d = distancias(self.X_train, x, self.metric, self.p)
            idx = np.argsort(d, kind="stable")[: self.k]
            dists.append(d[idx])
            indices.append(idx)
        return np.array(dists), np.array(indices)

    def _valida(self, X_test):
        if self.X_train is None:
            raise RuntimeError("Chame fit(X_train, y_train) antes de predict(X_test).")
        X = np.atleast_2d(np.asarray(X_test, dtype=float))
        if X.shape[1] != self.X_train.shape[1]:
            raise ValueError(
                f"X_test tem {X.shape[1]} atributos, mas o modelo foi treinado com "
                f"{self.X_train.shape[1]}."
            )
        return X

    def _classifica(self, x):
        d = distancias(self.X_train, x, self.metric, self.p)
        idx = np.argsort(d, kind="stable")[: self.k]
        y_viz, d_viz = self.y_train[idx], d[idx]

        if self.weights == "distance":
            return self._voto_ponderado(y_viz, d_viz, np.unique(y_viz))

        classes, votos = np.unique(y_viz, return_counts=True)
        vencedoras = classes[votos == votos.max()]
        if vencedoras.size == 1:
            return vencedoras[0]
        return self._voto_ponderado(y_viz, d_viz, vencedoras)

    @staticmethod
    def _voto_ponderado(y_viz, d_viz, candidatas):
        mask = np.isin(y_viz, candidatas)
        y_viz, d_viz = y_viz[mask], d_viz[mask]

        if np.any(d_viz == 0):
            y_viz = y_viz[d_viz == 0]
            pesos = np.ones(len(y_viz))
        else:
            pesos = 1.0 / d_viz

        classes = np.unique(y_viz)
        soma = np.array([pesos[y_viz == c].sum() for c in classes])
        melhores = classes[soma == soma.max()]
        if melhores.size == 1:
            return melhores[0]
        for c in y_viz:
            if c in melhores:
                return c

    def __repr__(self):
        return f"kNN(k={self.k}, metric='{self.metric}', p={self.p}, weights='{self.weights}')"


class Padronizador:
    def __init__(self):
        self.media = None
        self.desvio = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.media = X.mean(axis=0)
        desvio = X.std(axis=0)
        self.desvio = np.where(desvio == 0, 1.0, desvio)
        return self

    def transform(self, X):
        if self.media is None:
            raise RuntimeError("Chame fit(X) antes de transform(X).")
        return (np.asarray(X, dtype=float) - self.media) / self.desvio

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def acuracia(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true e y_pred devem ter o mesmo tamanho.")
    return float(np.mean(y_true == y_pred))
