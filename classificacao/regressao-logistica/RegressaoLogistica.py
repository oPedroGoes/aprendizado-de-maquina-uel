import math


class RegressaoLogistica:
    def __init__(self, eta, max_iter, tol):
        self.eta = eta
        self.max_iter = max_iter
        self.tol = tol
        self.beta = None

    def fit(self, X_train, y_train):
        n = len(X_train)
        m = len(X_train[0])

        beta = []
        for j in range(m + 1):
            beta.append(0.0)

        for iteracao in range(self.max_iter):
            p = []
            for i in range(n):
                z = beta[0]
                for j in range(m):
                    z = z + beta[j + 1] * X_train[i][j]
                p.append(self.sigmoide(z))

            gradiente = []
            for j in range(m + 1):
                gradiente.append(0.0)

            for i in range(n):
                erro = p[i] - y_train[i]
                gradiente[0] = gradiente[0] + erro
                for j in range(m):
                    gradiente[j + 1] = gradiente[j + 1] + erro * X_train[i][j]

            for j in range(m + 1):
                gradiente[j] = gradiente[j] / n

            novo_beta = []
            for j in range(m + 1):
                novo_beta.append(beta[j] - self.eta * gradiente[j])

            diferenca = 0.0
            for j in range(m + 1):
                diferenca = diferenca + (novo_beta[j] - beta[j]) ** 2
            diferenca = math.sqrt(diferenca)

            beta = novo_beta

            if diferenca < self.tol:
                break

        self.beta = beta

    def predict(self, X_test):
        n = len(X_test)
        m = len(X_test[0])

        y_pred = []
        for i in range(n):
            z = self.beta[0]
            for j in range(m):
                z = z + self.beta[j + 1] * X_test[i][j]
            p = self.sigmoide(z)
            if p >= 0.5:
                y_pred.append(1)
            else:
                y_pred.append(0)

        return y_pred

    def sigmoide(self, z):
        return 1 / (1 + math.exp(-z))
