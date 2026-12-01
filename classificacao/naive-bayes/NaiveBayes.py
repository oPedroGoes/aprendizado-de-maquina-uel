class NaiveBayes:
    def __init__(self):
        self.classes = []
        self.valores = []
        self.priori = {}
        self.condicional = {}

    def fit(self, X_train, y_train):
        n = len(X_train)
        m = len(X_train[0])

        self.classes = []
        for i in range(n):
            if y_train[i] not in self.classes:
                self.classes.append(y_train[i])

        self.valores = []
        for j in range(m):
            valores_j = []
            for i in range(n):
                if X_train[i][j] not in valores_j:
                    valores_j.append(X_train[i][j])
            self.valores.append(valores_j)

        self.priori = {}
        self.condicional = {}
        for c in self.classes:
            total = 0
            for i in range(n):
                if y_train[i] == c:
                    total = total + 1

            self.priori[c] = total / n

            for j in range(m):
                for v in self.valores[j]:
                    contagem = 0
                    for i in range(n):
                        if y_train[i] == c and X_train[i][j] == v:
                            contagem = contagem + 1
                    self.condicional[(j, v, c)] = contagem / total

    def probabilidades(self, x):
        resultado = {}
        for c in self.classes:
            p = self.priori[c]
            for j in range(len(x)):
                if (j, x[j], c) in self.condicional:
                    p = p * self.condicional[(j, x[j], c)]
                else:
                    p = 0.0
            resultado[c] = p
        return resultado

    def predict(self, X_test):
        y_pred = []
        for i in range(len(X_test)):
            resultado = self.probabilidades(X_test[i])

            melhor_classe = self.classes[0]
            melhor_p = resultado[melhor_classe]
            for c in self.classes:
                if resultado[c] > melhor_p:
                    melhor_p = resultado[c]
                    melhor_classe = c

            y_pred.append(melhor_classe)
        return y_pred
