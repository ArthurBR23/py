import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA

# Carregar dados MNIST
X, y = fetch_openml('mnist_784', version=1, return_X_y=True)

# Normalizar
X = X / 255.

# Dividir em treino e teste
X_train, X_test = X[:60000], X[60000:]
y_train, y_test = y[:60000], y[60000:]

print("Treinando modelo SEM PCA...")
mlp = MLPClassifier(hidden_layer_sizes=(50,), max_iter=15, alpha=1e-4,
                    solver='sgd', verbose=10, random_state=1, learning_rate_init=.1)
mlp.fit(X_train, y_train)

print(f"\n[SEM PCA] Taxa de acerto no conjunto de treino: {mlp.score(X_train, y_train):.3f}")
print(f"[SEM PCA] Taxa de acerto no conjunto de testes: {mlp.score(X_test, y_test):.3f}")

# ---------- Agora com PCA ----------
print("\nAplicando PCA...")
pca = PCA(n_components=20)  #<----- 20 dimensões
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print("Treinando modelo COM PCA...")
mlp_pca = MLPClassifier(hidden_layer_sizes=(50,), max_iter=15, alpha=1e-4,
                        solver='sgd', verbose=10, random_state=1, learning_rate_init=.1)
mlp_pca.fit(X_train_pca, y_train)

print(f"\n[COM PCA] Taxa de acerto no conjunto de treino: {mlp_pca.score(X_train_pca, y_train):.3f}")
print(f"[COM PCA] Taxa de acerto no conjunto de testes: {mlp_pca.score(X_test_pca, y_test):.3f}")
