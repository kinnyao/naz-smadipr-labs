"""Анализ химических показателей вина. Лабораторная № 2, вариант 15."""
from importlib.metadata import version
from itertools import permutations
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, cophenet
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, silhouette_score, silhouette_samples,
                             davies_bouldin_score, calinski_harabasz_score)
from sklearn.preprocessing import StandardScaler

folder = Path(__file__).resolve().parent


def table(title, data):
    print("\n" + title)
    print(data.to_string(float_format=lambda value: f"{value:.4f}"))


def save(name):
    plt.tight_layout()
    plt.savefig(folder / name, dpi=150)
    plt.close()


def small_example(X):
    # Номера строк в методичке начинаются с 1, в Python — с 0.
    rows = np.array([1, 2, 3, 4, 60, 61, 62, 63, 131, 132, 133, 134])
    values = X.iloc[rows - 1][["malic_acid", "color_intensity"]].to_numpy()
    n = len(rows)
    means = values.sum(axis=0) / n
    sd = np.sqrt(((values - means) ** 2).sum(axis=0) / (n - 1))
    z = (values - means) / sd
    products = z[:, 0] * z[:, 1]
    table("Малая выборка", pd.DataFrame(np.column_stack([values, z, products]),
          index=rows, columns=["кислота", "цвет", "z1", "z2", "z1*z2"]))
    print("Средние, отклонения, суммы z:", means, sd, z.sum(axis=0))
    assert np.allclose(z.sum(axis=0), 0)
    r = products.sum() / (n - 1)
    eigen = np.array([1 + abs(r), 1 - abs(r)])
    w1 = np.array([1, np.sign(r)]) / np.sqrt(2)
    w2 = np.array([w1[1], -w1[0]])
    S = np.array([[1, r], [r, 1]])
    print("Сумма произведений, r:", products.sum(), r)
    print("Векторы:", w1, w2, "S*w1 и lambda*w1:", S @ w1, eigen[0] * w1)
    assert np.allclose(S @ w1, eigen[0] * w1)

    distances = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            distances[i, j] = np.sqrt(sum((z[i] - z[j]) ** 2))
    table("Матрица расстояний", pd.DataFrame(distances, index=rows, columns=rows))
    # Одна итерация: выбрать ближайший центр и усреднить попавшие к нему точки.
    seeds = [0, 4, 8]
    to_centers = distances[:, seeds]
    groups = to_centers.argmin(axis=1)
    steps = pd.DataFrame(to_centers, index=rows, columns=["до C1", "до C2", "до C3"])
    steps["группа"] = groups + 1
    table("Назначения", steps)
    new = np.array([z[groups == g].mean(axis=0) for g in range(3)])
    table("Центры после шага", pd.DataFrame(new, index=[1, 2, 3], columns=["z1", "z2"]))
    print("J после шага:", ((z - new[groups]) ** 2).sum())

    scaled = StandardScaler().fit_transform(values)
    pca = PCA().fit(scaled)
    reference = squareform(pdist(z))
    ours = [sd[0], r, *eigen, *(eigen / 2), abs(w1[0]), distances[8, 11], distances.sum()]
    library = [values[:, 0].std(), np.corrcoef(values.T)[0, 1], *pca.explained_variance_,
               *pca.explained_variance_ratio_, abs(pca.components_[0, 0]),
               reference[8, 11], reference.sum()]
    table("Сверка", pd.DataFrame({"формула": ours, "библиотека": library},
          index=["s1", "r", "lambda1", "lambda2", "доля1", "доля2", "|w11|", "d(9,12)", "сумма d"]))
    assert np.allclose(distances, reference)
    assert np.allclose(eigen * n / (n - 1), pca.explained_variance_)


def main():
    np.set_printoptions(precision=5, suppress=True)
    print("Python", platform.python_version())
    for name in ["numpy", "pandas", "scipy", "scikit-learn", "factor_analyzer", "matplotlib", "statsmodels"]:
        print(name, version(name))
    wine = load_wine(as_frame=True)
    X, y = wine.data, wine.target.to_numpy()
    print("Размер:", X.shape, "численности сортов:", np.bincount(y))
    raw = PCA().fit(X)
    summary = pd.DataFrame({"среднее": X.mean(), "медиана": X.median(), "s": X.std(),
                            "min": X.min(), "max": X.max(), "вектор ГК1": raw.components_[0]})
    table("Исходные признаки", summary)
    print("Доля первой ГК до приведения:", raw.explained_variance_ratio_[0])
    small_example(X)

    # После приведения единица по каждому признаку равна его стандартному отклонению.
    Z = StandardScaler().fit_transform(X)
    pca = PCA()
    points = pca.fit_transform(Z)[:, :2]
    eigen = pca.explained_variance_
    percent = 100 * pca.explained_variance_ratio_
    numbers = np.arange(1, 14)
    table("Спектр", pd.DataFrame({"lambda": eigen, "%": percent, "накоплено %": percent.cumsum()}, index=numbers))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].plot(numbers, eigen, "o-")
    axes[0].axhline(1, ls="--", color="gray")
    axes[0].set(xlabel="Номер компоненты", ylabel="Собственное значение")
    axes[1].plot(numbers, percent.cumsum(), "o-")
    axes[1].axhline(80, ls="--", color="gray")
    axes[1].set(xlabel="Число компонент", ylabel="Накопленная доля, %")
    save("pca.png")

    chi, p = calculate_bartlett_sphericity(X)
    partial, kmo = calculate_kmo(X)
    print("Бартлетт: χ², p:", chi, p, "KMO:", kmo)
    before = FactorAnalyzer(n_factors=3, rotation=None, method="minres").fit(X)
    after = FactorAnalyzer(n_factors=3, rotation="varimax", method="minres").fit(X)
    h = after.get_communalities()
    factors = pd.DataFrame(before.loadings_, index=X.columns, columns=["до1", "до2", "до3"])
    factors[["Ф1", "Ф2", "Ф3"]] = after.loadings_
    factors["h²"], factors["1-h²"], factors["KMO"] = h, 1-h, partial
    table("Факторы", factors)
    print("Максимальное изменение общности:", np.max(abs(h - before.get_communalities())))
    assert np.allclose(h, before.get_communalities())

    # Модели видят только две координаты. Сорт используется для внешней проверки.
    scores = []
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(points)
        labels = model.labels_
        scores.append([model.inertia_, silhouette_score(points, labels),
                       davies_bouldin_score(points, labels), calinski_harabasz_score(points, labels)])
    quality = pd.DataFrame(scores, index=range(2, 9), columns=["J", "силуэт", "ДБ", "КХ"])
    table("Выбор K", quality)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, name in zip(axes, ["J", "силуэт"]):
        ax.plot(quality.index, quality[name], "o-")
        ax.set(xlabel="Число кластеров", ylabel=name)
    save("quality.png")

    for seed in [0, 1, 7, 42, 100]:
        model = KMeans(n_clusters=3, init="random", n_init=1, random_state=seed).fit(points)
        print(f"Старт {seed}: J={model.inertia_:.4f}, ARI={adjusted_rand_score(y, model.labels_):.4f}")
    model = KMeans(n_clusters=3, n_init=10, random_state=42).fit(points)
    labels = model.labels_
    sil = silhouette_samples(points, labels)
    centers = pd.DataFrame(model.cluster_centers_, columns=["ГК1", "ГК2"])
    centers["численность"] = np.bincount(labels)
    centers["силуэт"] = [sil[labels == g].mean() for g in range(3)]
    table("Итоговые центры", centers)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    offset = 0
    for g in range(3):
        part = points[labels == g]
        axes[0].scatter(*part.T, s=12, label=f"Кластер {g}")
        group_sil = np.sort(sil[labels == g])
        axes[1].barh(np.arange(len(part)) + offset, group_sil, height=1)
        offset += len(part) + 4
    axes[0].scatter(*model.cluster_centers_.T, marker="X", c="black", s=65)
    axes[0].set(xlabel="ГК1", ylabel="ГК2")
    axes[0].legend()
    axes[1].axvline(sil.mean(), ls="--", color="black")
    axes[1].set(xlabel="Силуэт образца", ylabel="Образцы по кластерам")
    save("clusters.png")

    dist = pdist(points, metric="euclidean")
    tree = linkage(dist, method="single")
    # Между двумя соседними высотами на дереве остаются ровно три ветви.
    cut = tree[-3:, 2][:2].mean()
    hierarchy = fcluster(tree, cut, criterion="distance")
    print("Последние 6 высот:", tree[-6:, 2], "сечение:", cut)
    print("Кофенетическая корреляция:", cophenet(tree, dist)[0])
    print("ARI одиночной связи с k-средних:", adjusted_rand_score(hierarchy, labels))
    for method in ["single", "complete", "average", "ward"]:
        groups = fcluster(linkage(dist, method=method), 3, criterion="maxclust")
        print(method, np.bincount(groups)[1:], "ARI с сортом:", adjusted_rand_score(y, groups))
    plt.figure(figsize=(9, 3.4))
    dendrogram(tree, no_labels=True, color_threshold=cut)
    plt.axhline(cut, color="black", ls="--", label=f"Сечение {cut:.3f}")
    plt.xlabel("178 образцов")
    plt.ylabel("Расстояние объединения")
    plt.legend()
    save("tree.png")

    table("Строки — кластеры, столбцы — сорта", pd.crosstab(labels, y))
    # Номера кластеров произвольны. Проверяем все 6 способов назвать три группы.
    mapping = max(permutations(range(3)), key=lambda m: (np.array(m)[labels] == y).sum())
    predicted = np.array(mapping)[labels]
    print("Соответствие кластер → сорт:", mapping)
    print("Совпадения:", (predicted == y).sum(), "из", len(y), "ARI:", adjusted_rand_score(y, labels))
    print("Несовпавшие строки (с 1):", np.flatnonzero(predicted != y) + 1)


if __name__ == "__main__":
    main()
