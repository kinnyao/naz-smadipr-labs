"""Плотностная кластеризация землетрясений. Вариант 15."""
from pathlib import Path
from importlib.metadata import version
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import (DBSCAN, HDBSCAN, OPTICS, AgglomerativeClustering,
                             KMeans, cluster_optics_dbscan)
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

folder = Path(__file__).resolve().parent
min_samples = 6


def show(title, rows):
    print("\n" + title)
    print(rows.to_string(float_format=lambda value: f"{value:.4f}"))


def knee(points):
    # При явной передаче points среди шести соседей есть сама точка.
    neighbors = NearestNeighbors(n_neighbors=min_samples).fit(points)
    distances = np.sort(neighbors.kneighbors(points)[0][:, -1])
    horizontal = np.linspace(0, 1, len(points))
    vertical = (distances - distances.min()) / np.ptp(distances)
    index = np.argmax(horizontal - vertical)
    return distances, index, distances[index]


def counts(labels):
    return len(set(labels) - {-1}), sum(labels == -1)


def db(points, radius, minimum=min_samples):
    return DBSCAN(eps=radius, min_samples=minimum).fit(points)


def save(name):
    plt.tight_layout()
    plt.savefig(folder / name, dpi=150)
    plt.close()


def main():
    print("Python", platform.python_version())
    for name in ["numpy", "pandas", "scikit-learn", "matplotlib", "scipy"]:
        print(name, version(name))
    catalog = pd.read_csv(folder / "quakes.csv")
    sample = catalog.sample(n=500, random_state=42)
    for name, data in [("Полный каталог", catalog), ("Выборка", sample)]:
        print(name, data.shape, "пропусков:", data.isna().sum().sum())
        show("Статистика " + name, data.agg(["mean", "median", "std", "min", "max"]).T)
    assert catalog.shape == (1000, 5) and not catalog.isna().any().any()
    assert np.allclose(catalog.median(), [-20.3, 181.4, 247, 4.6, 27], atol=0.05)

    # Одно начало координат для обоих наборов. Долготы непрерывны через 180°.
    east = (catalog.long - catalog.long.mean()) * 111.2 * np.cos(np.deg2rad(catalog.lat.mean()))
    north = (catalog.lat - catalog.lat.mean()) * 111.2
    all_km = np.column_stack([east, north, -catalog.depth])
    km = all_km[sample.index]
    raw = sample[["long", "lat", "depth"]].to_numpy()
    distances, index, eps = knee(km)
    model = db(km, eps)
    labels = model.labels_
    core = np.zeros(len(km), dtype=bool)
    core[model.core_sample_indices_] = True
    print("Перегиб: позиция, км", index + 1, eps)
    print("Основные, граничные, шумовые:", core.sum(), sum((labels >= 0) & ~core), sum(labels == -1))
    plt.plot(range(1, len(km) + 1), distances)
    plt.scatter(index + 1, eps, c="red", label=f"Перегиб {eps:.1f} км")
    plt.xlabel("События по возрастанию расстояния")
    plt.ylabel("Расстояние до 6-го соседа, км")
    plt.legend()
    save("k-distance.png")

    rows = []
    for name, points in [("градусы/км", raw), ("стандартные", StandardScaler().fit_transform(raw)), ("км", km)]:
        radius = knee(points)[2]
        other = db(points, radius).labels_
        rows.append([name, radius, *counts(other), adjusted_rand_score(labels, other)])
    show("Представления", pd.DataFrame(rows, columns=["пространство", "eps", "группы", "шум", "ARI с км"]))

    zones = sample.assign(группа=labels).groupby("группа")
    show("Зоны", zones.agg(n=("depth", "size"), долгота_min=("long", "min"), долгота_max=("long", "max"),
         широта_min=("lat", "min"), широта_max=("lat", "max"), глубина_min=("depth", "min"),
         глубина_max=("depth", "max"), глубина_med=("depth", "median"), M_med=("mag", "median")))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for group in sorted(set(labels)):
        data = sample[labels == group]
        color = "gray" if group == -1 else plt.get_cmap("tab10")(group % 10)
        name = "шум" if group == -1 else f"группа {group}"
        for ax, feature in zip(axes, ["lat", "depth"]):
            ax.scatter(data.long, data[feature], s=9, color=color, label=name)
            ax.set_xlabel("Долгота, ° в. д.")
    axes[0].set_ylabel("Широта, °")
    axes[1].set_ylabel("Глубина, км")
    axes[1].invert_yaxis()
    axes[0].legend(fontsize=7)
    save("zones.png")

    rows = []
    for minimum in [4, 6, 10, 15]:
        for radius in [60, 90, 120, eps, 150, 180]:
            trial = db(km, radius, minimum).labels_
            groups, noise = counts(trial)
            rows.append([minimum, radius, groups, noise, 100 * noise / len(km), adjusted_rand_score(labels, trial)])
    show("Чувствительность", pd.DataFrame(rows, columns=["минимум", "радиус", "группы", "шум", "шум %", "ARI"]))
    for seed in [1, 7, 42]:
        order = np.random.default_rng(seed).permutation(len(km))
        restored = np.empty_like(labels)
        restored[order] = db(km[order], eps).labels_
        print("Перестановка", seed, "ARI", adjusted_rand_score(labels, restored))

    # Одни и те же события сравниваются в одном и том же порядке.
    full_eps = knee(all_km)[2]
    for name, radius in [("общий радиус", eps), ("перегиб каталога", full_eps)]:
        full = db(all_km, radius).labels_
        common = full[sample.index]
        print("Каталог:", name, "eps", round(radius, 4), "группы/шум", counts(full),
              "шум среди 500", sum(common == -1), "ARI", round(adjusted_rand_score(labels, common), 4))

    k = counts(labels)[0]
    models = {"DBSCAN": labels,
              "k-средних": KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(km),
              "Уорд": AgglomerativeClustering(n_clusters=k).fit_predict(km)}
    for size in [15, 20, 25, 30, 40, 60]:
        trial = HDBSCAN(min_cluster_size=size).fit_predict(km)
        print("HDBSCAN", size, "группы/шум", counts(trial), "ARI", round(adjusted_rand_score(labels, trial), 4))
        if size == 30:
            models["HDBSCAN"] = trial
    optics = OPTICS(min_samples=min_samples).fit(km)
    for radius in [90, eps, 180]:
        trial = cluster_optics_dbscan(reachability=optics.reachability_, core_distances=optics.core_distances_,
                                      ordering=optics.ordering_, eps=radius)
        print("OPTICS", round(radius, 4), "группы/шум", counts(trial),
              "ARI с DBSCAN при том же eps", round(adjusted_rand_score(db(km, radius).labels_, trial), 4))
        if radius == eps:
            models["OPTICS"] = trial
    reach = optics.reachability_[optics.ordering_]
    plt.plot(np.arange(len(km)), np.where(np.isfinite(reach), reach, np.nan), lw=1)
    plt.axhline(eps, color="red", ls="--", label=f"Срез {eps:.1f} км")
    plt.xlabel("Порядок обхода OPTICS")
    plt.ylabel("Достижимость, км")
    plt.legend()
    save("optics.png")

    rows = []
    for name, trial in models.items():
        keep = trial >= 0  # Метрики компактности считаются только для отнесённых к группам точек.
        groups, noise = counts(trial)
        metrics = [np.nan] * 3
        if 1 < groups < keep.sum():
            metrics = [measure(km[keep], trial[keep]) for measure in
                       [silhouette_score, davies_bouldin_score, calinski_harabasz_score]]
        rows.append([name, groups, noise, *metrics])
    show("Качество", pd.DataFrame(rows, columns=["метод", "группы", "шум", "силуэт", "ДБ", "КХ"]))
    ari = pd.DataFrame(index=models, columns=models, dtype=float)
    for left in models:
        for right in models:
            ari.loc[left, right] = adjusted_rand_score(models[left], models[right])
    show("Согласие ARI", ari)
    print("Общий шум DBSCAN и HDBSCAN:", sum((labels == -1) & (models["HDBSCAN"] == -1)))


if __name__ == "__main__":
    main()
