"""Вариант 15. Сравнение двух версий игры Cookie Cats."""
from pathlib import Path
from importlib.metadata import version
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import (confint_proportions_2indep, proportion_effectsize,
                                         proportions_ztest)

folder = Path(__file__).resolve().parent
alpha = 0.05
power = 0.80


def save(name):
    plt.tight_layout()
    plt.savefig(folder / name, dpi=150)
    plt.close()


def main():
    print("Python", platform.python_version())
    for name in ["numpy", "pandas", "scipy", "statsmodels", "matplotlib"]:
        print(name, version(name))
    catalog = pd.read_csv(folder / "cookie_cats.csv")
    data = catalog[catalog.userid % 2 == 0]
    print("Строк в каталоге и выборке:", len(catalog), len(data))
    print("Уникальных игроков:", data.userid.nunique(), "пропусков:", data.isna().sum().sum())
    assert data.userid.is_unique and not data.isna().any().any()
    assert set(data.version) == {"gate_30", "gate_40"}
    a = data[data.version == "gate_30"]
    b = data[data.version == "gate_40"]
    sizes = [len(a), len(b)]
    rounds = data.sum_gamerounds
    largest = rounds.idxmax()
    print("Максимум в каталоге:", catalog.sum_gamerounds.max())
    print("Максимум выборки:", data.loc[largest].to_dict())
    print("Второй максимум:", rounds.nlargest(2).iloc[1], "нулей:", (rounds == 0).sum())
    print("Процентили 50, 90, 99, 99.9:", np.percentile(rounds, [50, 90, 99, 99.9]))
    print("Численности A, B:", sizes, "доля A:", len(a) / len(data))
    chi, p = stats.chisquare(sizes)
    print(f"Проверка 50:50: χ²={chi:.4f}, p={p:.6f}")

    # Все разности ниже считаются в одном направлении: A минус B.
    planner = NormalIndPower()
    h = planner.solve_power(nobs1=len(a), ratio=len(b)/len(a), alpha=alpha, power=power)
    print(f"Минимальный обнаружимый эффект h={h:.5f}")
    rng = np.random.default_rng(42)
    names = ["retention_1", "retention_7"]
    pvalues = []
    effects, intervals = [], []
    for metric in names:
        pa, pb = a[metric].mean(), b[metric].mean()
        counts = [a[metric].sum(), b[metric].sum()]
        diff = pa - pb
        z, p = proportions_ztest(counts, sizes)
        pvalues.append(p)
        lo, hi = confint_proportions_2indep(counts[0], sizes[0], counts[1], sizes[1], method="wald")
        # Для признака 0/1 число успехов при перевыборке имеет биномиальное распределение.
        boot = (rng.binomial(len(a), pa, 5000) / len(a)
                - rng.binomial(len(b), pb, 5000) / len(b))
        print(f"\n{metric}: вернулись {counts}, доли {pa:.6f}, {pb:.6f}")
        print(f"A−B={diff*100:.4f} п.п., ДИ [{lo*100:.4f}, {hi*100:.4f}], z={z:.4f}, p={p:.6f}")
        print("Бутстреп ДИ, п.п.:", np.round(np.percentile(boot * 100, [2.5, 97.5]), 4))
        print(f"Относительное снижение {100*diff/pa:.3f}%, разница на 100000: {diff*100000:.1f}")
        detectable = pa - np.sin(np.arcsin(np.sqrt(pa)) - h / 2) ** 2
        print(f"Обнаружимое снижение: {detectable*100:.4f} п.п.")
        for delta in [0.005, 0.01, 0.02]:
            size = planner.solve_power(effect_size=proportion_effectsize(pa, pa-delta),
                                       alpha=alpha, power=power)
            print(f"Снижение {100*delta:.1f} п.п.: по {int(np.ceil(size))} игроков")
        effects.append(100*diff)
        intervals.append(100*(hi-lo)/2)
    plt.errorbar(effects, ["День 1", "День 7"], xerr=intervals, fmt="o", capsize=5)
    plt.axvline(0, color="gray", ls="--")
    plt.margins(y=0.45)
    plt.xlabel("Разность удержания A − B, п.п. (95 % ДИ)")
    save("retention.png")

    # Сравниваем все данные, затем исключаем ровно одну строку для проверки устойчивости.
    for title, part in [("Все", data), ("Без максимума", data.drop(largest))]:
        x = part.loc[part.version == "gate_30", "sum_gamerounds"]
        y = part.loc[part.version == "gate_40", "sum_gamerounds"]
        test = stats.ttest_ind(x, y, equal_var=False)
        ci = test.confidence_interval()
        print(f"{title}: средние {x.mean():.3f}, {y.mean():.3f}; медианы {x.median()}, {y.median()}")
        print(f"Уэлч: t={test.statistic:.4f}, p={test.pvalue:.6f}, ДИ [{ci.low:.3f}, {ci.high:.3f}]")
    rank = stats.mannwhitneyu(a.sum_gamerounds, b.sum_gamerounds, alternative="two-sided")
    print(f"Манн–Уитни: U={rank.statistic:.1f}, p={rank.pvalue:.6f}, A={rank.statistic/np.prod(np.array(sizes, dtype=float)):.4f}")
    names.append("раунды")
    pvalues.append(rank.pvalue)
    for method in ["bonferroni", "holm"]:
        reject, adjusted, _, _ = multipletests(pvalues, alpha=alpha, method=method)
        print(method)
        for metric, raw, corrected, decision in zip(names, pvalues, adjusted, reject):
            print(f"  {metric}: p={raw:.6f}, после поправки {corrected:.6f}, отклонить H0: {decision}")

    # A/A: случайно делим одних и тех же контрольных игроков на две половины.
    values = a.retention_7.to_numpy()
    mid = len(values) // 2
    aa = []
    for _ in range(5000):
        shuffled = rng.permutation(values)
        _, p = proportions_ztest([shuffled[:mid].sum(), shuffled[mid:].sum()], [mid, len(values)-mid])
        aa.append(p)
    aa = np.array(aa)
    hits = int((aa < alpha).sum())
    ci = stats.binomtest(hits, len(aa)).proportion_ci()
    print(f"A/A: p<0.05: {hits}/5000, доля {hits/5000:.4f}, ДИ [{ci.low:.4f}, {ci.high:.4f}]")
    print(f"A/A: p<0.01: {(aa < 0.01).mean():.4f}")

    # В каждой симуляции обе версии имеют одинаковое удержание. Порции накапливаются.
    block = min(sizes) // 10
    total = np.arange(1, 11) * block
    baseline = a.retention_7.mean()
    false_hits = np.zeros(3, dtype=int)
    for _ in range(2000):
        first = rng.binomial(block, baseline, 10).cumsum()
        second = rng.binomial(block, baseline, 10).cumsum()
        pooled = (first + second) / (2 * total)
        z = (first - second) / total / np.sqrt(pooled * (1-pooled) * 2 / total)
        p = 2 * stats.norm.sf(abs(z))
        false_hits += [p[-1] < alpha, min(p) < alpha, min(p) < alpha/10]
    print("Ложные срабатывания из 2000 (финал, 10 проверок, с поправкой):", false_hits)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].hist(aa, bins=np.linspace(0, 1, 21), edgecolor="white")
    axes[0].set(xlabel="p в A/A-тесте", ylabel="Количество повторов")
    axes[1].bar(["Финал", "10 проверок", "С поправкой"], false_hits/20)
    axes[1].axhline(5, color="gray", ls="--")
    axes[1].set_ylabel("Ложные срабатывания, %")
    save("checks.png")


if __name__ == "__main__":
    main()
