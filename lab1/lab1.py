"""ЛР1, вариант 15. Запуск: python lab1.py"""
from itertools import product
from math import comb
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")  # Сохраняем рисунки без открытия окон.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import statsmodels
from statsmodels.stats.diagnostic import lilliefors

ROOT = Path(__file__).resolve().parent
ALPHA = 0.05


def ranks(values):
    """Места считаются с единицы; равные значения делят занятые места."""
    ordered = sorted(values)
    result = []
    for value in values:
        first = ordered.index(value) + 1
        last = first + ordered.count(value) - 1
        result.append((first + last) / 2)
    return np.array(result)


def control(sub):
    # Контрольный опыт: только 10 пар, поэтому все 1024 комбинации помещаются в памяти.
    d = sub.d.to_numpy()
    r = ranks(abs(d))
    sub = sub.assign(abs_d=abs(d), rank=r, sign=np.sign(d).astype(int))
    print(sub.to_string(index=False))
    s = sum(d > 0)
    wp, wm = sum(r[d > 0]), sum(r[d < 0])
    counts, weights = [], []
    for signs in product([0, 1], repeat=len(d)):
        counts.append(sum(signs))
        weights.append(np.dot(signs, r))
    counts, weights = np.array(counts), np.array(weights)
    # Двусторонний тест считает оба хвоста симметричного распределения.
    ps = np.mean(abs(counts - counts.mean()) >= abs(s - counts.mean()))
    pw = np.mean(abs(weights - weights.mean()) >= abs(wp - weights.mean()))
    z = (min(wp, wm) - weights.mean() + 0.5) / weights.std()
    library = stats.wilcoxon(d, method="approx", correction=True)
    print(f"S={s}, W+={wp:g}, W-={wm:g}; перебрано {len(counts)} расстановок")
    print("S: значение / число расстановок", dict(zip(*np.unique(counts, return_counts=True))))
    print("W+: значение / число расстановок", dict(zip(*np.unique(weights, return_counts=True))))
    print("По определению | SciPy")
    print("Совпадение всех рангов:", np.array_equal(r, stats.rankdata(abs(d))))
    print(f"S: p={ps:.8f} | {stats.binomtest(s, len(d)).pvalue:.8f}")
    print(f"W: p={pw:.8f} | {stats.wilcoxon(d, method='exact').pvalue:.8f}")
    print(f"z={z:.5f} | {library.zstatistic:.5f}; p={2*stats.norm.cdf(z):.6f} | {library.pvalue:.6f}")
    print(f"E(S)={counts.mean():g}, Var(S)={counts.var():g}, E(W+)={weights.mean():g}, Var(W+)={weights.var():g}")


def exact_w(d):
    # Каждая новая пара либо добавляет ранг к W+, либо оставляет сумму прежней.
    # Двойные ранги позволяют работать и с полуцелыми рангами.
    r = (2 * ranks(abs(d))).astype(int)
    ways = np.zeros(r.sum() + 1, dtype=int)
    ways[0] = 1
    for rank in r:
        ways[rank:] += ways[:-rank].copy()
    tail = min(r[d > 0].sum(), r[d < 0].sum())
    return min(1.0, 2 * ways[:tail + 1].sum() / 2**len(d))


def power(d):
    # Каждая строка — отдельный опыт. Доля отклонений H0 оценивает мощность.
    n = d.shape[1]
    pos = (d > 0).sum(axis=1)
    ps = 2 * stats.binom.cdf(np.minimum(pos, n-pos), n, 0.5)
    pw = stats.wilcoxon(d, axis=1, method="approx", correction=True).pvalue
    pt = stats.ttest_1samp(d, 0, axis=1).pvalue
    return [np.mean(p < ALPHA) for p in (pt, pw, ps)]


print("СРЕДА", platform.python_version(), "NumPy", np.__version__, "pandas", pd.__version__,
      "SciPy", scipy.__version__, "statsmodels", statsmodels.__version__, "matplotlib", matplotlib.__version__)
raw = pd.read_csv(ROOT / "immer.csv")
raw["d"] = (raw.Y1 - raw.Y2).round(1)  # Точность исходных измерений — десятые.
df = raw[raw.site.isin(["UF", "W", "GR", "D"])]
d = df.d.to_numpy()
n = len(d)
print("СВЕРКА: n, среднее и медиана разностей")
for name, data in [("Все данные",raw), ("Вариант 15",df)]:
    print(name, len(data), round(data.d.mean(),4), data.d.median())
print("НОРМАЛЬНОСТЬ")
q1, q3 = np.percentile(d, [25,75])
lo, hi = q1-1.5*(q3-q1), q3+1.5*(q3-q1)
print(f"SD={d.std(ddof=1):.4f}, асимметрия={stats.skew(d,bias=False):.4f}, эксцесс={stats.kurtosis(d,bias=False):.4f}")
print(f"Q1={q1}, Q3={q3}, границы Тьюки {lo:.3f}, {hi:.3f}; выделены {d[(d<lo)|(d>hi)]}")
print("Шапиро–Уилк:", stats.shapiro(d))
print("КОНТРОЛЬ UF И D")
control(df[df.site.isin(["UF","D"])])
print("ПОЛНАЯ ВЫБОРКА ВАРИАНТА")
s = int(sum(d>0))
p_sign = 2*sum(comb(n,k) for k in range(min(s,n-s)+1))/2**n
r = ranks(abs(d))
wp = sum(r[d>0])
mu, sd = d.mean(), d.std(ddof=1)
t = stats.ttest_rel(df.Y1,df.Y2)
u = stats.mannwhitneyu(df.Y1,df.Y2,alternative="two-sided")
ks = stats.ks_2samp(df.Y1,df.Y2,method="exact")
lf_stat, lf_p = lilliefors(d,dist="norm")
summary = [
    ("Знаки",s,p_sign), ("Уилкоксон W+",wp,exact_w(d)), ("Парный t",t.statistic,t.pvalue),
    ("Манн–Уитни U",u.statistic,u.pvalue), ("КС двух выборок",ks.statistic,ks.pvalue),
    ("КС с оценёнными параметрами*",*stats.kstest(d,"norm",args=(mu,sd))[:2]),
    ("Лиллиефорс",lf_stat,lf_p), ("КС для N(0,26²)",*stats.kstest(d,"norm",args=(0,26))[:2])]
print("Критерий | статистика | p | отклонение при 0.05 / 0.01")
for name, value, p in summary:
    print(f"{name}: {value:.5f} | {p:.7f} | {p<0.05} / {p<0.01}")
print("Знаки, сверка SciPy:", stats.binomtest(s,n).pvalue)
print("Уилкоксон, W- и SciPy:", sum(r[d<0]),stats.wilcoxon(d,method="exact"))
print("Вероятность превосходства при сравнении всех межгодовых пар:",u.statistic/n**2)
print("УСТОЙЧИВОСТЬ")
for i in np.argsort(-abs(d))[:3]:
    sample = np.delete(d,i)
    print(df.site.iloc[i],df.variety.iloc[i],d[i], "p_t, p_W:", stats.ttest_1samp(sample,0).pvalue,exact_w(sample))
damaged = d.copy()
damaged[6] -= 300
print("Искажение строки 7 на -300; p_t, p_W:",stats.ttest_1samp(damaged,0).pvalue,exact_w(damaged))
print("МОЩНОСТЬ: сдвиг | Стьюдент | Уилкоксон | знаки")
rng = np.random.default_rng(42)
deltas = [0,0.2,0.4,0.6]
powers = []
for delta in deltas:
    trials = rng.laplace(0,1/np.sqrt(2),(10000,n)) + delta
    rates = power(trials)
    powers.append(rates)
    print(delta, *(f"{v:.4f}" for v in rates))
print("ЭФФЕКТ")
walsh = sorted((d[i]+d[j])/2 for i in range(n) for j in range(i,n))
hl = np.median(walsh)
k = int(np.floor(n*(n+1)/4 + stats.norm.ppf(ALPHA/2)*np.sqrt(n*(n+1)*(2*n+1)/24)))
print(f"Средних Уолша {len(walsh)}, k={k}, Ходжес–Леман={hl:.3f}, приближённый 95% ДИ [{walsh[k]:.3f}; {walsh[-k-1]:.3f}]")
print("Медиана, среднее и 95% ДИ среднего:",np.median(d),mu,stats.t.interval(0.95,n-1,loc=mu,scale=stats.sem(d)))
print(f"Сдвиг относительно медианы 1932 года: {100*hl/df.Y2.median():.2f}%")

# Три рисунка сохраняются рядом с программой.
fig, ax = plt.subplots(1,3,figsize=(10,3.3),layout="constrained")
ax[0].boxplot(d); ax[0].set(title="Размах",ylabel="Разность урожайности")
ax[1].hist(d,bins=7,edgecolor="white"); ax[1].set(title="Распределение",xlabel="Разность",ylabel="Число пар")
stats.probplot(d,plot=ax[2]); ax[2].set(title="Нормальный Q–Q график",xlabel="Теоретические квантили",ylabel="Разности")
fig.savefig(ROOT/"normality.png",dpi=150)
fig, ax = plt.subplots(figsize=(6,3),layout="constrained")
for year, values in [("1931",df.Y1),("1932",df.Y2)]:
    ax.ecdf(values,label=year)
ax.set(xlabel="Урожайность, ед.",ylabel="Доля наблюдений"); ax.legend()
fig.savefig(ROOT/"seasons.png",dpi=150)
fig, ax = plt.subplots(figsize=(6,3),layout="constrained")
for col,label in enumerate(["Стьюдент","Уилкоксон","Знаки"]):
    ax.plot(deltas,np.array(powers)[:,col],marker="o",label=label)
ax.set(xlabel="Сдвиг в единицах стандартного отклонения",ylabel="Доля отклонений H₀",ylim=(0,1)); ax.legend()
fig.savefig(ROOT/"power.png",dpi=150)
