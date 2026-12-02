# -*- coding: utf-8 -*-
# Лабораторная работа 6. Принятие решений в условиях неопределённости
# Вариант 15. Адаптация расчётного примера из материалов курса.
# Файлы credit.csv, cookie_cats.csv, bike_hour.csv лежат рядом.

# ---------- Блок 1. Загрузка наборов и сверка ----------
from pathlib import Path
from importlib.metadata import version
import platform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

folder = Path(__file__).resolve().parent
print("Python", platform.python_version())
for library in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib"]:
    print(library, version(library))

cr = pd.read_csv(folder / "credit.csv")        # ситуация (а): заявки на кредит
cc = pd.read_csv(folder / "cookie_cats.csv")   # ситуация (б): A/B-тест из ЛР 4
bk = pd.read_csv(folder / "bike_hour.csv")     # ситуация (в): почасовой прокат
print("credit.csv:", cr.shape,
      " доля плохих заёмщиков %.3f" % cr.bad.mean())
print("cookie_cats.csv:", cc.shape)
print("bike_hour.csv:", bk.shape, " дней %d, средний спрос в час %.2f"
      % (bk.dteday.nunique(), bk.cnt.mean()))


# ---------- Блок 2. Вероятность дефолта и её калибровка ----------
# Пол, семейное положение и гражданство в модель не включаются
CAT = [c for c in cr.select_dtypes(exclude="number").columns
       if c not in ("personal", "foreign")]
NUM = ["duration", "amount", "rate", "residence", "n_credits",
       "dependents"]
yc = cr.bad.to_numpy()


def credit_model(cats, numeric=NUM):
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"),
         cats),
        ("num", StandardScaler(), numeric)])
    return make_pipeline(prep, LogisticRegression(max_iter=2000))


cv = StratifiedKFold(10, shuffle=True, random_state=42)
# Вероятность для каждой заявки даёт модель, которая её не видела
p = cross_val_predict(credit_model(CAT), cr, yc, cv=cv,
                      method="predict_proba")[:, 1]
print("признаков: %d категориальных, %d числовых"
      % (len(CAT), len(NUM)))
print("площадь под ROC-кривой (AUC): %.4f" % roc_auc_score(yc, p))
bins = pd.cut(p, [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1])
cal = pd.DataFrame({"p": p, "y": yc}).groupby(bins, observed=True).agg(
    заявок=("y", "size"), прогноз=("p", "mean"), факт=("y", "mean"))
print(cal.round(3).to_string())


# ---------- Блок 3. Порог решения по ожидаемым потерям ----------
C_BAD, C_GOOD = 5.0, 1.0   # одобрить плохого; отказать хорошему (у.е.)
p_star = C_GOOD / (C_GOOD + C_BAD)


def credit_loss(prob, th, y=yc):
    """Средние потери на заявку: одобряем, если вероятность < порога."""
    ok = prob < th
    return (C_BAD * (ok & (y == 1)).sum()
            + C_GOOD * (~ok & (y == 0)).sum()) / len(y)


# Те же десять разбиений позволяют отдельно оценить влияние исключения возраста.
p_age = cross_val_predict(credit_model(CAT, NUM + ["age"]), cr, yc, cv=cv,
                          method="predict_proba")[:, 1]
for label, prob in [("С возрастом", p_age), ("Без возраста", p)]:
    print(f"{label}: AUC {roc_auc_score(yc, prob):.4f}, потери при 0.5 {credit_loss(prob, 0.5):.4f}, при p* {credit_loss(prob, p_star):.4f}")

print("порог по потерям p* = %.4f" % p_star)
for name, th in (("порог 0,5", 0.5), ("порог p*", p_star),
                 ("одобрять всех", 1.01), ("отказывать всем", 0.0)):
    ok = p < th
    bad_ok = yc[ok].mean() * 100 if ok.any() else np.nan
    print("  %-16s одобрено %5.1f %%, плохих %4.1f %%, потери %.4f"
          % (name, ok.mean() * 100, bad_ok, credit_loss(p, th)))
grid = np.round(np.arange(0.02, 0.81, 0.01), 2)
curve = np.array([credit_loss(p, t) for t in grid])
print("наименьшие потери на сетке: %.4f при пороге %.2f"
      % (curve.min(), grid[curve.argmin()]))
rng = np.random.default_rng(42)
diff = np.empty(2000)
for b in range(2000):
    ix = rng.integers(0, len(yc), len(yc))
    diff[b] = (credit_loss(p[ix], 0.5, yc[ix])
               - credit_loss(p[ix], p_star, yc[ix]))
lo, hi = np.percentile(diff, [2.5, 97.5])
print("выигрыш порога p* над порогом 0,5: %.4f у.е. на заявку"
      % diff.mean())
print("  бутстрап 95%% ДИ [%.4f; %.4f]" % (lo, hi))


# ---------- Блок 4. Чувствительность к соотношению цен ошибок ----------
print("цена одобрения плохого (отказ хорошему = 1):")
for c_bad in (2.0, 5.0, 10.0):
    th = 1 / (1 + c_bad)
    ok = p < th
    loss = (c_bad * (ok & (yc == 1)).sum()
            + (~ok & (yc == 0)).sum()) / len(yc)
    loss05 = (c_bad * ((p < 0.5) & (yc == 1)).sum()
              + ((p >= 0.5) & (yc == 0)).sum()) / len(yc)
    print("  %4.0f: порог %.3f, одобрено %5.1f %%, потери %.4f"
          % (c_bad, th, ok.mean() * 100, loss))
    print("        при пороге 0,5 потери %.4f" % loss05)


# ---------- Блок 5. Ценность информации о счёте заёмщика ----------
cat_no = [c for c in CAT if c != "checking"]
p_no = cross_val_predict(credit_model(cat_no), cr, yc, cv=cv,
                         method="predict_proba")[:, 1]
print("без сведений о счёте: AUC %.4f, потери при p* %.4f"
      % (roc_auc_score(yc, p_no), credit_loss(p_no, p_star)))
print("со сведениями о счёте: AUC %.4f, потери при p* %.4f"
      % (roc_auc_score(yc, p), credit_loss(p, p_star)))
print("ценность сведений о счёте: %.4f у.е. на заявку"
      % (credit_loss(p_no, p_star) - credit_loss(p, p_star)))
# Ожидаемые потери решения при известной вероятности p: min(5p, 1 - p)
el = np.minimum(C_BAD * p, C_GOOD * (1 - p))
print("ожидаемые потери по модели: %.4f у.е. на заявку" % el.mean())
print("  при полной информации потери равны 0, поэтому EVPI = %.4f"
      % el.mean())


# ---------- Блок 6. Апостериорное распределение эффекта ----------
A = cc[cc.version == "gate_30"]
B = cc[cc.version == "gate_40"]
M0, S0 = 0.0, 2.0          # априорное распределение: среднее 0, стандартное отклонение 2 п.п.
post = {}
for m in ("retention_1", "retention_7"):
    pa, pb = A[m].mean(), B[m].mean()
    est = (pb - pa) * 100                       # gate_40 минус gate_30
    se = 100 * np.sqrt(pa * (1 - pa) / len(A) + pb * (1 - pb) / len(B))
    prec = 1 / S0 ** 2 + 1 / se ** 2
    m1 = (M0 / S0 ** 2 + est / se ** 2) / prec
    s1 = prec ** -0.5
    post[m] = (m1, s1)
    lo, hi = stats.norm.ppf([0.025, 0.975], m1, s1)
    print("%s: оценка %.4f п. п. (ст. ошибка %.4f)" % (m, est, se))
    print("  апостериорное: среднее %.4f, ст. откл. %.4f" % (m1, s1))
    print("  95 %% апостериорный интервал [%.4f; %.4f]" % (lo, hi))
    print("  P(gate_40 хуже) = %.4f" % stats.norm.cdf(0, m1, s1))
    print("  P(хуже более чем на 0,5 п. п.) = %.4f"
          % stats.norm.cdf(-0.5, m1, s1))


# ---------- Блок 7. Ценность информации и объём эксперимента ----------
N_FUT = 1_000_000   # будущие игроки
VAL = 1.0           # ценность игрока, вернувшегося через 7 дней, у.е.
K = N_FUT * VAL / 100         # выгода от 1 п. п. удержания


def e_pos(mu, sd):
    """E[max(X, 0)] для X ~ N(mu, sd^2)."""
    z = mu / sd
    return sd * stats.norm.pdf(z) + mu * stats.norm.cdf(z)


print("EVPI до эксперимента: %.1f у.е." % (K * e_pos(M0, S0)))
for m, (m1, s1) in post.items():
    print("EVPI после эксперимента (%s): %.2f у.е."
          % (m, K * (e_pos(m1, s1) - max(m1, 0))))
pr = cc.retention_7.mean()
v1 = 2 * pr * (1 - pr) * 1e4        # дисперсия разности долей при n = 1
n_grid = np.arange(500, 200_001, 500)
se_n = np.sqrt(v1 / n_grid)
# разброс будущей апостериорной оценки
sd_pre = S0 ** 2 / np.sqrt(S0 ** 2 + se_n ** 2)
value = (N_FUT - 2 * n_grid) * VAL / 100 * sd_pre * stats.norm.pdf(0)
best = n_grid[value.argmax()]
print("ожидаемая выгода при n игроков в группе (retention_7):")
for n in (1000, 5000, 10_000, best, 45_000, 100_000, 200_000):
    i = np.searchsorted(n_grid, n)
    print("  n = %6d: ошибка оценки %.3f п. п., выгода %.1f у.е."
          % (n, se_n[i], value[i]))
print("наилучший объём группы: %d, фактический: %d и %d"
      % (best, len(A), len(B)))


# ---------- Блок 8. Модель спроса и конформный интервал ----------
F = ["yr", "season", "mnth", "hr", "holiday", "weekday", "workingday",
     "weathersit", "temp", "atemp", "hum", "windspeed"]
X = bk[F].to_numpy(float)
y = bk.cnt.to_numpy(float)
days = bk.dteday.unique()
order = np.random.default_rng(42).permutation(days)
nd = len(days)
part = pd.Series("test", index=days)
part[order[:nd // 2]] = "train"           # половина дней: обучение
part[order[nd // 2:3 * nd // 4]] = "cal"  # четверть: калибровка
pt = bk.dteday.map(part).to_numpy()
tr, ca, te = (pt == s for s in ("train", "cal", "test"))
rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                           oob_score=True, random_state=42, n_jobs=1)
rf.fit(X[tr], y[tr])
yh = rf.predict(X)
err = np.abs(y - yh)
k = int(np.ceil((ca.sum() + 1) * 0.9))
q = np.sort(err[ca])[k - 1]
print("записей: обучение %d, калибровка %d, проверка %d"
      % (tr.sum(), ca.sum(), te.sum()))
print("средняя абсолютная ошибка на проверке: %.2f" % err[te].mean())
print("90 %% интервал: прогноз ± %.2f (k = %d), покрытие %.4f"
      % (q, k, (err[te] <= q).mean()))
season = bk.season.to_numpy()
for v in sorted(np.unique(season)):
    m = te & (season == v)
    print(f"  сезон {v}, n={m.sum()}, покрытие {(err[m] <= q).mean():.4f}")
# ---------- Блок 9. Конформный интервал с учётом разброса ----------
# Модель разброса обучается на ошибках вне выборки (out-of-bag)
r_oob = np.abs(y[tr] - rf.oob_prediction_)
sd_rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=10,
                              random_state=42, n_jobs=1)
sd_rf.fit(X[tr], r_oob)
s = sd_rf.predict(X) + 1.0             # +1 защищает от деления на ноль
score = err / s
qn = np.sort(score[ca])[k - 1]
print("множитель %.4f; покрытие %.4f; средняя ширина %.2f (была %.2f)"
      % (qn, (score[te] <= qn).mean(), 2 * (qn * s[te]).mean(), 2 * q))
for v in sorted(np.unique(season)):
    m = te & (season == v)
    print(f"  сезон {v}, покрытие {(score[m] <= qn).mean():.4f}, ширина {2*(qn*s[m]).mean():.2f}")

# ---------- Блок 10. Интервал при изменении условий ----------
y11 = (bk.yr == 0).to_numpy()
d11 = np.sort(bk.dteday[y11].unique())
trT = bk.dteday.isin(d11[:int(len(d11) * 0.75)]).to_numpy()
caT = y11 & ~trT                      # последняя четверть 2011 г.
teT = ~y11                            # весь 2012 г.
rf2 = RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                            random_state=42, n_jobs=1)
rf2.fit(X[trT], y[trT])
yh2 = rf2.predict(X)
err2 = np.abs(y - yh2)
k2 = int(np.ceil((caT.sum() + 1) * 0.9))
q2 = np.sort(err2[caT])[k2 - 1]
print("средний спрос в час: 2011 г. %.2f, 2012 г. %.2f"
      % (y[y11].mean(), y[~y11].mean()))
print("обучение и калибровка на 2011 г.: прогноз ± %.2f" % q2)
print("покрытие в 2012 г.: %.4f; доля часов, где спрос выше интервала:"
      " %.4f" % ((err2[teT] <= q2).mean(), (y - yh2 > q2)[teT].mean()))


# ---------- Блок 11. Сколько велосипедов держать готовыми ----------
C_SHORT = 3.0   # упущенная поездка, у.е.
C_IDLE = 0.5    # час простоя готового велосипеда, у.е.
tau = C_SHORT / (C_SHORT + C_IDLE)


def bike_loss(Q, D):
    return (C_SHORT * np.maximum(D - Q, 0)
            + C_IDLE * np.maximum(Q - D, 0))


def cvar(L, a=0.95):
    """Средние потери в худших (1 - a) случаев."""
    return L[L >= np.quantile(L, a)].mean()


res = y - yh
rules = {"точечный прогноз": yh,
         "прогноз + квантиль ошибки": yh + np.quantile(res[ca], tau),
         "с учётом разброса":
             yh + np.quantile(res[ca] / s[ca], tau) * s}
print("уровень квантиля по ценам ошибок: %.4f" % tau)
for name, Q in rules.items():
    L = bike_loss(Q[te], y[te])
    print("  %-26s потери %.3f, CVaR %.2f, нехватка %.1f %%"
          % (name, L.mean(), cvar(L), (y[te] > Q[te]).mean() * 100))
print("правило с учётом разброса при разном уровне квантиля:")
for t in (0.5, 0.7, 0.8, tau, 0.9, 0.95, 0.98):
    Q = yh + np.quantile(res[ca] / s[ca], t) * s
    L = bike_loss(Q[te], y[te])
    print("  уровень %.3f: средние потери %.3f, CVaR %.2f"
          % (t, L.mean(), cvar(L)))


# ---------- Блок 12. Устойчивость решения при росте спроса ----------
res2 = y - yh2
for t in (tau, 0.95):
    Q = yh2 + np.quantile(res2[caT], t)
    L11, L12 = bike_loss(Q[caT], y[caT]), bike_loss(Q[teT], y[teT])
    print("уровень %.3f: потери на калибровке (2011 г.) %.2f"
          % (t, L11.mean()))
    print("  2012 г.: потери %.2f, CVaR %.1f, нехватка в %.1f %% часов"
          % (L12.mean(), cvar(L12), (y[teT] > Q[teT]).mean() * 100))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3, C4 = "#1f5fa8", "#d1495b", "#2a9d8f", "#7a7a7a"


def tag(ax, t):
    ax.set_title(t, loc="left", fontweight="bold")


# ---------- Рисунок 1. Кредит: калибровка и потери ----------

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot([0, 1], [0, 1], color=C4, ls="--", lw=1, label="идеальная калибровка")
ax[0].plot(cal["прогноз"], cal["факт"], "o-", color=C1,
           label="модель (группы заявок)")
ax[0].set_xlabel("предсказанная вероятность дефолта")
ax[0].set_ylabel("фактическая доля плохих заёмщиков")
ax[0].legend(frameon=False, loc="upper left")
tag(ax[0], "а")
ax[1].plot(grid, curve, color=C1, lw=2)
for th, col, lab in ((p_star, C3, "p* = 1/6"), (0.5, C2, "0,5")):
    ax[1].axvline(th, color=col, ls="--", lw=1.2)
    ax[1].text(th + 0.01, 1.32, lab, color=col)
ax[1].axhline(0.7, color=C4, ls=":", lw=1)
ax[1].text(0.55, 0.72, "отказывать всем", color=C4)
ax[1].set_xlabel("порог одобрения по вероятности дефолта")
ax[1].set_ylabel("средние потери на заявку, у.е.")
ax[1].set_ylim(0.4, 1.45)
tag(ax[1], "б")
fig.tight_layout()
fig.savefig(folder / "fig1_credit.png", dpi=200)

# ---------- Рисунок 2. Cookie Cats: знание об эффекте и объём ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
xs = np.linspace(-6, 6, 900)
ax[0].plot(xs, stats.norm.pdf(xs, M0, S0), color=C4, lw=1.5,
           label="до эксперимента")
for m, col, lab in (("retention_1", C3, "после: удержание 1 день"),
                    ("retention_7", C1, "после: удержание 7 дней")):

    m1, s1 = post[m]
    ax[0].plot(xs, stats.norm.pdf(xs, m1, s1), color=col, lw=2, label=lab)
ax[0].axvline(0, color="k", lw=0.8)
ax[0].set_xlabel("эффект gate_40 по сравнению с gate_30, п. п.")
ax[0].set_ylabel("плотность")
ax[0].legend(frameon=False, loc="upper right")
tag(ax[0], "а")
ax[1].plot(n_grid / 1000, value, color=C1, lw=2)
ax[1].axvline(best / 1000, color=C3, ls="--", lw=1.2, label="Оптимум")
ax[1].axvline(45, color=C2, ls=":", lw=1.2, label="Фактически")
ax[1].legend(frameon=False, loc="upper right")

ax[1].set_xlabel("игроков в каждой группе, тыс.")
ax[1].set_ylabel("ожидаемая выгода, у.е.")
tag(ax[1], "б")
fig.tight_layout()
fig.savefig(folder / "fig2_cookie.png", dpi=200)

# ---------- Рисунок 3. Прокат: интервалы и покрытие ----------
day = sorted(bk.dteday[te].unique())[40]
m = (bk.dteday == day).to_numpy()
hrs = bk.hr[m].to_numpy()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].fill_between(hrs, np.maximum(yh[m] - q, 0), yh[m] + q, color=C4, alpha=0.25,
                   label="одна ширина для всех")
ax[0].fill_between(hrs, np.maximum(yh[m] - qn * s[m], 0), yh[m] + qn * s[m], color=C1,
                   alpha=0.3, label="с учётом разброса")
ax[0].plot(hrs, y[m], "o-", color="k", ms=3, lw=1, label="фактический спрос")
ax[0].set_xlabel("час суток (%s)" % day)
ax[0].set_ylabel("поездок в час")
ax[0].legend(frameon=False, loc="upper left")
tag(ax[0], "а")

groups = [(f"Сезон {v}", season, v) for v in sorted(np.unique(season))]
c0 = [(err[te & (g == v)] <= q).mean() for _, g, v in groups]
c1 = [(score[te & (g == v)] <= qn).mean() for _, g, v in groups]
xx = np.arange(len(groups))
ax[1].bar(xx - 0.2, c0, 0.4, color=C4, label="одна ширина")
ax[1].bar(xx + 0.2, c1, 0.4, color=C1, label="с учётом разброса")
ax[1].axhline(0.9, color=C2, ls="--", lw=1)
ax[1].set_xticks(xx)
ax[1].set_xticklabels([g[0] for g in groups])
ax[1].set_ylim(0.6, 1.08)
ax[1].set_ylabel("доля часов внутри 90 % интервала")
ax[1].legend(frameon=False, loc="upper center", ncol=2)
tag(ax[1], "б")
fig.tight_layout()
fig.savefig(folder / "fig3_bike_intervals.png", dpi=200)

# ---------- Рисунок 4. Интервал при росте спроса ----------

dd = pd.DataFrame({"date": pd.to_datetime(bk.dteday), "y": y,
                   "out": np.abs(y - yh2) > q2})
daily = dd.groupby("date").y.mean()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
ax[0].plot(daily.index, daily.values, color=C1, lw=0.8)
ax[0].axvspan(pd.Timestamp("2011-01-01"), pd.Timestamp("2011-12-31"),
              color=C4, alpha=0.15, label="обучение и калибровка")
ax[0].set_ylabel("средний спрос за день, поездок в час")
import matplotlib.dates as mdates
ax[0].xaxis.set_major_locator(mdates.MonthLocator([1, 7]))
ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
ax[0].legend(frameon=False, loc="upper left")
tag(ax[0], "а")
d12 = dd[~y11]
cov = 1 - d12.groupby(d12.date.dt.month).out.mean()
ax[1].bar(cov.index, cov.values, color=C1)
ax[1].axhline(0.9, color=C2, ls="--", lw=1)
ax[1].set_xlabel("месяц 2012 г.")
ax[1].set_ylabel("доля часов внутри интервала")
ax[1].set_xticks(range(1, 13))
tag(ax[1], "б")
fig.tight_layout()
fig.savefig(folder / "fig4_bike_shift.png", dpi=200)

# ---------- Рисунок 5. Решение о числе велосипедов ----------

lev = np.linspace(0.5, 0.99, 50)
ml, cv5 = [], []
for t in lev:
    Q = yh + np.quantile(res[ca] / s[ca], t) * s
    L = bike_loss(Q[te], y[te])
    ml.append(L.mean())
    cv5.append(cvar(L))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(lev, ml, color=C1, lw=2, label="средние потери")
ax[0].axvline(tau, color=C3, ls="--", lw=1.2)
ax[0].text(tau - 0.11, 58, "уровень\nпо ценам", color=C3)
ax[0].set_xlabel("уровень квантиля прогноза спроса")
ax[0].set_ylabel("средние потери в час, у.е.", color=C1)
a2 = ax[0].twinx()
a2.plot(lev, cv5, color=C2, lw=2, ls="--")
a2.set_ylabel("CVaR (худшие 5 % часов), у.е.", color=C2)
a2.spines["top"].set_visible(False)
tag(ax[0], "а")

vals = {}
for t in (tau, 0.95):
    Q = yh2 + np.quantile(res2[caT], t)
    vals[t] = (bike_loss(Q[caT], y[caT]).mean(),
               bike_loss(Q[teT], y[teT]).mean())
xx = np.arange(2)
ax[1].bar(xx - 0.2, [vals[tau][0], vals[tau][1]], 0.4, color=C1,
          label="уровень 0,857")
ax[1].bar(xx + 0.2, [vals[0.95][0], vals[0.95][1]], 0.4, color=C3,
          label="уровень 0,95")
ax[1].set_xticks(xx)
ax[1].set_xticklabels(["конец 2011 г.\n(калибровка)", "2012 г.\n(рост спроса)"])
ax[1].set_ylabel("средние потери в час, у.е.")
ax[1].legend(frameon=False, loc="upper left")
tag(ax[1], "б")
fig.tight_layout()
fig.savefig(folder / "fig5_bike_decision.png", dpi=200)
print("рисунки сохранены")
