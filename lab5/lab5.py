# -*- coding: utf-8 -*-
# Лабораторная работа 5. Оценка эффекта воздействия по данным наблюдений
# Вариант 15. Основа: расчётный пример из материалов курса.
# Файлы nsw_cps.csv, lmb.csv, castle.csv, smoking.csv лежат рядом.

# ---------- Блок 1. Загрузка наборов и сверка ----------
from pathlib import Path
from importlib.metadata import version
import platform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold

folder = Path(__file__).resolve().parent
print("Python", platform.python_version())
for name in ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "matplotlib"]:
    print(name, version(name))

d = pd.read_csv(folder / "nsw_cps.csv")      # ситуация (а)
lmb = pd.read_csv(folder / "lmb.csv")        # ситуация (б)
cas = pd.read_csv(folder / "castle.csv")     # ситуация (в)
smk = pd.read_csv(folder / "smoking.csv")    # ситуация (г)

print("nsw_cps.csv:", d.shape)
print(d.groupby(["sample", "treat"]).agg(
    человек=("re78", "size"), re75_ср=("re75", "mean"),
    re78_ср=("re78", "mean")).round(2).to_string())
print("lmb.csv:", lmb.shape, " castle.csv:", cas.shape,
      " smoking.csv:", smk.shape)


# Вспомогательные функции, используемые в нескольких блоках
def ols(y, X, groups=None):
    """МНК с константой; устойчивые (HC1) или кластерные ошибки."""
    X = np.column_stack([np.ones(len(y)), X])
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    if groups is None:
        meat = (X * e[:, None] ** 2).T @ X
        meat *= len(y) / (len(y) - X.shape[1])
    else:
        s = pd.DataFrame(X * e[:, None]).groupby(groups).sum().values
        meat = s.T @ s
    V = XtXi @ meat @ XtXi
    return b, np.sqrt(np.diag(V)), len(y) - X.shape[1]


def smd(x, t, w=None):
    """Стандартизованная разность средних (формула 7)."""
    s = np.sqrt((x[t == 1].var(ddof=1) + x[t == 0].var(ddof=1)) / 2)
    if w is None:
        m0 = x[t == 0].mean()
    else:
        m0 = np.average(x[t == 0], weights=w[t == 0])
    return (x[t == 1].mean() - m0) / s


# ---------- Блок 2. Экспериментальный эталон и наивное сравнение ----------
nsw = d[d["sample"] == "NSW"]
y1 = nsw.loc[nsw.treat == 1, "re78"].to_numpy()
y0 = nsw.loc[nsw.treat == 0, "re78"].to_numpy()
att_exp = y1.mean() - y0.mean()
se_exp = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
print("эксперимент NSW: участники %.2f, контроль %.2f"
      % (y1.mean(), y0.mean()))
print("  эталонный эффект %.2f, 95%% ДИ [%.2f; %.2f]"
      % (att_exp, att_exp - 1.96 * se_exp, att_exp + 1.96 * se_exp))

o = pd.concat([nsw[nsw.treat == 1], d[d["sample"] == "CPS"]],
              ignore_index=True)          # участники NSW + выборка CPS
y = o.re78.to_numpy()
T = o.treat.to_numpy()
naive = y[T == 1].mean() - y[T == 0].mean()
print("наблюдательная выборка: %d участников, %d контрольных"
      % (T.sum(), (T == 0).sum()))
print("  наивная разность средних %.2f" % naive)
print("  смещение отбора (наивная минус эталон) %.2f" % (naive - att_exp))

# ---------- Блок 3. Баланс до корректировки и «плохой контроль» ----------
X0 = ["age", "educ", "black", "hisp", "marr", "nodegree", "re74", "re75"]
print("SMD до корректировки:")
for v in X0:
    print("  %-9s участники %9.2f  CPS %9.2f  SMD %6.3f"
          % (v, o.loc[T == 1, v].mean(), o.loc[T == 0, v].mean(),
             smd(o[v].to_numpy(), T)))
# Условие на переменную после воздействия: только работавшие в 1978 г.
emp = nsw.re78 > 0
e1 = nsw.loc[emp & (nsw.treat == 1), "re78"]
e0 = nsw.loc[emp & (nsw.treat == 0), "re78"]
print("эксперимент, только работавшие в 1978 г.: %d и %d человек"
      % (len(e1), len(e0)))
print("  доля работавших: участники %.4f, контроль %.4f"
      % (emp[nsw.treat == 1].mean(), emp[nsw.treat == 0].mean()))
print("  разность средних %.2f (эталон %.2f)"
      % (e1.mean() - e0.mean(), att_exp))

# ---------- Блок 4. Регрессионная корректировка ----------
o["u74"] = (o.re74 == 0).astype(int)
o["u75"] = (o.re75 == 0).astype(int)
o["age2"] = o.age ** 2
o["educ2"] = o.educ ** 2
o["re74_2"] = o.re74 ** 2
o["re75_2"] = o.re75 ** 2
o["educ_re74"] = o.educ * o.re74
XF = X0 + ["u74", "u75", "age2", "educ2", "re74_2", "re75_2", "educ_re74"]
for name, cols in (("линейная, 8 факторов", X0),
                   ("расширенная, 15 признаков", XF)):
    b, se, df_ = ols(y, np.column_stack([T, o[cols].to_numpy()]))
    lo, hi = b[1] - 1.96 * se[1], b[1] + 1.96 * se[1]
    print("регрессия (%s):\n  эффект %.2f, 95%% ДИ [%.2f; %.2f], t = %.4f"
          % (name, b[1], lo, hi, b[1] / se[1]))
t_reg, df_reg = b[1] / se[1], df_

# ---------- Блок 5. Оценка склонности: перекрытие, сопоставление, IPW ----------
Xs = o[X0].to_numpy()
mu, sd = Xs.mean(0), Xs.std(0)


def pscore(Xm, t):
    lr = LogisticRegression(C=1e6, max_iter=5000)
    lr.fit((Xm - mu) / sd, t)
    return lr.predict_proba((Xm - mu) / sd)[:, 1]


def att_match(yv, t, ps):
    """Ближайший сосед с возвращением по логиту склонности,
    допустимый радиус сопоставления (caliper) 0,2 ст. откл."""
    lg = np.log(ps / (1 - ps))
    cal = 0.2 * lg.std()
    ic, it = np.where(t == 0)[0], np.where(t == 1)[0]
    order = ic[np.argsort(lg[ic])]
    pos = np.clip(np.searchsorted(lg[order], lg[it]), 1, len(order) - 1)
    left, right = order[pos - 1], order[pos]
    j = np.where(np.abs(lg[left] - lg[it]) <= np.abs(lg[right] - lg[it]),
                 left, right)
    ok = np.abs(lg[j] - lg[it]) <= cal
    return (yv[it[ok]] - yv[j[ok]]).mean(), ok.sum(), len(set(j[ok])), cal


def att_ipw(yv, t, ps):
    w = ps / (1 - ps)
    return yv[t == 1].mean() - np.average(yv[t == 0], weights=w[t == 0])


e = pscore(Xs, T)
print("склонность: участники от %.4f до %.4f; CPS от %.2e до %.4f"
      % (e[T == 1].min(), e[T == 1].max(), e[T == 0].min(), e[T == 0].max()))
print("  контрольных с e < 0,01: %d из %d; участников с e < 0,01: %d"
      % ((e[T == 0] < 0.01).sum(), (T == 0).sum(), (e[T == 1] < 0.01).sum()))
m_att, m_n, m_u, cal = att_match(y, T, e)
i_att = att_ipw(y, T, e)
rng = np.random.default_rng(42)
B = 300
bm, bi = np.empty(B), np.empty(B)
for k in range(B):
    ix = rng.integers(0, len(y), len(y))
    eb = pscore(Xs[ix], T[ix])
    bm[k] = att_match(y[ix], T[ix], eb)[0]
    bi[k] = att_ipw(y[ix], T[ix], eb)
print("сопоставление: пар %d из %d, различных контрольных %d, caliper %.4f"
      % (m_n, T.sum(), m_u, cal))
print("  ATT %.2f, бутстрап 95%% ДИ [%.2f; %.2f]"
      % ((m_att,) + tuple(np.percentile(bm, [2.5, 97.5]))))
print("взвешивание (IPW): ATT %.2f, бутстрап 95%% ДИ [%.2f; %.2f]"
      % ((i_att,) + tuple(np.percentile(bi, [2.5, 97.5]))))
w_att = e / (1 - e)
print("SMD после взвешивания:")
for v in X0:
    print("  %-9s до %6.3f  после %6.3f"
          % (v, smd(o[v].to_numpy(), T), smd(o[v].to_numpy(), T, w_att)))

# ---------- Блок 6. Двойное машинное обучение (AIPW для ATT) ----------
outcome_features = o[XF].to_numpy()
g0 = np.zeros(len(y))
ed = np.zeros(len(y))
rf = dict(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1)
for tr, te in KFold(5, shuffle=True, random_state=42).split(Xs):
    clf = RandomForestClassifier(**rf).fit(Xs[tr], T[tr])
    ed[te] = clf.predict_proba(Xs[te])[:, 1]
    c0 = tr[T[tr] == 0]
    g0[te] = RandomForestRegressor(**rf).fit(outcome_features[c0], y[c0]).predict(outcome_features[te])
ed = ed.clip(0.01, 0.99)
p1 = T.mean()
dml = np.mean(T * (y - g0) - (1 - T) * ed / (1 - ed) * (y - g0)) / p1
psi = (T * (y - g0) - (1 - T) * ed / (1 - ed) * (y - g0) - T * dml) / p1
se_dml = psi.std(ddof=1) / np.sqrt(len(y))
print("DML (AIPW, ATT): %.2f, 95%% ДИ [%.2f; %.2f]"
      % (dml, dml - 1.96 * se_dml, dml + 1.96 * se_dml))

# ---------- Блок 7. Устойчивость: плацебо-показатель и показатель RV ----------
Xp = ["age", "educ", "black", "hisp", "marr", "nodegree", "re74", "u74",
      "age2", "educ2", "re74_2", "educ_re74"]
b, se, _ = ols(o.re75.to_numpy(), np.column_stack([T, o[Xp].to_numpy()]))
print("плацебо-показатель re75 (доход до программы):\n"
      "  «эффект» %.2f, 95%% ДИ [%.2f; %.2f]"
      % (b[1], b[1] - 1.96 * se[1], b[1] + 1.96 * se[1]))
# Для RV и частных R² нужны обычные МНК-ошибки; интервалы эффекта выше используют HC1.
design = sm.add_constant(np.column_stack([T, o[XF].to_numpy()]))
fit_y = sm.OLS(y, design).fit()
fit_t = sm.OLS(T, sm.add_constant(o[XF].to_numpy())).fit()
t_reg = fit_y.tvalues[1]
f = t_reg / np.sqrt(df_reg)
rv = 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)
print("показатель устойчивости RV = %.4f (t = %.4f, df = %d)"
      % (rv, t_reg, df_reg))
# Для сравнения: частные R^2 измеренных признаков с исходом и с воздействием
dfY, dfT = fit_y.df_resid, fit_t.df_resid
for v in ("black", "re75"):
    tY = fit_y.tvalues[XF.index(v) + 2]
    tT = fit_t.tvalues[XF.index(v) + 1]
    print("частный R2 признака %-5s: с исходом %.4f, с воздействием %.4f"
          % (v, tY ** 2 / (tY ** 2 + dfY), tT ** 2 / (tT ** 2 + dfT)))


# ---------- Блок 8. Метод разрывной регрессии ----------
el = lmb.drop_duplicates(["state", "district", "year"]).dropna(
    subset=["lagdemvoteshare"])
xr = el.lagdemvoteshare.to_numpy()
yr = el.democrat.to_numpy()
print("выборов: %d; победа на прошлых выборах: %d"
      % (len(el), (xr >= 0.5).sum()))
print("наивная разность долей побед: %.4f"
      % (yr[xr >= 0.5].mean() - yr[xr < 0.5].mean()))


def rdd(x, yv, c, h, C=None):
    """Локальная линейная регрессия с равномерным ядром; скачок и его ошибка.
    C: необязательная матрица ковариат, добавляемых в регрессию."""
    k = np.abs(x - c) <= h
    x0, yy = x[k] - c, yv[k]
    w = np.ones_like(x0)  # Каждые выборы внутри окна имеют одинаковый вес.
    dd = (x0 >= 0).astype(float)
    Z = np.column_stack([np.ones_like(x0), dd, x0, dd * x0]
                        + ([] if C is None else [C[k]]))
    A = np.linalg.inv(Z.T @ (Z * w[:, None]))
    bb = A @ (Z.T @ (w * yy))
    u = Z * (w * (yy - Z @ bb))[:, None]
    V = A @ (u.T @ u) @ A
    return bb[1], np.sqrt(V[1, 1]), k.sum()


for h in (0.02, 0.05, 0.10, 0.15, 0.20):
    tau, s, n = rdd(xr, yr, 0.5, h)
    print("окно h = %.2f: выборов %4d, скачок %.4f, 95%% ДИ [%.4f; %.4f]"
          % (h, n, tau, tau - 1.96 * s, tau + 1.96 * s))
for deg in (1, 4):
    xc = xr - 0.5
    dd = (xc >= 0).astype(float)
    cols = [dd] + [xc ** p for p in range(1, deg + 1)] + \
           [dd * xc ** p for p in range(1, deg + 1)]
    b, se, _ = ols(yr.astype(float), np.column_stack(cols))
    lo, hi = b[1] - 1.96 * se[1], b[1] + 1.96 * se[1]
    print("все данные, многочлен степени %d: %.4f, ДИ [%.4f; %.4f]"
          % (deg, b[1], lo, hi))

# ---------- Блок 9. Проверки метода разрывной регрессии ----------
for h in (0.01, 0.02, 0.05):
    a = ((xr >= 0.5 - h) & (xr < 0.5)).sum()
    bq = ((xr >= 0.5) & (xr < 0.5 + h)).sum()
    print("плотность, ±%.2f: слева %d, справа %d, биномиальный p = %.3g"
          % (h, a, bq, stats.binomtest(int(bq), int(a + bq)).pvalue))
for v in ("realincome", "pcturban", "pctblack"):
    m = el[v].notna().to_numpy()
    tau, s, n = rdd(xr[m], el[v].to_numpy()[m], 0.5, 0.10)
    print("ковариата %-10s (n = %d): скачок %.4f, ДИ [%.4f; %.4f]"
          % (v, n, tau, tau - 1.96 * s, tau + 1.96 * s))
cv = ["realincome", "pcturban", "pctblack"]
m = el[cv].notna().all(axis=1).to_numpy()
C = el.loc[m, cv].to_numpy()
C = (C - C.mean(0)) / C.std(0)
for h in (0.05, 0.10):
    t1, s1, n1 = rdd(xr[m], yr[m], 0.5, h)
    t2, s2, _ = rdd(xr[m], yr[m], 0.5, h, C)
    print("h = %.2f, %d выборов с ковариатами:" % (h, n1))
    print("  без ковариат %.4f [%.4f; %.4f]"
          % (t1, t1 - 1.96 * s1, t1 + 1.96 * s1))
    print("  с ковариатами %.4f [%.4f; %.4f]"
          % (t2, t2 - 1.96 * s2, t2 + 1.96 * s2))
for c in (0.40, 0.45, 0.55, 0.60):
    # ложный порог оценивается только по одной стороне настоящего
    side = xr < 0.5 if c < 0.5 else xr >= 0.5
    tau, s, n = rdd(xr[side], yr[side], c, 0.05)
    print("ложный порог %.2f: скачок %7.4f, 95%% ДИ [%7.4f; %7.4f]"
          % (c, tau, tau - 1.96 * s, tau + 1.96 * s))


# ---------- Блок 10. Поэтапное внедрение: TWFE, Callaway–Sant'Anna ----------
cas["D"] = ((cas.effyear > 0) & (cas.year >= cas.effyear)).astype(int)
print(cas.groupby("effyear").state.nunique().rename("штатов").to_string())


def twfe(df):
    st = pd.get_dummies(df.state, drop_first=True).astype(float).to_numpy()
    yr_ = pd.get_dummies(df.year, drop_first=True).astype(float).to_numpy()
    design = sm.add_constant(np.column_stack([df.D, st, yr_]))
    fit = sm.WLS(df.l_homicide.to_numpy(), design, weights=df.popwt).fit(
        cov_type="cluster", cov_kwds={"groups": df.state})
    return fit.params[1], fit.bse[1]


P = cas.pivot(index="state", columns="year", values="l_homicide")
G = cas.groupby("state").effyear.first()
YEARS = list(P.columns)


weights = cas.groupby("state").popwt.first().loc[P.index].to_numpy()
assert cas.groupby("state").popwt.nunique().max() == 1

def cs_att(panel, cohort, weight):
    """Сравниваем изменение от g−1 внутри когорты и в ещё не затронутых штатах."""
    rows = []
    for g in np.unique(cohort[cohort > 0]):
        treated = cohort == g
        for t in YEARS:
            if t == g - 1:
                continue
            control = ((cohort == 0) | (cohort > max(t, g - 1))) & ~treated
            if not control.any():
                continue
            delta = panel[:, YEARS.index(t)] - panel[:, YEARS.index(g - 1)]
            att = (np.average(delta[treated], weights=weight[treated])
                   - np.average(delta[control], weights=weight[control]))
            rows.append([t - g, att, weight[treated].sum()])
    result = pd.DataFrame(rows, columns=["event", "att", "weight"])
    post = result[result.event >= 0]
    overall = np.average(post.att, weights=post.weight)
    events = {}
    for year, part in result.groupby("event"):
        if -5 <= year <= 4:
            events[year] = np.average(part.att, weights=part.weight)
    return overall, pd.Series(events)

tw, tws = twfe(cas)
panel = P.to_numpy()
cohort = G.loc[P.index].to_numpy()
cs, es = cs_att(panel, cohort, weights)
rng = np.random.default_rng(42)
bo, bes = [], []
for k in range(500):
    # Перевыбираем штат целиком, вместе со всеми годами и весом населения.
    pick = rng.integers(0, len(panel), len(panel))
    estimate, event = cs_att(panel[pick], cohort[pick], weights[pick])
    bo.append(estimate)
    bes.append(event)
bes = pd.DataFrame(bes)
print("TWFE: %.4f, 95%% ДИ [%.4f; %.4f] (кластерные ошибки по штатам)"
      % (tw, tw - 1.96 * tws, tw + 1.96 * tws))
print("Callaway, Sant'Anna: %.4f, бутстрап 95%% ДИ [%.4f; %.4f]"
      % ((cs,) + tuple(np.nanpercentile(bo, [2.5, 97.5]))))
print("в процентах: TWFE %.2f %%, CS %.2f %%"
      % ((np.exp(tw) - 1) * 100, (np.exp(cs) - 1) * 100))
print("событийный анализ (лет от введения закона):")
for ev, val in es.items():
    lo, hi = np.nanpercentile(bes[ev], [2.5, 97.5])
    print("  %+d: %7.4f  [%7.4f; %7.4f]" % (ev, val, lo, hi))


# ---------- Блок 11. Синтетический контроль ----------
S = smk.pivot(index="year", columns="state", values="cigsale")
PRE = S.index <= 1988                  # Proposition 99 действует с 1989 г.


def synth(target, S, pre):
    """Веса w >= 0 с суммой 1 (штраф M), минимизирующие сумму
    квадратов отклонений до 1989 г."""
    yv = S[target].to_numpy()
    Y0 = S.drop(columns=target).to_numpy()
    M = 1e4
    A = np.vstack([Y0[pre], M * np.ones(Y0.shape[1])])
    w = nnls(A, np.append(yv[pre], M), maxiter=10000)[0]
    return pd.Series(w, index=S.drop(columns=target).columns), yv - Y0 @ w


def rmspe(g):
    return np.sqrt(np.mean(g ** 2))


w_ca, gap = synth("California", S, PRE)
print("веса синтетической Калифорнии (> 0,001):")
print(w_ca[w_ca > 0.001].sort_values(ascending=False).round(3).to_string())
print("RMSPE до 1989 г.: %.4f" % rmspe(gap[PRE]))
print("средний разрыв 1989-2000: %.4f; разрыв в 2000 г.: %.4f"
      % (gap[~PRE].mean(), gap[-1]))
ca, oth = S["California"], S.drop(columns="California").mean(axis=1)
did = ((ca[~PRE].mean() - ca[PRE].mean())
       - (oth[~PRE].mean() - oth[PRE].mean()))
print("простая разность разностей (против среднего 38 штатов): %.4f"
      % did)
print("среднее потребление Калифорнии в 1988 г. %.1f, в 2000 г. %.1f пачек"
      % (ca[1988], ca[2000]))

# ---------- Блок 12. Плацебо в пространстве и во времени ----------
pl = {}
for st in S.columns:
    _, g = synth(st, S, PRE)
    pl[st] = (rmspe(g[PRE]), rmspe(g[~PRE]), rmspe(g[~PRE]) / rmspe(g[PRE]))
pl = pd.DataFrame(pl, index=["до", "после", "отношение"]).T.sort_values(
    "отношение", ascending=False)
rank = list(pl.index).index("California") + 1
print(pl.head(5).round(2).to_string())
print("место Калифорнии: %d из %d, p = %d/%d = %.3f"
      % (rank, len(pl), rank, len(pl), rank / len(pl)))
good = pl[pl["до"] <= 2 * pl.loc["California", "до"]]
r2 = list(good.index).index("California") + 1
print("без штатов с RMSPE до 1989 г. более чем вдвое хуже: место %d из %d"
      % (r2, len(good)))
pre_panel = S.loc[:1988]
_, fake_gap = synth("California", pre_panel, pre_panel.index <= 1984)
print("плацебо во времени (ложное начало 1985 г.):")
print("  средний разрыв 1985-1988: %.4f" % fake_gap[pre_panel.index > 1984].mean())

# Рисунки используют результаты расчёта выше.
def save(name):
    plt.tight_layout()
    plt.savefig(folder / name, dpi=150)
    plt.close()

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for flag, name in [(0, "Контроль CPS"), (1, "Участники NSW")]:
    axes[0].hist(e[T == flag], bins=np.linspace(0, 1, 26), alpha=0.55, density=True, label=name)
axes[0].set(xlabel="Вероятность участия", ylabel="Плотность", yscale="log")
axes[0].legend()
for label, weights_smd in [("До", None), ("После", w_att)]:
    axes[1].plot([smd(o[v].to_numpy(), T, weights_smd) for v in X0], X0, "o", label=label)
axes[1].axvline(0, color="gray", lw=1)
axes[1].set_xlabel("Стандартизованная разность")
axes[1].legend()
save("balance.png")

plt.figure(figsize=(7, 3.4))
for left, right in [(0.45, 0.5), (0.5, 0.55)]:
    mask = (xr >= left) & (xr < right)
    line = np.polyfit(xr[mask], yr[mask], 1)
    plt.plot([left, right], np.polyval(line, [left, right]))
    for start in np.linspace(left, right, 10, endpoint=False):
        part = (xr >= start) & (xr < start + 0.005)
        if part.any():
            plt.scatter(xr[part].mean(), yr[part].mean(), color="teal", s=18)
plt.axvline(0.5, ls="--", color="gray")
plt.xlabel("Доля голосов партии на прошлых выборах")
plt.ylabel("Доля следующих побед")
save("threshold.png")

years = es.index.to_numpy()
lower, upper = np.nanpercentile(bes[years], [2.5, 97.5], axis=0)
plt.figure(figsize=(7, 3.4))
plt.vlines(years, lower, upper)
plt.scatter(years, es, label="Оценка по когортам")
plt.scatter(-1, 0, marker="s", label="Базовый год")
plt.axhline(0, ls="--", color="gray")
plt.xlabel("Годы относительно вступления закона в силу")
plt.ylabel("Изменение логарифма показателя")
plt.legend()
save("events.png")

plt.figure(figsize=(7, 3.4))
plt.plot(S.index, ca, label="Калифорния")
plt.plot(S.index, ca - gap, label="Синтетический контроль")
plt.axvline(1989, ls="--", color="gray")
plt.xlabel("Год")
plt.ylabel("Продажи пачек на человека")
plt.legend()
save("california.png")
