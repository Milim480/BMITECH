"""Figures for the notebook and report, all from the current run."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from src.nhanes.cohort import BLOCK_NAMES, CONTINUOUS, NAMES, SEGMENT


def render(folder, cohort, matrix, counts, corr, factors, cluster, loadings, profiles, scores, labels):
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "figure.facecolor": "white"})
    def save(fig, name):
        fig.savefig(folder / (name+".png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout="constrained")
    for ax, var in zip(axes.flat, SEGMENT + CONTINUOUS):
        v = cohort[var].dropna()
        ax.hist(v, bins=24, color="#286a80")
        ax.axvline(v.median(), color="#b54d29", lw=1.5)
        ax.set(title=f"{NAMES[var][0]} · n={len(v)}", xlabel=NAMES[var][1], ylabel="Человек")
    fig.suptitle("NHANES · распределения привычек и исходов. Линия показывает медиану")
    save(fig, "distributions")

    fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
    im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
    names = [NAMES[n][0] for n in matrix]
    ax.set_xticks(range(len(names)), names, rotation=65, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_title(f"NHANES · корреляции Спирмена · парное n={counts.min().min()}–{counts.max().max()}")
    fig.colorbar(im, ax=ax, label="ρ Спирмена", shrink=.7)
    save(fig, "correlation_matrix")

    fig, axes = plt.subplots(1, 5, figsize=(17, 4), layout="constrained")
    for ax, (target, g) in zip(axes, corr.groupby("outcome", sort=False)):
        top = g.nsmallest(3, "rank_abs").iloc[::-1]
        y = range(len(top))
        ax.hlines(y, top.ci_low, top.ci_high, color="#286a80")
        ax.scatter(top.rho, y, color="#286a80")
        ax.set_yticks(list(y), [f"{NAMES[r.feature][0]}\nn={r.n}" for r in top.itertuples()], fontsize=8)
        ax.axvline(0, color="#aaaaaa", lw=.8)
        ax.set(xlim=(-.45, .45), xlabel="ρ и 95% CI", title=NAMES[target][0].replace("о трудностях", "\nо трудностях"))
        # Leave the full interval visible even for a large association.
        ax.set_xlim(min(-.45, top.ci_low.min()-.02), max(.45, top.ci_high.max()+.02))
    fig.suptitle("NHANES · три наиболее выраженные парные связи для каждого исхода")
    save(fig, "correlation_ranks")

    n = cluster["n"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    pc = np.arange(1, len(SEGMENT)+1)
    explained = np.asarray(cluster["pca_explained"])
    axes[0].bar(pc, explained, color="#286a80", label="Компонента")
    axes[0].plot(pc, explained.cumsum(), "o-", color="#b54d29", label="Накопленная доля")
    axes[0].set(xticks=pc, xlabel="Главная компонента", ylabel="Доля дисперсии", ylim=(0, 1.05))
    axes[0].legend()
    im = axes[1].imshow(loadings.iloc[:, :2], vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    axes[1].set_xticks([0, 1], ["PC1", "PC2"])
    axes[1].set_yticks(range(4), [NAMES[s][0] for s in SEGMENT])
    for i in range(4):
        for j in range(2):
            v = loadings.iloc[i, j]
            axes[1].text(j,i,f"{v:+.2f}",ha="center",va="center",color="white" if abs(v)>.6 else "black")
    fig.colorbar(im, ax=axes[1], label="Нагрузка")
    fig.suptitle(f"NHANES · структура четырёх привычек · n={n}")
    save(fig, "pca")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    ks = [r["k"] for r in cluster["candidates"]]
    axes[0].plot(ks, [r["silhouette"] for r in cluster["candidates"]], "o-", label="Silhouette")
    axes[0].plot(ks, [r["ari_min"] for r in cluster["candidates"]], "s--", label="Минимальный ARI")
    axes[0].axvline(cluster["selected_k"], color="#999999", lw=.8)
    axes[0].set(xticks=ks, xlabel="Число кластеров", ylabel="Значение", title=f"Выбор k · silhouette n={cluster['silhouette_n']}")
    axes[0].legend()
    for label in sorted(set(labels)):
        ix = labels == label
        axes[1].scatter(scores[ix, 0], scores[ix, 1], s=5, alpha=.24, label=f"{label} (n={ix.sum()})", rasterized=True)
    axes[1].set(xlabel="PC1", ylabel="PC2", title=f"Проекция разбиения · n={n}")
    axes[1].legend()
    fig.suptitle("NHANES · группы по привычкам")
    save(fig, "clusters")

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    g = profiles[(profiles.role == "habit") & (profiles.cluster != "all")]
    for label, sub in g.groupby("cluster"):
        v = sub.set_index("feature").loc[SEGMENT]
        ax.plot(range(4), v.difference_sd, marker="o", label=f"Группа {label}, n={v.cluster_size.iloc[0]}")
    ax.axhline(0, color="#999999", lw=1)
    ax.set_xticks(range(4), [NAMES[s][0] for s in SEGMENT]); ax.legend()
    ax.set(ylabel="Отклонение от общего среднего, SD", title=f"NHANES · профили групп · n={n}")
    save(fig, "cluster_profiles")

    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    g = factors[factors.outcome.eq("sleep_trouble")].sort_values("importance")
    y = range(len(g))
    ax.hlines(y, g.ci_low, g.ci_high, color="#286a80", lw=2)
    ax.scatter(g.importance, y, color="#b54d29")
    ax.set_yticks(list(y), [BLOCK_NAMES[b] for b in g.block])
    ax.axvline(0, color="#999999", lw=.8)
    ax.set(xlabel="Падение ROC AUC и 95% интервал",
           title=f"NHANES · сообщение врачу о сне · test n={g.n_test.iloc[0]}")
    save(fig, "block_importance")
