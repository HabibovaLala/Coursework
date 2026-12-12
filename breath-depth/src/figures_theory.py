"""Иллюстрации для теоретической части и для показа работы фильтра Баттерворта.

Запуск: python src/figures_theory.py data/<файл>.csv results/
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from breath_depth import FS, load, respiration, breath_cycles

plt.rcParams["font.size"] = 10


def main(csv, out):
    out = Path(out)
    t, base = load(csv)
    resp = respiration(base)
    br = breath_cycles(t, resp)

    # Рис. «Как выглядит глубина дыхания»: 25 с обычного дыхания, размеченные циклы
    lo, hi = 600, 625
    m = (t >= lo) & (t <= hi)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(t[m], base[m], color="tab:blue", lw=1.2)
    cyc = br[(br.t_start >= lo) & (br.t_end <= hi)].head(3)
    for i, r in cyc.iterrows():
        ip = int(round(r.t_peak * FS))
        it = int(round(r.t_start * FS))
        ax.plot(t[ip], resp[ip], "ro", ms=5)
        ax.plot(t[it], resp[it], "go", ms=5)
        ax.annotate("", xy=(t[ip] + .25, resp[ip]), xytext=(t[ip] + .25, resp[it]),
                    arrowprops=dict(arrowstyle="<->", color="k"))
        ax.text(t[ip] + .4, (resp[ip] + resp[it]) / 2, f"глубина\n{r.depth_ohm:.2f} Ом", va="center", fontsize=8)
        ax.annotate("", xy=(r.t_end, resp[it] - .08), xytext=(r.t_start, resp[it] - .08),
                    arrowprops=dict(arrowstyle="<->", color="gray"))
        ax.text((r.t_start + r.t_end) / 2, resp[it] - .115, f"T = {r.period_s:.1f} с", ha="center", va="top", fontsize=8, color="gray")
    ax.plot([], [], "ro", label="конец вдоха (максимум)")
    ax.plot([], [], "go", label="начало вдоха (минимум)")
    ax.set_ylim(20.55, 21.8)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("Время, с")
    ax.set_ylabel("BASE_1, Ом")
    plt.tight_layout()
    plt.savefig(out / "fig_theory.png", dpi=150)
    plt.close()

    # Рис. «Сырой и отфильтрованный сигнал»
    lo, hi = 600, 615
    m = (t >= lo) & (t <= hi)
    z0, z1 = 605.6, 606.0                      # увеличенный фрагмент у максимума (0,4 с)
    mz = (t >= z0) & (t <= z1)
    fig, ax = plt.subplots(3, 1, figsize=(9, 7.5))
    ax[0].plot(t[m], resp[m], color="tab:red", lw=2.2, label="после фильтра Баттерворта (1 Гц)")
    ax[0].plot(t[m], base[m], color="k", lw=.6, label="исходный BASE_1")
    ax[0].axvspan(z0, z1, color="gold", alpha=.35)
    ax[0].set_ylabel("Импеданс, Ом")
    ax[0].legend(loc="lower right", fontsize=8)
    ax[0].set_title("а) 15 с записи (жёлтым выделен увеличенный фрагмент)", fontsize=9)
    ax[1].plot(t[mz], base[mz], color="k", lw=.8, label="исходный BASE_1")
    ax[1].plot(t[mz], resp[mz], color="tab:red", lw=2, label="после фильтра")
    ax[1].set_ylabel("Импеданс, Ом")
    ax[1].legend(loc="lower center", fontsize=8)
    ax[1].plot(t[mz], base[mz], color="k", lw=.8, drawstyle="steps-post")
    ax[1].set_title("б) увеличенный фрагмент (0,4 с): фильтр сглаживает ступеньки квантования и шум", fontsize=9)
    ax[2].plot(t[m], (base - resp)[m] * 1000, color="tab:green", lw=.9)
    ax[2].set_ylabel("Удалённая часть, мОм")
    ax[2].set_xlabel("Время, с")
    ax[2].set_title("в) разность исходного и отфильтрованного сигналов", fontsize=9)
    plt.tight_layout()
    plt.savefig(out / "fig_filter.png", dpi=150)
    plt.close()
    print("размах дыхания, мОм ~", (resp[m].max() - resp[m].min()) * 1000)
    print("удалённая часть, СКО, мОм:", np.std((base - resp)[m]) * 1000)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
