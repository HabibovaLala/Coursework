"""Анализ изменения глубины дыхания по сигналу базового импеданса BASE_1 (РКМС-запись).

Запуск:  python src/breath_depth.py data/<файл>.csv results/
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

FS = 200            # Гц, шаг 0,005 с
CUTOFF_HZ = 1.0     # ФНЧ: выделение дыхательной составляющей
HOLD_S = 10.0       # цикл длиннее -> задержка дыхания
DEEP_OHM = 1.3      # глубина больше -> глубокий вдох/выдох
plt.rcParams["font.size"] = 10


def load(path):
    df = pd.read_csv(path)
    return df["TIME_s"].to_numpy(), df["BASE_1_Ω"].to_numpy()


def respiration(base):
    b, a = butter(3, CUTOFF_HZ / (FS / 2))
    return filtfilt(b, a, base)


def breath_cycles(t, resp):
    """Цикл = от минимума до следующего минимума; глубина = максимум − меньший из минимумов."""
    peaks, _ = find_peaks(resp, distance=FS, prominence=0.05)
    troughs, _ = find_peaks(-resp, distance=FS, prominence=0.05)
    rows = []
    for a, c in zip(troughs[:-1], troughs[1:]):
        p = peaks[(peaks > a) & (peaks < c)]
        if len(p) == 0:
            continue
        p = p[np.argmax(resp[p])]
        rows.append(dict(t_start=t[a], t_peak=t[p], t_end=t[c],
                         period_s=t[c] - t[a],
                         depth_ohm=resp[p] - min(resp[a], resp[c])))
    br = pd.DataFrame(rows)
    br["rate_bpm"] = 60 / br["period_s"]
    br["type"] = "обычное"
    br.loc[br.depth_ohm > DEEP_OHM, "type"] = "глубокое"
    br.loc[br.period_s > HOLD_S, "type"] = "задержка"
    return br


def main(csv, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t, base = load(csv)
    resp = respiration(base)
    br = breath_cycles(t, resp)
    br.to_csv(out / "breaths.csv", index=False, float_format="%.4f")

    norm = br[br.type == "обычное"].copy()
    norm["bin5"] = (norm.t_peak // 300).astype(int)
    per5 = norm.groupby("bin5").agg(n=("depth_ohm", "size"), depth_mean=("depth_ohm", "mean"),
                                    depth_std=("depth_ohm", "std"), rate_mean=("rate_bpm", "mean"))
    per5.index = [f"{i*5}–{i*5+5}" for i in per5.index]
    per5.to_csv(out / "per_5min.csv", float_format="%.3f")

    k = np.polyfit(norm.t_peak / 60, norm.depth_ohm, 1)
    deep = br[br.type == "глубокое"]
    summary = {
        "длительность, мин": t[-1] / 60,
        "циклов всего": len(br),
        "обычных": len(norm),
        "глубоких": len(deep),
        "задержек": int((br.type == "задержка").sum()),
        "глубина обычная, среднее, Ом": norm.depth_ohm.mean(),
        "глубина обычная, СКО, Ом": norm.depth_ohm.std(),
        "глубина обычная, медиана, Ом": norm.depth_ohm.median(),
        "глубина обычная, 5–95 перц., Ом": f"{norm.depth_ohm.quantile(.05):.2f}–{norm.depth_ohm.quantile(.95):.2f}",
        "ЧД обычная, среднее, 1/мин": norm.rate_bpm.mean(),
        "глубина глубокая, среднее, Ом": deep.depth_ohm.mean(),
        "тренд глубины, Ом/мин": k[0],
        "корреляция глубина–ЧД": norm.depth_ohm.corr(norm.rate_bpm),
    }
    pd.Series(summary).to_csv(out / "summary.csv", header=["значение"])
    for key, v in summary.items():
        print(f"{key}: {v}")
    print(per5.round(3))

    # Рис. 1: обзор
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(t / 60, base, lw=.3, color="gray", label="BASE_1")
    ax[0].plot(t / 60, resp, lw=.5, label="дыхательная составляющая")
    ax[0].set_ylabel("Импеданс, Ом")
    ax[0].legend(loc="lower left")
    for typ, c in [("обычное", "tab:blue"), ("глубокое", "tab:red"), ("задержка", "tab:orange")]:
        s = br[br.type == typ]
        ax[1].plot(s.t_peak / 60, s.depth_ohm, ".", c=c, ms=4, label=typ)
        ax[2].plot(s.t_peak / 60, s.rate_bpm, ".", c=c, ms=4)
    ax[1].plot(norm.t_peak / 60, np.polyval(k, norm.t_peak / 60), "k--", lw=1)
    ax[1].set_ylabel("Глубина дыхания, Ом")
    ax[1].legend(ncol=3)
    ax[2].set_ylabel("ЧД, 1/мин")
    ax[2].set_ylim(0, 40)
    ax[2].set_xlabel("Время, мин")
    plt.tight_layout()
    plt.savefig(out / "fig1_overview.png", dpi=150)
    plt.close()

    # Рис. 2: гистограмма
    plt.figure(figsize=(6, 4))
    plt.hist(norm.depth_ohm, bins=40, color="tab:blue")
    plt.axvline(norm.depth_ohm.mean(), c="k", ls="--")
    plt.xlabel("Глубина дыхания, Ом")
    plt.ylabel("Число циклов")
    plt.tight_layout()
    plt.savefig(out / "fig2_hist.png", dpi=150)
    plt.close()

    # Рис. 3: средняя глубина по 5-минуткам
    plt.figure(figsize=(7, 4))
    plt.errorbar(range(len(per5)), per5.depth_mean, per5.depth_std, fmt="o-", capsize=3)
    plt.xticks(range(len(per5)), per5.index, rotation=45)
    plt.xlabel("Интервал записи, мин")
    plt.ylabel("Глубина, Ом")
    plt.tight_layout()
    plt.savefig(out / "fig3_per5.png", dpi=150)
    plt.close()

    # Рис. 4: фрагмент с задержкой дыхания
    ev = br[br.type == "задержка"].iloc[0]
    m = (t > ev.t_start - 20) & (t < ev.t_end + 20)
    plt.figure(figsize=(8, 3.5))
    plt.plot(t[m], base[m], lw=.6)
    plt.axvspan(ev.t_start, ev.t_end, color="orange", alpha=.2, label="задержка дыхания")
    plt.xlabel("Время, с")
    plt.ylabel("BASE_1, Ом")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "fig4_hold.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
