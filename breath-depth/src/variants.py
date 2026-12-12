"""Сравнение четырёх вариантов оценки глубины дыхания по BASE_1.

A. ФНЧ + экстремумы по циклам (основной метод, см. breath_depth.py)
B. Скользящее окно: размах (max-min) отфильтрованного сигнала в окне 6 с
C. Полосовой фильтр 0,1–0,7 Гц + огибающая (преобразование Гильберта)
D. Спектральный: амплитуда дыхательного пика в БПФ окна 30 с

Запуск: python src/variants.py data/<файл>.csv results/
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, hilbert
from scipy.ndimage import maximum_filter1d, minimum_filter1d

sys.path.insert(0, str(Path(__file__).parent))
from breath_depth import FS, load, respiration, breath_cycles

STEP_S = 5          # шаг общей временной сетки для сравнения, с
WIN_S = 30          # окно усреднения для сравнения, с


def method_a(t, base):
    br = breath_cycles(t, respiration(base))
    return br.t_peak.to_numpy(), br.depth_ohm.to_numpy()


def method_b(t, base, win_s=6):
    r = respiration(base)
    w = int(win_s * FS)
    rng = maximum_filter1d(r, w) - minimum_filter1d(r, w)
    return t, rng


def method_c(t, base):
    b, a = butter(3, [0.1 / (FS / 2), 0.7 / (FS / 2)], btype="band")
    x = filtfilt(b, a, base)
    env = np.abs(hilbert(x))
    # размах синусоиды = 2 * амплитуда
    return t, 2 * env


def method_d(t, base, win_s=WIN_S, step_s=STEP_S):
    w = int(win_s * FS)
    win = np.hanning(w)
    freqs = np.fft.rfftfreq(w, 1 / FS)
    band = (freqs >= 0.1) & (freqs <= 0.7)
    tt, dd = [], []
    for s in range(0, len(base) - w, int(step_s * FS)):
        seg = base[s:s + w]
        seg = (seg - seg.mean()) * win
        amp = 2 * np.abs(np.fft.rfft(seg)) / win.sum()   # амплитуда гармоники
        tt.append(t[s + w // 2])
        dd.append(2 * amp[band].max())                   # размах = 2 * амплитуда
    return np.array(tt), np.array(dd)


def to_grid(tx, dx, grid):
    """Медиана значений метода в окне WIN_S вокруг каждого узла сетки."""
    s = pd.Series(dx, index=tx)
    out = []
    for g in grid:
        v = s[(s.index >= g - WIN_S / 2) & (s.index < g + WIN_S / 2)]
        out.append(v.median() if len(v) else np.nan)
    return np.array(out)


def main(csv, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t, base = load(csv)
    methods = {"A: ФНЧ+экстремумы": method_a, "B: окно max−min": method_b,
               "C: Гильберт": method_c, "D: БПФ": method_d}
    grid = np.arange(WIN_S, t[-1] - WIN_S, STEP_S)
    res, times = {}, {}
    for name, f in methods.items():
        t0 = time.perf_counter()
        tx, dx = f(t, base)
        times[name] = time.perf_counter() - t0
        res[name] = to_grid(tx, dx, grid)
        print(f"{name}: {times[name]:.2f} с")
    df = pd.DataFrame(res, index=grid)
    df.index.name = "t_s"
    df.to_csv(out / "variants_grid.csv", float_format="%.4f")

    # Сводка: медиана, СКО, корреляции с методом A
    ref = df.iloc[:, 0]
    calm = (df < 1.0).all(axis=1)          # окна без событий (глубина < 1 Ом у всех методов)
    rows = []
    for name in df.columns:
        ok = df[name].notna() & ref.notna()
        okc = ok & calm
        rows.append(dict(метод=name,
                         медиана_Ом=df[name].median(),
                         спирмен_с_A=df.loc[ok, name].corr(ref[ok], method="spearman"),
                         пирсон_с_A_без_событий=df.loc[okc, name].corr(ref[okc]),
                         время_с=times[name]))
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "variants_summary.csv", index=False, float_format="%.3f")
    print(summ.round(3).to_string(index=False))
    print("доля окон без событий:", round(calm.mean(), 3))

    plt.figure(figsize=(10, 4.5))
    for name in df.columns:
        plt.plot(df.index / 60, df[name], lw=.8, label=name)
    plt.ylim(0, 3)
    plt.xlabel("Время, мин")
    plt.ylabel("Глубина дыхания, Ом")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(out / "fig5_variants.png", dpi=150)
    plt.close()

    # Сравнение методов на участке с обычным дыханием и на участке с задержкой
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for a, (lo, hi, ttl) in zip(ax, [(600, 900, "обычное дыхание"), (200, 360, "глубокий вдох и задержка")]):
        for name in df.columns:
            m = (df.index >= lo) & (df.index <= hi)
            a.plot(df.index[m], df[name][m], lw=1.1, label=name)
        a.set_title(ttl)
        a.set_xlabel("Время, с")
    ax[0].set_ylabel("Глубина, Ом")
    ax[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out / "fig6_variants_zoom.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
