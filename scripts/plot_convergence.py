from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, LogLocator, MaxNLocator, StrMethodFormatter


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "figures"


def plot_q_convergence(name, method, ticks, marker=None):
    path = DATA_DIR / f"{name}.txt"
    if not path.is_file():
        raise SystemExit(f"Нет файла {path}.")

    q, iterations, converged = np.loadtxt(path, skiprows=1, ndmin=2, unpack=True)
    mask = (converged == 1) & (q > 0)
    if not mask.any():
        raise SystemExit("Нет данных о сходящихся итерациях.")

    q = q[mask]
    iterations = iterations[mask].astype(int)
    order = np.argsort(q)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.semilogx(q[order], iterations[order], linestyle="-", marker=marker, label=f"Метод {method}")

    ax.set_xlabel("Коэффициент диагонального преобладания q")
    ax.set_ylabel("Количество итераций n")
    ax.set_title(f"Сходимость метода {method}")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()

    FIGURES_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_convergence.png", dpi=150)
    plt.close(fig)


def plot_jacobi():
    plot_q_convergence("jacobi", "Якоби", [1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100])


def plot_gauss_seidel():
    plot_q_convergence("gauss_seidel", "Гаусса–Зейделя", [1, 1.5, 2, 3, 5, 10], marker="o")


def plot_sor():
    path = DATA_DIR / "sor.txt"
    if not path.is_file():
        raise SystemExit(f"Нет файла {path}.")

    q, w, iterations, converged = np.loadtxt(path, skiprows=1, ndmin=2, unpack=True)
    iterations = np.where(converged == 1, iterations, np.nan)

    w_values = np.unique(w)
    fig, ax = plt.subplots(figsize=(12, 5))
    selected_w = np.union1d(w_values[::2], w_values[np.isclose(w_values, 1.0)])
    colors = iter(plt.get_cmap("tab10").colors)
    for index, value in enumerate(selected_w):
        mask = np.isclose(w, value) & (q > 0)
        order = np.argsort(q[mask])
        ax.semilogx(q[mask][order], iterations[mask][order], marker="o",
                    color="black" if np.isclose(value, 1.0) else next(colors),
                    linestyle="-" if index % 2 == 0 else "--",
                    markersize=4, label=f"w = {value:g}")

    ax.set_xlabel("Коэффициент диагонального преобладания q")
    ax.set_ylabel("Количество итераций N")
    ax.set_title("Сходимость метода SOR при различных w")
    ax.xaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 5, 10]))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=2)
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sor_convergence_q.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for value in np.unique(q):
        mask = q == value
        order = np.argsort(w[mask])
        ax.plot(w[mask][order], iterations[mask][order], marker="o",
                markersize=3, label=f"q = {value:g}")

    ax.set_xlabel("Параметр релаксации w")
    ax.set_ylabel("Количество итераций N")
    ax.set_title("Сходимость метода SOR при различных q")
    ax.set_xticks(w_values)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sor_convergence_w.png", dpi=150)
    plt.close(fig)


def plot_cgm():
    plot_q_convergence("cgm", "сопряжённых градиентов (CGM)", [1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100])


def plot_pcgm():
    plot_q_convergence(
        "pcgm",
        "сопряжённых градиентов с предобусловливателем Якоби (PCGM)",
        [1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100],
    )


def plot_pgmres_jacobi():
    plot_q_convergence(
        "pgmres_left_precond_without_spd",
        "PGMRES с предобусловливателем Якоби",
        [1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100],
    )


def plot_pgmres_gauss_seidel():
    plot_q_convergence(
        "pgmres_gauss_seidel_without_spd",
        "PGMRES с предобусловливателем Гаусса–Зейделя",
        [1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100],
    )


def plot_method_comparison():
    methods = [
        ("gmres_without_spd", "GMRES на исходной системе", "-"),
        ("gmres_with_spd", "GMRES на нормальных уравнениях", "--"),
        ("pgmres_left_precond_without_spd", "PGMRES с Якоби", "--"),
        ("pgmres_gauss_seidel_without_spd", "PGMRES с Гауссом–Зейделем", ":"),
        ("cgm", "CGM", "-"),
        ("pcgm", "PCGM с Якоби", "-."),
        ("jacobi", "Метод Якоби", "-"),
    ]

    fig, ax = plt.subplots(figsize=(11, 6))
    for name, label, linestyle in methods:
        path = DATA_DIR / f"{name}.txt"
        if not path.is_file():
            raise SystemExit(f"Нет файла {path}.")

        q, iterations, converged = np.loadtxt(path, skiprows=1, ndmin=2, unpack=True)
        valid_q = np.isfinite(q) & (q > 0)
        order = np.argsort(q[valid_q])
        iterations = np.where(converged == 1, iterations, np.nan)
        ax.semilogx(
            q[valid_q][order], iterations[valid_q][order], label=label, linestyle=linestyle,
        )

    ax.set_xlabel("Коэффициент диагонального преобладания q")
    ax.set_ylabel("Количество итераций n")
    ax.set_title("Сравнение сходимости итерационных методов")
    ax.xaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100]))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")

    FIGURES_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "method_convergence_comparison.png", dpi=150)
    plt.close(fig)


def main():
    plot_jacobi()
    plot_sor()
    plot_gauss_seidel()
    plot_cgm()
    plot_pcgm()
    plot_pgmres_jacobi()
    plot_pgmres_gauss_seidel()
    plot_method_comparison()


if __name__ == "__main__":
    main()
