"""
Этап 6. Анализ расхождений с разметкой тестовой выборки.

Запуск:
    python src/error_analysis.py

Скрипт читает results/ensemble_misclassified.csv, считает расхождения
на строках с исходной и изменённой метками, выводит примеры и сохраняет
график в results/error_composition.png.
"""

import matplotlib.pyplot as plt
import pandas as pd

from train_baseline import GRID, INK, INK_SECONDARY, SURFACE


def print_examples(examples, heading):
    if examples.empty:
        return

    print(f"\n--- {heading} ---")
    for row in examples.head(5).itertuples(index=False):
        print(f'  Текст: "{row.text}"')
        print(f"  Метка: {row.label} → предсказание: {row.predicted}\n")


def main():
    df = pd.read_csv("results/ensemble_misclassified.csv")
    n_total = len(df)
    n_label_noise = int(df["is_label_flipped"].sum())
    n_real_errors = n_total - n_label_noise
    n_text_noise_among_errors = int(df["is_noisy"].sum())
    label_noise_share = n_label_noise / n_total if n_total else 0
    real_error_share = n_real_errors / n_total if n_total else 0

    print(f"Всего ошибок ансамбля на тесте: {n_total}")
    print(
        f"  с намеренно изменённой меткой: {n_label_noise} "
        f"({label_noise_share:.0%})"
    )
    print(f"  без изменения метки: {n_real_errors} ({real_error_share:.0%})")
    print(f"  с искусственным шумом в тексте: {n_text_noise_among_errors}")

    flipped = df["is_label_flipped"].eq(1)
    print_examples(df[flipped], "Примеры с намеренно изменённой меткой")
    print_examples(df[~flipped], "Примеры с исходной меткой")

    fig, ax = plt.subplots(figsize=(5.5, 4.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    categories = [
        "Шум разметки\n(метка неверна)",
        "Исходная метка",
    ]
    values = [n_label_noise, n_real_errors]
    colors = ["#898781", "#e34948"]
    bars = ax.bar(categories, values, color=colors, width=0.5)
    ax.bar_label(bars, padding=3, color=INK_SECONDARY, fontsize=11)
    ax.set_ylabel("Число ошибок на тесте", color=INK_SECONDARY)
    ax.set_title(
        f"Состав ошибок ансамбля (всего {n_total})",
        color=INK,
        fontsize=12,
        pad=12,
    )
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, colors=INK_SECONDARY)
    fig.tight_layout()
    fig.savefig("results/error_composition.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("\nГрафик сохранён: results/error_composition.png")


if __name__ == "__main__":
    main()
