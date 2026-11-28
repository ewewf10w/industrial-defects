"""Create human-readable results exclusively from measured machine-readable files."""

import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    a = p.parse_args()
    root = Path(a.results)
    rows = list(csv.DictReader((root / "metrics.csv").open()))
    summary = json.loads((root / "summary.json").read_text())
    final = [r for r in rows if r["experiment"] == "padim_d100"]
    lines = [
        "# Фактические результаты экспериментов",
        "",
        "Все значения ниже получены локальным запуском кода. Финальная конфигурация — `padim_d100`, задана до оценки тестового набора. Один seed (42); доверительные интервалы и повторения по нескольким seed не рассчитывались.",
        "",
        "## Сравнение экспериментов",
        "",
        "| Эксперимент | Категории | Image AUROC | Pixel AUROC | Image F1 | Pixel Dice | Pixel AP |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {r['experiment']} | {r['categories']} | {r['image_auroc']:.4f} | {r['pixel_auroc']:.4f} | {r['image_f1']:.4f} | {r['pixel_dice']:.4f} | {r['pixel_ap']:.4f} |"
        )
    lines += [
        "",
        "Макросреднее по категориям. AUROC — качество ранжирования, не accuracy. F1 и Dice используют пороги, рассчитанные только по калибровочным исправным изображениям.",
        "",
        "## Итоговая модель по категориям",
        "",
        "| Категория | Fit / Cal / Test | Image AUROC | Pixel AUROC | F1 | Dice | FP / FN |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in final:
        lines.append(
            f"| {r['category']} | {r['fit_images']} / {r['calibration_images']} / {r['test_images']} | {float(r['image_auroc']):.4f} | {float(r['pixel_auroc']):.4f} | {float(r['image_f1']):.4f} | {float(r['pixel_dice']):.4f} | {r['fp']} / {r['fn']} |"
        )
    totals = {
        k: sum(int(r[k]) for r in final)
        for k in [
            "tn",
            "fp",
            "fn",
            "tp",
            "fit_images",
            "calibration_images",
            "test_images",
        ]
    }
    lines += [
        "",
        f"Всего: обучение {totals['fit_images']}, калибровка {totals['calibration_images']}, тест {totals['test_images']}. На тесте: TP={totals['tp']}, TN={totals['tn']}, FP={totals['fp']}, FN={totals['fn']}.",
        "",
        "## Ошибки и ограничения",
        "",
    ]
    worst = sorted(final, key=lambda r: float(r["image_auroc"]))[:3]
    lines.append(
        "Самые низкие Image AUROC: "
        + ", ".join(f"{r['category']} ({float(r['image_auroc']):.4f})" for r in worst)
        + "."
    )
    allpred = []
    for r in final:
        pred = list(
            csv.DictReader(
                (root / "padim_d100" / r["category"] / "predictions.csv").open()
            )
        )
        allpred += pred
        errors = [s for s in pred if int(s["label"]) != int(s["predicted"])]
        groups = {}
        for s in errors:
            groups[s["defect_type"]] = groups.get(s["defect_type"], 0) + 1
        if groups:
            lines.append(
                f"- `{r['category']}`: "
                + ", ".join(f"{k}: {v}" for k, v in sorted(groups.items()))
                + " ошибочных решений по изображениям."
            )
    grouped = {}
    for row in allpred:
        key = (row["path"].split("/")[0], row["defect_type"])
        grouped.setdefault(key, []).append(row)
    defect_rows = []
    for (category, kind), items in sorted(grouped.items()):
        predicted = sum(int(row["predicted"]) for row in items)
        defect_rows.append(
            {
                "category": category,
                "defect_type": kind,
                "images": len(items),
                "predicted_defective": predicted,
                "metric": "false_positive_rate" if kind == "good" else "recall",
                "value": predicted / len(items),
                "mean_sample_dice": float(
                    np.mean([float(row["dice"]) for row in items])
                ),
            }
        )
    with (root / "defect_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=defect_rows[0])
        writer.writeheader()
        writer.writerows(defect_rows)
    hardest = sorted(
        (row for row in defect_rows if row["defect_type"] != "good"),
        key=lambda row: row["value"],
    )[:10]
    lines += [
        "",
        "Типы дефектов с самой низкой полнотой обнаружения при фиксированном пороге:",
        "",
        "| Категория / дефект | Найдено / всего | Recall |",
        "|---|---:|---:|",
    ]
    for row in hardest:
        lines.append(
            f"| {row['category']} / {row['defect_type']} | {row['predicted_defective']} / {row['images']} | {row['value']:.3f} |"
        )
    lines += [
        "",
        "Полная разбивка находится в `defect_metrics.csv`. Для good поле value означает долю ложных срабатываний, для дефектов — Recall. mean_sample_dice — среднее индивидуальных Dice, оно отличается от Dice по суммарным пикселям категории.",
        "",
        "Возможные причины требуют проверки по картам: PaDiM привязан к координатам, поэтому изменение положения и допустимая вариативность объекта могут давать ложные тревоги; мелкие дефекты ослабляются при уменьшении изображения; сглаживание расширяет границы найденного участка. Это интерпретация механизма, а не экспериментально доказанная причина каждого случая.",
        "",
        "Высокий Pixel AUROC не означает точную бинарную маску: фон занимает большую часть изображения, а консервативный порог, выбранный без дефектов, не оптимизирует Dice. Для оценки локализации следует вместе смотреть Pixel AP, Dice, IoU и примеры.",
        "",
        "Калибровка на исправных объектах позволяет не использовать дефекты при выборе порога, но малое число калибровочных снимков увеличивает нестабильность решений. Обобщение на собственную камеру или другой завод не проверялось.",
        "",
        "## Влияние параметров",
        "",
    ]
    base = {r["experiment"]: r for r in summary}
    if {"padim_d30", "padim_d100", "padim_d100_half_train"} <= base.keys():
        for other in ["padim_d30", "padim_d100_half_train"]:
            lines.append(
                f"По сравнению с `{other}` у `padim_d100` изменение Image AUROC = {base['padim_d100']['image_auroc']-base[other]['image_auroc']:+.4f}, Pixel AUROC = {base['padim_d100']['pixel_auroc']-base[other]['pixel_auroc']:+.4f}. Это наблюдение при одном seed, не доказательство статистической значимости."
            )
    lines += [
        "",
        "## Примеры",
        "",
        "Для каждой категории в `padim_d100/<category>/` сохранён первый тестовый пример каждого типа, включая good, и до восьми дополнительных ошибочных классификаций. Это прозрачное правило отбора, а не подбор только удачных карт. Для полной проверки используйте `predictions.csv`.",
        "",
        "![Сравнение категорий](category_metrics.png)",
        "",
        "Источник изображений: MVTec AD, MVTec Software GmbH, CC BY-NC-SA 4.0.",
    ]
    examples = [
        (
            "bottle/test/broken_large/000.png",
            "Область разрушения найдена, бинарная маска шире разметки.",
        ),
        (
            "cable/test/bent_wire/000.png",
            "Карта выделяет подозрительный участок, но решение по всему изображению не достигает своего порога. Пороги изображения и пикселей независимы.",
        ),
        (
            "leather/test/cut/000.png",
            "Небольшой порез выделяется как значительно более широкая область; это пример различия между обнаружением участка и точной сегментацией.",
        ),
    ]
    for path, note in examples:
        row = next((r for r in allpred if r["path"] == path), None)
        if row is not None:
            cat, _, kind, filename = path.split("/")
            threshold = next(
                float(r["image_threshold"]) for r in final if r["category"] == cat
            )
            lines += [
                "",
                f"**{path}**: оценка {float(row['score']):.3f}, порог {threshold:.3f}, решение {row['predicted']}, Dice {float(row['dice']):.3f}. {note}",
                "",
                f"![{path}](padim_d100/{cat}/{kind}_{Path(filename).stem}.png)",
            ]
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    errors = [r for r in allpred if int(r["label"]) != int(r["predicted"])]
    if errors:
        with (root / "classification_errors.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=errors[0])
            w.writeheader()
            w.writerows(errors)
    fig, ax = plt.subplots(figsize=(11, 6))
    y = np.arange(len(final))
    ax.barh(
        y - 0.18,
        [float(r["image_auroc"]) for r in final],
        0.36,
        label="Image AUROC",
        color="#277da8",
    )
    ax.barh(
        y + 0.18,
        [float(r["pixel_auroc"]) for r in final],
        0.36,
        label="Pixel AUROC",
        color="#f0aa4b",
    )
    ax.set_yticks(y, [r["category"] for r in final])
    ax.set_xlim(0, 1)
    ax.set_xlabel("AUROC")
    ax.set_title("PaDiM / ResNet18 / 100 features — MVTec AD")
    ax.legend(loc="lower left")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(root / "category_metrics.png", dpi=160)
    plt.close(fig)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
