"""Собирает results/*/metrics.json в таблицу Markdown: python -m src.export_metrics > results/metrics_table.md"""
import glob, json, os

rows = []
for f in sorted(glob.glob("results/*/metrics.json")):
    m = json.load(open(f, encoding="utf-8"))
    st = m.get("stats", {})
    if "test" in m:
        t = m["test"]
        rows.append(f"| {m['tag']} | {m['backend']} | {m['threshold']:.2f} | {t['precision']:.3f} | {t['recall']:.3f} | "
                    f"{t['f1']:.3f} | {t['AP@0.5']:.3f} | {t['page']['f1']:.3f} | {t['corner_err']*100:.2f} % | {m['sec_per_page']:.2f} |")
    else:
        rows.append(f"| {m['tag']} | {m['backend']} | {m['threshold']:.2f} | – | – | – | – | – | – | {m['sec_per_page']:.2f} |"
                    f" <!-- без разметки: страниц {st.get('pages')}, с таблицами {st.get('pages_with_tables')} -->")
print("| Запуск | Модель | Порог | Precision | Recall | F1 | AP@0.5 | F1 страницы | Ошибка углов | с/стр. |")
print("|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
