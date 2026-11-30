"""Read the annotated October and November recordings and evaluate the C++ detector."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd


def annotated_time(rows, label, clock):
    marked = rows.loc[rows[label].notna(), clock]
    if len(marked) != 1:
        raise ValueError(f"Esperada uma anotação de corte, encontradas {len(marked)}")
    return float(marked.iloc[0]) * 60


def recordings(october, november):
    metadata = pd.read_excel(october / "Repeticoes 30_10.xlsx")
    for path in sorted(october.glob("Log*.txt")):
        name = "log" + re.match(r"Log(\d+)", path.name)[1]
        rows = metadata.loc[metadata["ArquivoLog"].str.lower() == name]
        cut = annotated_time(rows, "Tempo de Corte", "tempo")
        yield "30Out", name, path.name, cut, pd.read_csv(path, sep=";", skiprows=6)
    path = november / "Repetiçoes 18.11.xlsx"
    for sheet, frame in pd.read_excel(path, sheet_name=None).items():
        cut = annotated_time(frame, frame.columns[4], "t(min)")
        yield "18Nov", sheet.lower().replace(" ", "-"), path.name, cut, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("october", type=Path)
    parser.add_argument("november", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/avaliar_offline"))
    args = parser.parse_args()

    lots = []
    for campaign, name, source, cut, frame in recordings(args.october, args.november):
        series = frame[["t(min)", "Red", "Green", "Blue"]].apply(pd.to_numeric)
        valid = np.isfinite(series).all(axis=1) & (series.iloc[:, 1:] > 0).all(axis=1)
        samples = series.loc[valid].groupby("t(min)", sort=True).mean().reset_index()
        samples.columns = ["time_s", "red", "green", "blue"]
        samples["time_s"] = (samples["time_s"] * 60).round(6)
        lots.append(dict(id=f"{campaign}-{name}", campaign=campaign, source=source,
                         cut_s=round(cut, 6), discarded=int((~valid).sum()),
                         duplicates=int(valid.sum() - len(samples)),
                         series=samples))
    if {name: sum(lot["campaign"] == name for lot in lots) for name in ("30Out", "18Nov")} != {
        "30Out": 8, "18Nov": 9
    }:
        raise ValueError("Esperadas oito coletas de outubro e nove de novembro")

    request = dict(tolerance_s=20, coverage_min=1, within_min=.9, lots=[
        dict(id=lot["id"], campaign=lot["campaign"], cut_s=lot["cut_s"],
             samples=lot["series"].values.tolist()) for lot in lots
    ])
    result = subprocess.run([str(args.binary.resolve())], input=json.dumps(request),
                            text=True, stdout=subprocess.PIPE, check=True)
    report = json.loads(result.stdout)
    args.output.mkdir(parents=True, exist_ok=True)
    held_out = {}
    for campaign in report["by_campaign"].values():
        held_out.update((row["lot"], row) for row in campaign["validation"]["rows"])
    manifest = []
    for lot in lots:
        series = lot.pop("series")
        path = args.output / f'{lot["id"]}.csv'
        series.to_csv(path, index=False)
        observed_end = float(series["time_s"].iloc[-1])
        metadata = dict(annotations=[dict(s=lot["cut_s"], source="historical")],
                        alarm=held_out[lot["id"]]["alarm_s"], forecast=-1)
        path.with_suffix(".csv.json").write_text(json.dumps(metadata), encoding="utf-8")
        manifest.append(dict(**lot, samples=len(series), observed_end_s=observed_end))
    report["recordings"] = manifest
    (args.output / "resultado.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (args.output / "por-lote.csv").open("w", newline="", encoding="utf-8") as output:
        fields = ["lot", "cut_s", "alarm_s", "error_s", "relative_pct"]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(held_out[lot["id"]] for lot in lots)


if __name__ == "__main__":
    main()
