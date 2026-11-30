import json, subprocess, time
from pathlib import Path
p = Path("/home/murilosalem/Documentos/Novonano/PesquisaCoalhada18Nov7/autoresearch-results/events.jsonl")
run = "ab255fc66b08447bbdf2c128da69abfd"
baseline = 2.644285714
while True:
    try:
        events = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        events = [event for event in events if event.get("run_id") == run]
        improves = [event for event in events if event.get("event") == "iteration" and event.get("outcome") == "keep" and float(event["retained_metric"]) < baseline]
        if improves:
            value = min(float(event["retained_metric"]) for event in improves)
            subprocess.run(["notify-send", "AutoResearch: resultado melhor", f"Erro médio: {value:.3f} min (anterior: {baseline:.3f} min)."], check=False)
            break
        if any(event.get("event") in ("complete", "stopped", "error", "blocked") for event in events):
            subprocess.run(["notify-send", "AutoResearch interrompido", "A execução terminou sem registrar uma melhora. Consulte o estado da pesquisa."], check=False)
            break
    except (OSError, ValueError, KeyError):
        pass
    time.sleep(20)
