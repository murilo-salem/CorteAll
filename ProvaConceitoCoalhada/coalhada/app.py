"""Interface local de três telas: menu, produção e treino por receita.

Execução: ``python -m coalhada.app``. Sem sensor conectado, o modo Produção
aceita leituras manuais em tempo real ou reproduz uma captura CSV/ensaio.
"""

from __future__ import annotations

import argparse
import math
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import pandas as pd

from coalhada.analysis.real_cut_benchmark import ROOT
from coalhada.analysis.real_cut_quantized import predict_live_quantized
from coalhada.data.real_blue import load_traces
from coalhada.recipe_store import RecipeStore, load_general_model, normalize_capture, read_capture_csv


BACKGROUND = "#f4f7fb"
INK = "#17253b"
MUTED = "#607087"
BLUE = "#2479c5"
PANEL = "#111e29"
PLOT = "#0b1721"
PANEL_GRID = "#243747"
PANEL_TEXT = "#a9c0d0"
PANEL_CYAN = "#45d9f3"
PANEL_AMBER = "#ffbf58"


def minutes(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f} min".replace(".", ",")


def _nice_step(value: float) -> float:
    """Escolhe divisões legíveis para as escalas do gráfico industrial."""
    magnitude = 10 ** math.floor(math.log10(max(value, 1e-9)))
    for multiplier in (1, 2, 5, 10):
        if multiplier * magnitude >= value:
            return multiplier * magnitude
    return 10 * magnitude


def draw_trace(canvas: tk.Canvas, readings: list[tuple[float, float]], cut: float | None = None,
               *, title: str = "TENDÊNCIA / BLUE", status: str = "AGUARDANDO",
               marker_name: str = "CORTE PREVISTO") -> None:
    """Desenha uma tendência tipo HMI/PLC, preservando a escala dos dados reais."""
    canvas.delete("all")
    width = max(canvas.winfo_width(), 400)
    height = max(canvas.winfo_height(), 220)
    left, right, top, bottom = 66, width - 25, 62, height - 43
    canvas.create_rectangle(0, 0, width, height, fill=PANEL, outline=PANEL)
    canvas.create_rectangle(0, 0, width, 42, fill="#192b39", outline="")
    canvas.create_line(0, 42, width, 42, fill="#355062")
    canvas.create_text(17, 21, text=title, fill="#edf8fc", anchor="w",
                       font=("DejaVu Sans Mono", 11, "bold"))
    active = status in {"EM OPERAÇÃO", "CAPTURANDO"}
    canvas.create_oval(width - 193, 16, width - 181, 28,
                       fill=PANEL_CYAN if active else PANEL_AMBER, outline="")
    canvas.create_text(width - 174, 22, text=status, fill=PANEL_TEXT, anchor="w",
                       font=("DejaVu Sans Mono", 9, "bold"))

    last_time = max((point[0] for point in readings), default=0.0)
    x_step = _nice_step(max(20.0, last_time, cut or 0.0) / 6)
    x_max = max(20.0, math.ceil(max(last_time, cut or 0.0, 20.0) / x_step) * x_step)
    if readings:
        y_values = [point[1] for point in readings]
        low, high = min(y_values), max(y_values)
        padding = max(2.0, (high - low) * .12)
        y_step = _nice_step((high - low + 2 * padding) / 4)
        y_min = math.floor((low - padding) / y_step) * y_step
        y_max = math.ceil((high + padding) / y_step) * y_step
    else:
        y_min, y_max, y_step = 0.0, 100.0, 25.0

    canvas.create_rectangle(left, top, right, bottom, fill=PLOT, outline="#436078")

    x_ticks = int(round(x_max / x_step))
    for tick in range(x_ticks + 1):
        x_value = tick * x_step
        xx = left + x_value / x_max * (right - left)
        canvas.create_line(xx, top, xx, bottom, fill=PANEL_GRID, dash=(2, 4))
        canvas.create_text(xx, bottom + 12, text=f"{x_value:g}", fill=PANEL_TEXT,
                           font=("DejaVu Sans Mono", 8))
    y_ticks = int(round((y_max - y_min) / y_step))
    for tick in range(y_ticks + 1):
        y_value = y_min + tick * y_step
        yy = bottom - tick / max(y_ticks, 1) * (bottom - top)
        canvas.create_line(left, yy, right, yy, fill=PANEL_GRID, dash=(2, 4))
        if readings:
            canvas.create_text(left - 8, yy, text=f"{y_value:g}", fill=PANEL_TEXT,
                               anchor="e", font=("DejaVu Sans Mono", 8))
    canvas.create_text(left, 51, text="BLUE [u]", fill=PANEL_TEXT, anchor="w",
                       font=("DejaVu Sans Mono", 8, "bold"))
    canvas.create_text(right, height - 11, text="TEMPO DESDE O INÍCIO [min]",
                       fill=PANEL_TEXT, anchor="e", font=("DejaVu Sans Mono", 8))

    def position(point):
        x, y = point
        return (left + x / x_max * (right - left),
                bottom - (y - y_min) / (y_max - y_min) * (bottom - top))

    if cut is not None:
        marker = left + cut / x_max * (right - left)
        canvas.create_line(marker, top, marker, bottom, fill=PANEL_AMBER,
                           width=2, dash=(7, 4), tags="cut_marker")
        label = f"{marker_name}  {cut:.1f} min".replace(".", ",")
        label_x = min(max(marker, left + 95), right - 95)
        canvas.create_rectangle(label_x - 94, top + 7, label_x + 94, top + 29,
                                fill="#564025", outline=PANEL_AMBER)
        canvas.create_text(label_x, top + 18, text=label, fill="#fff1d5",
                           font=("DejaVu Sans Mono", 8, "bold"))
    if not readings:
        canvas.create_text((left + right) / 2, (top + bottom) / 2,
                           text="AGUARDANDO LEITURAS", fill=PANEL_TEXT,
                           font=("DejaVu Sans Mono", 11, "bold"))
        return
    for previous, current in zip(readings, readings[1:]):
        canvas.create_line(*position(previous), *position(current), fill="#165a6b", width=5)
        canvas.create_line(*position(previous), *position(current), fill=PANEL_CYAN, width=2)
    for point in readings:
        px, py = position(point)
        canvas.create_oval(px - 2, py - 2, px + 2, py + 2,
                           fill=PANEL_CYAN, outline=PANEL_CYAN)
    px, py = position(readings[-1])
    canvas.create_oval(px - 6, py - 6, px + 6, py + 6,
                       fill=PLOT, outline=PANEL_CYAN, width=2, tags="latest_reading")
    canvas.create_oval(px - 2, py - 2, px + 2, py + 2,
                       fill=PANEL_CYAN, outline=PANEL_CYAN)
    canvas.create_text(right - 7, 51, text=f"ÚLTIMO: {readings[-1][1]:.1f}".replace(".", ","),
                       fill=PANEL_CYAN, anchor="e", font=("DejaVu Sans Mono", 8, "bold"))


class CoalhadaApp:
    def __init__(self, root: tk.Tk, *, store: RecipeStore | None = None,
                 workbook: Path | None = None):
        self.root = root
        self.store = store or RecipeStore()
        self.workbook = workbook or ROOT / "TestesReais09Setembro.xlsx"
        self.historical = load_traces(self.workbook)[0] if self.workbook.exists() else {}
        self.root.title("Ponto de corte da coalhada")
        self.root.geometry("1000x740")
        self.root.minsize(800, 600)
        self.root.configure(bg=BACKGROUND)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=BACKGROUND)
        style.configure("TLabel", background=BACKGROUND, foreground=INK, font=("Arial", 11))
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Title.TLabel", font=("Arial", 22, "bold"))
        style.configure("Metric.TLabel", font=("Arial", 20, "bold"), foreground=BLUE)
        style.configure("TButton", padding=(12, 8), font=("Arial", 10))
        style.configure("Primary.TButton", padding=(16, 10), font=("Arial", 11, "bold"))
        style.configure("TCombobox", padding=4)
        self.body = ttk.Frame(root, padding=24)
        self.body.pack(fill="both", expand=True)
        self.after_id: str | None = None
        self.training_after_id: str | None = None
        self.production_running = False
        self.training_running = False
        self.production_points: list[tuple[float, float]] = []
        self.training_points: list[tuple[float, float]] = []
        self.training_cut: float | None = None
        self.production_alarm: float | None = None
        self.replay: pd.DataFrame | None = None
        self.replay_index = 0
        self.production_started = 0.0
        self.training_started = 0.0
        self.production_clock = 0.0
        self.production_artifact: dict | None = None
        self.recipe_choice: dict[str, str | None] = {}
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.show_menu()

    def _on_close(self):
        if self.training_running and self.training_points:
            if not messagebox.askyesno("Descartar captura?",
                                       "A captura manual não foi finalizada. Deseja sair mesmo assim?"):
                return
        self._clear()
        self.root.destroy()

    def _clear(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.training_after_id is not None:
            self.root.after_cancel(self.training_after_id)
            self.training_after_id = None
        self.production_running = False
        self.training_running = False
        for child in self.body.winfo_children():
            child.destroy()

    def _header(self, title: str, subtitle: str):
        top = ttk.Frame(self.body)
        top.pack(fill="x", pady=(0, 20))
        ttk.Button(top, text="← Menu", command=self.show_menu).pack(side="left", padx=(0, 20))
        column = ttk.Frame(top)
        column.pack(side="left")
        ttk.Label(column, text=title, style="Title.TLabel").pack(anchor="w")
        ttk.Label(column, text=subtitle, style="Muted.TLabel").pack(anchor="w")

    def show_menu(self):
        if self.training_running and self.training_points:
            if not messagebox.askyesno("Descartar captura?",
                                       "Há uma captura manual em andamento. Deseja descartá-la?"):
                return
        self._clear()
        ttk.Label(self.body, text="Ponto de corte da coalhada", style="Title.TLabel").pack(
            anchor="center", pady=(75, 8))
        ttk.Label(self.body, text="Escolha como deseja usar as séries de Blue.",
                  style="Muted.TLabel").pack(pady=(0, 45))
        menu = ttk.Frame(self.body)
        menu.pack()
        ttk.Button(menu, text="Produção  ·  padrão", style="Primary.TButton",
                   command=self.show_production, width=27).pack(pady=8)
        ttk.Button(menu, text="Treino  ·  receitas", style="Primary.TButton",
                   command=self.show_training, width=27).pack(pady=8)
        ttk.Label(self.body, text="Modelo geral: experimental, calibrado nos 15 ensaios históricos."
                  " Receitas novas usam apenas suas próprias capturas.",
                  style="Muted.TLabel", wraplength=650, justify="center").pack(pady=45)
        self.root.bind("<Return>", lambda event: self.show_production())

    def _recipe_options(self, include_general: bool) -> dict[str, str | None]:
        result: dict[str, str | None] = {}
        if include_general:
            result["Modelo geral · 15 ensaios históricos"] = None
        for recipe in self.store.recipes():
            status = self.store.recipe_status(recipe["id"])
            suffix = f"{status['captures']} captura(s)" if status["trained"] else "sem calibração"
            result[f"{recipe['name']} · {suffix}"] = recipe["id"]
        return result

    def show_production(self):
        self._clear()
        self.root.unbind("<Return>")
        self._header("Produção", "Consuma leituras em sequência e acompanhe o corte previsto.")
        self.recipe_choice = self._recipe_options(include_general=True)
        controls = ttk.Frame(self.body)
        controls.pack(fill="x", pady=(0, 12))
        ttk.Label(controls, text="Receita/modelo").grid(row=0, column=0, sticky="w")
        self.production_recipe = ttk.Combobox(controls, state="readonly", width=40,
                                               values=list(self.recipe_choice))
        self.production_recipe.grid(row=1, column=0, padx=(0, 20), sticky="w")
        self.production_recipe.current(0)
        ttk.Label(controls, text="Origem").grid(row=0, column=1, sticky="w")
        self.source_var = tk.StringVar(value="replay")
        self.source_buttons = [ttk.Radiobutton(controls, text="Reprodução", variable=self.source_var,
                                                value="replay"),
                               ttk.Radiobutton(controls, text="Leitura manual ao vivo",
                                                variable=self.source_var, value="manual")]
        self.source_buttons[0].grid(row=1, column=1, sticky="w")
        self.source_buttons[1].grid(row=1, column=2, sticky="w")

        import_row = ttk.Frame(self.body)
        import_row.pack(fill="x", pady=(0, 10))
        self.production_csv_button = ttk.Button(import_row, text="Abrir captura CSV",
                                                 command=self._load_production_csv)
        self.production_csv_button.pack(side="left")
        ttk.Label(import_row, text="ou ensaio de exemplo:").pack(side="left", padx=(16, 6))
        self.example_choice = ttk.Combobox(import_row, state="readonly", width=13,
                                            values=[f"Cenário {i}" for i in self.historical])
        self.example_choice.pack(side="left")
        if self.historical:
            self.example_choice.current(0)
        self.production_example_button = ttk.Button(import_row, text="Carregar",
                                                     command=self._load_example)
        self.production_example_button.pack(side="left", padx=6)
        self.source_status = tk.StringVar(value="Carregue um CSV ou exemplo; ou escolha entrada manual.")
        ttk.Label(self.body, textvariable=self.source_status, style="Muted.TLabel").pack(anchor="w")

        actions = ttk.Frame(self.body)
        actions.pack(fill="x", pady=(12, 12))
        ttk.Button(actions, text="Iniciar série", style="Primary.TButton",
                   command=self._start_production).pack(side="left")
        ttk.Button(actions, text="Parar", command=self._stop_production_user).pack(side="left", padx=10)
        ttk.Label(actions, text="Velocidade da reprodução:").pack(side="left", padx=(20, 5))
        self.speed = ttk.Combobox(actions, state="readonly", width=9,
                                  values=("1×", "10×", "60×", "120×"))
        self.speed.set("120×")
        self.speed.pack(side="left")

        manual = ttk.Frame(self.body)
        manual.pack(fill="x", pady=(0, 10))
        ttk.Label(manual, text="Nova leitura Blue:").pack(side="left")
        self.production_blue = ttk.Entry(manual, width=15)
        self.production_blue.pack(side="left", padx=8)
        ttk.Button(manual, text="Registrar leitura", command=self._add_production_reading).pack(side="left")

        metrics = ttk.Frame(self.body)
        metrics.pack(fill="x", pady=(6, 10))
        self.clock_label = tk.StringVar(value="0,00 min")
        self.blue_label = tk.StringVar(value="—")
        self.cut_label = tk.StringVar(value="Aguardando 17 min")
        self._metric(metrics, "Tempo", self.clock_label, 0)
        self._metric(metrics, "Último Blue", self.blue_label, 1)
        self._metric(metrics, "Ponto de corte previsto", self.cut_label, 2)
        self.production_status = tk.StringVar(value="Pronto para iniciar.")
        ttk.Label(self.body, textvariable=self.production_status, style="Muted.TLabel").pack(anchor="w")
        self.production_chart = tk.Canvas(self.body, height=250, bg=PANEL, highlightthickness=0)
        self.production_chart.pack(fill="both", expand=True, pady=(10, 0))
        self.production_chart.bind("<Configure>", lambda event: self._draw_production_chart())
        self._draw_production_chart()

    def _draw_production_chart(self):
        draw_trace(self.production_chart, self.production_points, self.production_alarm,
                   title="TENDÊNCIA / PRODUÇÃO",
                   status="EM OPERAÇÃO" if self.production_running else "PARADO")

    @staticmethod
    def _metric(parent, label: str, value: tk.StringVar, column: int):
        box = ttk.Frame(parent, padding=(0, 0, 35, 0))
        box.grid(row=0, column=column, sticky="w")
        ttk.Label(box, text=label, style="Muted.TLabel").pack(anchor="w")
        ttk.Label(box, textvariable=value, style="Metric.TLabel").pack(anchor="w")

    def _load_production_csv(self):
        path = filedialog.askopenfilename(title="Captura CSV", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            self.replay = read_capture_csv(path)
        except (ValueError, OSError, pd.errors.ParserError) as error:
            messagebox.showerror("CSV inválido", str(error))
            return
        self.source_var.set("replay")
        self.source_status.set(f"CSV carregado: {Path(path).name} · {len(self.replay)} leituras")

    def _load_example(self):
        if not self.historical or not self.example_choice.get():
            messagebox.showinfo("Exemplos", "Planilha histórica não encontrada.")
            return
        scenario = int(self.example_choice.get().split()[-1])
        self.replay = normalize_capture(self.historical[scenario])
        self.source_var.set("replay")
        self.source_status.set(f"Exemplo histórico: cenário {scenario} · {len(self.replay)} leituras"
                               " · demonstração, não validação externa")

    def _start_production(self):
        self._stop_production()
        recipe_id = self.recipe_choice[self.production_recipe.get()]
        try:
            artifact = load_general_model() if recipe_id is None else self.store.model_for(recipe_id)
        except (ValueError, FileNotFoundError, OSError) as error:
            messagebox.showerror("Modelo indisponível", str(error))
            return
        if self.source_var.get() == "replay" and self.replay is None:
            messagebox.showinfo("Origem", "Carregue um CSV ou ensaio de exemplo antes de iniciar.")
            return
        self.production_artifact = artifact
        self.production_points = []
        self.production_alarm = None
        self.production_clock = 0.0
        self.replay_index = 0
        self.production_started = time.monotonic()
        self.production_running = True
        self._set_production_controls(False)
        self.clock_label.set("0,00 min")
        self.blue_label.set("—")
        self.cut_label.set("Aguardando 17 min")
        self.production_status.set("Série iniciada. A previsão será confirmada aos 17 min.")
        self._draw_production_chart()
        self._production_tick()

    def _stop_production(self):
        self.production_running = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if hasattr(self, "production_recipe") and self.production_recipe.winfo_exists():
            self._set_production_controls(True)
            self._draw_production_chart()

    def _stop_production_user(self):
        self._stop_production()
        self.production_status.set("Série parada. O último corte previsto permanece visível.")

    def _set_production_controls(self, enabled: bool):
        combo_state = "readonly" if enabled else "disabled"
        button_state = "normal" if enabled else "disabled"
        self.production_recipe.configure(state=combo_state)
        self.speed.configure(state=combo_state)
        self.example_choice.configure(state=combo_state)
        self.production_csv_button.configure(state=button_state)
        self.production_example_button.configure(state=button_state)
        for button in self.source_buttons:
            button.configure(state=button_state)

    def _add_production_reading(self):
        if not self.production_running or self.source_var.get() != "manual":
            messagebox.showinfo("Leitura", "Inicie a série em modo manual antes de registrar Blue.")
            return
        try:
            blue = float(self.production_blue.get().replace(",", "."))
            if not pd.notna(blue) or not abs(blue) < float("inf"):
                raise ValueError
        except ValueError:
            messagebox.showerror("Blue inválido", "Informe um valor numérico finito.")
            return
        clock = (time.monotonic() - self.production_started) / 60
        self.production_points.append((clock, blue))
        self.production_blue.delete(0, "end")
        self._update_production_display()

    def _production_tick(self):
        if not self.production_running:
            return
        elapsed = time.monotonic() - self.production_started
        if self.source_var.get() == "replay":
            factor = int(self.speed.get().removesuffix("×"))
            self.production_clock = elapsed * factor / 60
            assert self.replay is not None
            while (self.replay_index < len(self.replay)
                   and float(self.replay.time_min.iloc[self.replay_index]) <= self.production_clock):
                row = self.replay.iloc[self.replay_index]
                self.production_points.append((float(row.time_min), float(row.blue)))
                self.replay_index += 1
        else:
            self.production_clock = elapsed / 60
        self._update_production_display()
        if (self.source_var.get() == "replay" and self.replay is not None
                and self.replay_index >= len(self.replay)):
            self.production_status.set("Reprodução concluída; alerta calculado com o prefixo disponível.")
            self._stop_production()
            return
        self.after_id = self.root.after(100, self._production_tick)

    def _update_production_display(self):
        self.clock_label.set(minutes(self.production_clock))
        if self.production_points:
            self.blue_label.set(f"{self.production_points[-1][1]:.1f}".replace(".", ","))
        if (self.production_alarm is None and self.production_artifact is not None
                and self.production_clock >= float(self.production_artifact["horizon_min"])
                and not self.production_points):
            self.cut_label.set("Leituras insuficientes")
            self.production_status.set("Nenhuma leitura disponível antes do compromisso.")
        if (self.production_alarm is None and self.production_artifact is not None
                and self.production_clock >= float(self.production_artifact["horizon_min"])
                and self.production_points):
            prefix = pd.DataFrame(self.production_points, columns=["time_min", "blue"])
            state = predict_live_quantized(prefix, self.production_artifact,
                                            clock_min=max(self.production_clock, float(prefix.time_min.iloc[-1])))
            if state.alarm_min is not None:
                self.production_alarm = state.alarm_min
                self.cut_label.set(minutes(self.production_alarm))
            elif state.status == "unobservable":
                self.cut_label.set("Leituras insuficientes")
                self.production_status.set("São necessárias três leituras anteriores a 17 min.")
        if self.production_alarm is not None:
            remaining = self.production_alarm - self.production_clock
            self.production_status.set("Corte previsto atingido." if remaining <= 0 else
                                       f"Alerta confirmado. Faltam {minutes(remaining)}.")
        self._draw_production_chart()

    def show_training(self):
        self._clear()
        self.root.unbind("<Return>")
        self._header("Treino", "Cada captura termina na última leitura, usada como corte provisório.")
        top = ttk.Frame(self.body)
        top.pack(fill="x", pady=(0, 14))
        ttk.Label(top, text="Receita:").pack(side="left")
        recipes = self.store.recipes()
        self.training_recipe_ids = {item["name"]: item["id"] for item in recipes}
        self.training_recipe = ttk.Combobox(top, state="readonly", width=23,
                                             values=list(self.training_recipe_ids))
        self.training_recipe.pack(side="left", padx=8)
        self.training_recipe.current(0)
        self.training_recipe.bind("<<ComboboxSelected>>", lambda event: self._refresh_training())
        self.new_recipe_button = ttk.Button(top, text="Nova receita", command=self._new_recipe)
        self.new_recipe_button.pack(side="left", padx=8)
        self.training_status = tk.StringVar()
        ttk.Label(self.body, textvariable=self.training_status, style="Muted.TLabel",
                  wraplength=900).pack(anchor="w", pady=(0, 10))

        source = ttk.Frame(self.body)
        source.pack(fill="x", pady=(0, 10))
        ttk.Button(source, text="Adicionar captura CSV", command=self._import_training_csv).pack(side="left")
        ttk.Label(source, text="ou exemplo:").pack(side="left", padx=(20, 6))
        self.training_example = ttk.Combobox(source, state="readonly", width=13,
                                              values=[f"Cenário {i}" for i in self.historical])
        self.training_example.pack(side="left")
        if self.historical:
            self.training_example.current(0)
        ttk.Button(source, text="Adicionar ensaio", command=self._import_training_example).pack(
            side="left", padx=6)

        manual = ttk.Frame(self.body)
        manual.pack(fill="x", pady=(0, 10))
        ttk.Button(manual, text="Iniciar captura manual", command=self._start_training_capture).pack(side="left")
        ttk.Label(manual, text="Blue:").pack(side="left", padx=(16, 4))
        self.training_blue = ttk.Entry(manual, width=12)
        self.training_blue.pack(side="left")
        ttk.Button(manual, text="Registrar leitura", command=self._add_training_reading).pack(
            side="left", padx=6)
        ttk.Button(manual, text="Finalizar: última leitura = corte",
                   command=self._finish_training_capture).pack(side="left", padx=6)
        self.training_clock_label = tk.StringVar(value="Captura parada")
        ttk.Label(self.body, textvariable=self.training_clock_label,
                  style="Muted.TLabel").pack(anchor="w")
        self.capture_list = tk.Listbox(self.body, height=7, font=("Arial", 10),
                                       bg="white", fg=INK, highlightthickness=0)
        self.capture_list.pack(fill="x", pady=(10, 10))
        self.training_chart = tk.Canvas(self.body, height=250, bg=PANEL, highlightthickness=0)
        self.training_chart.pack(fill="both", expand=True)
        self.training_chart.bind("<Configure>", lambda event: self._draw_training_chart())
        self._refresh_training()

    def _draw_training_chart(self):
        draw_trace(self.training_chart, self.training_points, self.training_cut,
                   title="TENDÊNCIA / TREINO",
                   status="CAPTURANDO" if self.training_running else "CAPTURA SALVA"
                   if self.training_cut is not None else "AGUARDANDO",
                   marker_name="CORTE REGISTRADO")

    def _selected_recipe(self) -> str:
        return self.training_recipe_ids[self.training_recipe.get()]

    def _refresh_training(self):
        recipe_id = self._selected_recipe()
        status = self.store.recipe_status(recipe_id)
        detail = ("Ridge calibrado" if status["trained"] else "sem Ridge calibrado")
        self.training_status.set(f"{status['captures']} captura(s) · {detail} · "
                                 f"{status['confidence']}. Cada nova captura recalibra esta receita.")
        self.capture_list.delete(0, "end")
        paths = self.store.capture_paths(recipe_id)
        for number, path in enumerate(paths, 1):
            capture = pd.read_csv(path)
            self.capture_list.insert("end", f"{number:02d}  {path.name}   corte: "
                                           f"{minutes(float(capture.time_min.iloc[-1]))}")
        if paths and not self.training_running:
            capture = pd.read_csv(paths[-1])
            self.training_points = list(capture[["time_min", "blue"]].itertuples(index=False, name=None))
            self.training_cut = float(capture.time_min.iloc[-1])
        elif not paths and not self.training_running:
            self.training_points = []
            self.training_cut = None
        self._draw_training_chart()

    def _new_recipe(self):
        if self.training_running:
            messagebox.showinfo("Captura em andamento", "Finalize a captura antes de trocar de receita.")
            return
        recipe = self.store.create_recipe()
        self.training_recipe_ids[recipe["name"]] = recipe["id"]
        self.training_recipe.configure(values=list(self.training_recipe_ids))
        self.training_recipe.set(recipe["name"])
        self.training_points = []
        self._refresh_training()

    def _store_training_capture(self, data: pd.DataFrame, source: str):
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            result = self.store.add_capture(self._selected_recipe(), data, source=source)
        except (ValueError, OSError) as error:
            messagebox.showerror("Não foi possível adicionar", str(error))
            return
        finally:
            self.root.configure(cursor="")
        self.training_points = list(normalize_capture(data)[["time_min", "blue"]].itertuples(
            index=False, name=None))
        self._refresh_training()
        messagebox.showinfo("Receita recalibrada",
                            f"Captura adicionada. {result['capture_count']} captura(s) nesta receita.\n"
                            f"{result['status']['confidence']}."
                            + ("\nEste cenário histórico não é um novo ensaio independente."
                               if source.startswith("cenário histórico") else ""))

    def _import_training_csv(self):
        if self.training_running:
            messagebox.showinfo("Captura em andamento", "Finalize a captura antes de importar outra.")
            return
        path = filedialog.askopenfilename(title="Captura CSV", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            data = read_capture_csv(path)
        except (ValueError, OSError, pd.errors.ParserError) as error:
            messagebox.showerror("CSV inválido", str(error))
            return
        self._store_training_capture(data, Path(path).name)

    def _import_training_example(self):
        if self.training_running:
            messagebox.showinfo("Captura em andamento", "Finalize a captura antes de importar outra.")
            return
        if not self.historical or not self.training_example.get():
            messagebox.showinfo("Exemplos", "Planilha histórica não encontrada.")
            return
        scenario = int(self.training_example.get().split()[-1])
        self._store_training_capture(self.historical[scenario], f"cenário histórico {scenario}")

    def _start_training_capture(self):
        if self.training_running:
            messagebox.showinfo("Captura em andamento", "Esta captura já foi iniciada.")
            return
        self.training_running = True
        self.training_points = []
        self.training_cut = None
        self.training_started = time.monotonic()
        self.training_recipe.configure(state="disabled")
        self._draw_training_chart()
        self._training_tick()

    def _training_tick(self):
        if not self.training_running:
            return
        self.training_clock_label.set(f"Capturando · {minutes((time.monotonic() - self.training_started) / 60)}"
                                      f" · {len(self.training_points)} leitura(s)")
        self.training_after_id = self.root.after(500, self._training_tick)

    def _add_training_reading(self):
        if not self.training_running:
            messagebox.showinfo("Captura", "Inicie a captura manual primeiro.")
            return
        try:
            blue = float(self.training_blue.get().replace(",", "."))
            if not pd.notna(blue) or not abs(blue) < float("inf"):
                raise ValueError
        except ValueError:
            messagebox.showerror("Blue inválido", "Informe um valor numérico finito.")
            return
        elapsed = (time.monotonic() - self.training_started) / 60
        self.training_points.append((elapsed, blue))
        self.training_blue.delete(0, "end")
        self._draw_training_chart()

    def _finish_training_capture(self):
        if not self.training_running:
            messagebox.showinfo("Captura", "Nenhuma captura manual em andamento.")
            return
        data = pd.DataFrame(self.training_points, columns=["time_min", "blue"])
        try:
            normalize_capture(data)
        except ValueError as error:
            messagebox.showerror("Captura insuficiente", str(error))
            return
        self.training_running = False
        self.training_recipe.configure(state="readonly")
        if self.training_after_id is not None:
            self.root.after_cancel(self.training_after_id)
            self.training_after_id = None
        self.training_clock_label.set("Captura encerrada no instante da última leitura.")
        self._store_training_capture(data, "manual")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Diretório de capturas e modelos (padrão: XDG_DATA_HOME/coalhada)")
    parser.add_argument("--workbook", type=Path, default=ROOT / "TestesReais09Setembro.xlsx")
    args = parser.parse_args()
    root = tk.Tk()
    CoalhadaApp(root, store=RecipeStore(args.data_dir), workbook=args.workbook)
    root.mainloop()


if __name__ == "__main__":
    main()
