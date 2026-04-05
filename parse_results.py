"""
parse_results.py
================
Extrai métricas dos arquivos stats.txt gerados pelo gem5 e
gera gráficos comparativos para cada experimento.

Uso:
  python3 parse_results.py [opções]

  --results   diretório com os resultados   (padrão: ./results)
  --outdir    diretório para os gráficos    (padrão: ./plots)
  --show      exibe os gráficos na tela além de salvar

Dependências:
  pip install matplotlib pandas numpy

Métricas extraídas:
  - IPC                    (system.cpu.ipc  ou  system.cpu0.ipc)
  - Miss rate L1-D         (system.cpu.dcache.overall_miss_rate::total)
  - Miss rate L2           (system.l2.overall_miss_rate::total)
  - Latência média L1-D    (system.cpu.dcache.overall_avg_miss_latency::total)
  - MPKI                   (calculado: misses / (insts / 1000))
"""

import os
import re
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict

try:
    import matplotlib
    matplotlib.use("Agg")          # backend sem display; troque por "TkAgg" se quiser --show
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    import numpy as np
except ImportError:
    print("Erro: instale matplotlib e numpy:  pip install matplotlib numpy")
    sys.exit(1)

# ---------------------------------------------------------------------------
# MÉTRICAS DE INTERESSE
# Cada entrada: (chave_interna, [possíveis nomes no stats.txt], descrição, unidade)
# ---------------------------------------------------------------------------
METRICS = [
    ("ipc",
     ["system.cpu.ipc",
      "system.cpu0.ipc"],
     "IPC (Instructions Per Cycle)",
     "IPC"),

    # gem5 25.x: overallMissRate::total  (camelCase, sem underscore)
    ("l1d_miss_rate",
     ["system.cpu.dcache.overallMissRate::total",
      "system.cpu.dcache.demandMissRate::total",
      "system.cpu0.dcache.overallMissRate::total",
      "system.cpu0.dcache.demandMissRate::total"],
     "Miss Rate L1-D",
     "miss rate"),

    ("l2_miss_rate",
     ["system.l2.overallMissRate::total",
      "system.l2.demandMissRate::total",
      "system.l2cache.overallMissRate::total"],
     "Miss Rate L2",
     "miss rate"),

    ("l1d_avg_latency",
     ["system.cpu.dcache.overallAvgMissLatency::total",
      "system.cpu.dcache.demandAvgMissLatency::total",
      "system.cpu0.dcache.overallAvgMissLatency::total"],
     "Latência Média L1-D",
     "ciclos"),

    ("num_insts",
     ["simInsts",
      "system.cpu.committedInsts",
      "system.cpu0.committedInsts"],
     "Instruções Commitadas",
     "insts"),

    ("l1d_misses",
     ["system.cpu.dcache.overallMisses::total",
      "system.cpu.dcache.demandMisses::total",
      "system.cpu0.dcache.overallMisses::total"],
     "Misses L1-D (absoluto)",
     "misses"),

    ("sim_ticks",
     ["simTicks"],
     "Tempo de Simulação",
     "ticks"),
]

# Mapeamento nome → índice para lookup rápido
METRIC_KEYS = {m[0]: m for m in METRICS}

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO DE EXPERIMENTOS (igual ao run_experiments.py)
# ---------------------------------------------------------------------------
EXP_CONFIG = {
    "e1": {
        "name":       "E1 — Tamanho de Cache L1",
        "vary_param": "l1d_size",
        "x_label":    "Tamanho L1-D",
        "x_order":    ["8kB", "16kB", "32kB", "64kB", "128kB"],
    },
    "e2": {
        "name":       "E2 — Associatividade L1",
        "vary_param": "l1d_assoc",
        "x_label":    "Associatividade (vias)",
        "x_order":    ["1", "2", "4", "8", "16"],
    },
    "e3": {
        "name":       "E3 — Prefetchers",
        "vary_param": "prefetcher",
        "x_label":    "Prefetcher",
        "x_order":    ["NULL", "StridePrefetcher", "TaggedPrefetcher",
                       "BOPPrefetcher", "SignaturePathPrefetcher"],
    },
    "e4": {
        "name":       "E4 — Tamanho de Linha de Cache",
        "vary_param": "cacheline",
        "x_label":    "Cacheline Size (bytes)",
        "x_order":    ["64", "128", "256", "512"],
    },
}

# ---------------------------------------------------------------------------
# PALETA E ESTILO
# ---------------------------------------------------------------------------
COLORS = ["#2563EB", "#16A34A", "#DC2626", "#D97706", "#7C3AED",
          "#0891B2", "#BE185D", "#65A30D"]

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "figure.dpi":        150,
    "savefig.dpi":       150,
    "savefig.bbox":      "tight",
})

# ---------------------------------------------------------------------------
# PARSING
# ---------------------------------------------------------------------------

def parse_stats_file(stats_path: str) -> dict:
    """
    Lê um stats.txt do gem5 e retorna um dicionário {nome_metrica: valor_float}.
    Ignora linhas de comentário (começam com #) e linhas sem valor numérico.
    """
    values = {}
    # Suporta nomes com :: (gem5 25.x): system.cpu.dcache.overallMissRate::total
    pattern = re.compile(r"^(\S+)\s+([-\d\.eE\+nan]+)\s")

    try:
        with open(stats_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                m = pattern.match(line)
                if m:
                    key = m.group(1)
                    try:
                        values[key] = float(m.group(2))
                    except ValueError:
                        pass
    except FileNotFoundError:
        pass

    return values


def extract_metrics(raw: dict) -> dict:
    """
    A partir do dicionário bruto, extrai as métricas de interesse
    tentando os nomes alternativos definidos em METRICS.
    Para múltiplos núcleos, agrega IPC somando system.cpuN.ipc.
    Calcula MPKI se as métricas base estiverem disponíveis.
    """
    out = {}
    for key, names, desc, unit in METRICS:
        for name in names:
            if name in raw:
                out[key] = raw[name]
                break

    # Agregação para múltiplos núcleos (E4):
    # Se não encontrou ipc simples, tenta somar system.cpu0.ipc + cpu1.ipc + ...
    if "ipc" not in out:
        total_ipc = 0.0
        n = 0
        for i in range(16):
            k = f"system.cpu{i}.ipc"
            if k in raw:
                total_ipc += raw[k]
                n += 1
        if n > 0:
            out["ipc"] = total_ipc   # IPC agregado (soma dos núcleos)

    # Agrega misses L1-D de múltiplos núcleos
    if "l1d_misses" not in out:
        total = 0.0
        n = 0
        for i in range(16):
            for suffix in ["overallMisses::total", "demandMisses::total"]:
                k = f"system.cpu{i}.dcache.{suffix}"
                if k in raw:
                    total += raw[k]
                    n += 1
                    break
        if n > 0:
            out["l1d_misses"] = total

    # Agrega accesses para miss rate de múltiplos núcleos
    if "l1d_miss_rate" not in out and "l1d_misses" in out:
        total_acc = 0.0
        n = 0
        for i in range(16):
            for suffix in ["overallAccesses::total", "demandAccesses::total"]:
                k = f"system.cpu{i}.dcache.{suffix}"
                if k in raw:
                    total_acc += raw[k]
                    n += 1
                    break
        if n > 0 and total_acc > 0:
            out["l1d_miss_rate"] = out["l1d_misses"] / total_acc

    # num_insts: tenta simInsts primeiro (global), depois soma por CPU
    if "num_insts" not in out:
        if "simInsts" in raw:
            out["num_insts"] = raw["simInsts"]
        else:
            total = sum(raw[f"system.cpu{i}.committedInsts"]
                        for i in range(16)
                        if f"system.cpu{i}.committedInsts" in raw)
            if total > 0:
                out["num_insts"] = total

    # MPKI = (misses_L1D / committed_insts) * 1000
    if "l1d_misses" in out and "num_insts" in out and out["num_insts"] > 0:
        out["mpki"] = (out["l1d_misses"] / out["num_insts"]) * 1000.0

    return out


def load_all_results(results_dir: str) -> dict:
    """
    Varre o diretório de resultados, lê cada stats.txt e retorna
    um dicionário agrupado por experimento.

    Estrutura retornada:
      {
        "e1": [
          {"label": "e1_l1d_size_8kB", "vary_value": "8kB", "metrics": {...}},
          ...
        ],
        ...
      }
    """
    # Tenta carregar summary.json para metadados
    summary_path = os.path.join(results_dir, "summary.json")
    summary = []
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)

    # Indexa summary por label para lookup rápido
    summary_index = {e["label"]: e for e in summary}

    grouped = defaultdict(list)

    # Varre subdiretórios
    for entry in sorted(Path(results_dir).iterdir()):
        if not entry.is_dir():
            continue

        stats_file = entry / "stats.txt"
        if not stats_file.exists():
            continue

        label = entry.name

        # Determina exp_id e vary_value a partir do label (ex: "e1_l1d_size_32kB")
        exp_id     = None
        vary_value = None

        if label in summary_index:
            meta       = summary_index[label]
            exp_id     = meta["exp"]
            vary_value = meta["vary_value"]
        else:
            # Fallback: tenta inferir do nome do diretório
            for eid in EXP_CONFIG:
                if label.startswith(eid + "_"):
                    exp_id = eid
                    # Último token após o último underscore
                    vary_value = label.split("_")[-1]
                    break

        if exp_id is None:
            print(f"  [aviso] Não foi possível identificar experimento para '{label}' — ignorando.")
            continue

        raw     = parse_stats_file(str(stats_file))
        metrics = extract_metrics(raw)

        if not metrics:
            size = os.path.getsize(str(stats_file)) if stats_file.exists() else 0
            if size == 0:
                print(f"  [aviso] '{stats_file}' está VAZIO — simulação provavelmente falhou.")
                print(f"          Verifique o arquivo m5out/simout nesse diretório.")
            else:
                print(f"  [aviso] Nenhuma métrica conhecida encontrada em '{stats_file}'.")
                print(f"          Execute: grep 'ipc\\|MissRate' {stats_file} | head -5")
            continue

        grouped[exp_id].append({
            "label":      label,
            "vary_value": vary_value,
            "metrics":    metrics,
        })

    # Ordena cada grupo pela ordem canônica definida em EXP_CONFIG
    for exp_id, runs in grouped.items():
        order = EXP_CONFIG.get(exp_id, {}).get("x_order", [])
        if order:
            runs.sort(key=lambda r: order.index(r["vary_value"])
                      if r["vary_value"] in order else 999)

    return dict(grouped)


# ---------------------------------------------------------------------------
# GRÁFICOS
# ---------------------------------------------------------------------------

def _bar_chart(ax, x_labels, values, ylabel, title, color, annotate=True):
    """Gráfico de barras simples com anotação de valor."""
    bars = ax.bar(x_labels, values, color=color, width=0.55, zorder=3,
                  edgecolor="white", linewidth=0.8)
    ax.set_title(title, pad=10, fontweight="bold")
    ax.set_ylabel(ylabel)

    if annotate:
        for bar, val in zip(bars, values):
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() * 1.01,
                        f"{val:.3f}", ha="center", va="bottom",
                        fontsize=9, color="#1e293b")
    return bars


def _speedup_line(ax, x_labels, speedups, title):
    """Linha de speedup com marcadores e linha tracejada em y=1."""
    ax.plot(x_labels, speedups, marker="o", linewidth=2,
            color=COLORS[0], markersize=7, zorder=3)
    ax.axhline(1.0, linestyle="--", color="#94a3b8", linewidth=1.2, label="baseline")
    ax.set_title(title, pad=10, fontweight="bold")
    ax.set_ylabel("Speedup (relativo ao baseline)")
    ax.legend(fontsize=9)

    for x, y in zip(x_labels, speedups):
        ax.text(x, y + 0.02, f"{y:.2f}x",
                ha="center", va="bottom", fontsize=9, color="#1e293b")


def plot_experiment(exp_id: str, runs: list, plots_dir: str, show: bool):
    """
    Gera um painel de subgráficos para um experimento.
    Métricas plotadas: IPC, Miss Rate L1-D, Miss Rate L2, MPKI, Latência, Speedup (IPC).
    """
    cfg        = EXP_CONFIG[exp_id]
    x_labels   = [r["vary_value"] for r in runs]
    exp_name   = cfg["name"]
    x_label    = cfg["x_label"]

    def get(key):
        return [r["metrics"].get(key, float("nan")) for r in runs]

    ipc          = get("ipc")
    l1d_mr       = get("l1d_miss_rate")
    l2_mr        = get("l2_miss_rate")
    mpki         = get("mpki")
    latency      = get("l1d_avg_latency")

    # Speedup relativo ao primeiro ponto (baseline)
    base_ipc = ipc[0] if ipc and not np.isnan(ipc[0]) else 1.0
    speedups = [v / base_ipc if not np.isnan(v) else float("nan") for v in ipc]

    # Decide layout: 2 linhas × 3 colunas
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(exp_name, fontsize=15, fontweight="bold", y=1.01)

    metrics_to_plot = [
        (axes[0, 0], ipc,     "IPC",               "IPC",          COLORS[0]),
        (axes[0, 1], l1d_mr,  "Miss Rate L1-D",    "miss rate",    COLORS[1]),
        (axes[0, 2], l2_mr,   "Miss Rate L2",      "miss rate",    COLORS[2]),
        (axes[1, 0], mpki,    "MPKI (L1-D)",       "misses/kInst", COLORS[3]),
        (axes[1, 1], latency, "Latência Média L1-D","ciclos",       COLORS[4]),
    ]

    for ax, values, title, ylabel, color in metrics_to_plot:
        valid = [v for v in values if not np.isnan(v)]
        if not valid:
            ax.text(0.5, 0.5, "Dado não disponível\nno stats.txt",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=10, color="#94a3b8")
            ax.set_title(title, pad=10, fontweight="bold")
            continue
        _bar_chart(ax, x_labels, values, ylabel, title, color)
        ax.set_xlabel(x_label, fontsize=10)

    # Último subplot: speedup (linha)
    _speedup_line(axes[1, 2], x_labels, speedups, "Speedup (IPC relativo)")
    axes[1, 2].set_xlabel(x_label, fontsize=10)

    plt.tight_layout()

    # Salva
    out_path = os.path.join(plots_dir, f"{exp_id}_panel.png")
    plt.savefig(out_path)
    print(f"  Gráfico salvo: {out_path}")

    if show:
        plt.show()

    plt.close(fig)


def plot_summary_ipc(all_data: dict, plots_dir: str, show: bool):
    """
    Gráfico único comparando IPC de todos os experimentos lado a lado.
    Útil para a seção de comparação geral do relatório.
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    x_offset = 0
    tick_positions = []
    tick_labels    = []
    group_centers  = []
    group_labels   = []

    for color_idx, (exp_id, runs) in enumerate(sorted(all_data.items())):
        ipcs   = [r["metrics"].get("ipc", float("nan")) for r in runs]
        labels = [r["vary_value"] for r in runs]
        n      = len(ipcs)

        positions = list(range(x_offset, x_offset + n))
        ax.bar(positions, ipcs,
               color=COLORS[color_idx % len(COLORS)],
               width=0.7, zorder=3, edgecolor="white",
               label=EXP_CONFIG[exp_id]["name"])

        group_centers.append(x_offset + n / 2 - 0.5)
        group_labels.append(EXP_CONFIG[exp_id]["name"])

        tick_positions += positions
        tick_labels    += labels
        x_offset       += n + 1   # espaço entre grupos

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("IPC")
    ax.set_title("Comparação de IPC — Todos os Experimentos", fontweight="bold", pad=12)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.8)

    plt.tight_layout()
    out_path = os.path.join(plots_dir, "summary_ipc.png")
    plt.savefig(out_path)
    print(f"  Gráfico resumo salvo: {out_path}")

    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# RELATÓRIO CSV
# ---------------------------------------------------------------------------

def export_csv(all_data: dict, plots_dir: str):
    """
    Exporta todas as métricas em CSV para uso em planilhas ou LaTeX.
    """
    import csv

    metric_keys = ["ipc", "l1d_miss_rate", "l2_miss_rate",
                   "mpki", "l1d_avg_latency", "sim_ticks"]

    out_path = os.path.join(plots_dir, "all_metrics.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["exp_id", "exp_name", "vary_param", "vary_value"] + metric_keys)
        for exp_id, runs in sorted(all_data.items()):
            cfg = EXP_CONFIG.get(exp_id, {})
            for r in runs:
                row = [
                    exp_id,
                    cfg.get("name", exp_id),
                    cfg.get("vary_param", "?"),
                    r["vary_value"],
                ] + [r["metrics"].get(k, "") for k in metric_keys]
                writer.writerow(row)

    print(f"  CSV exportado: {out_path}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Parse de resultados gem5 e geração de gráficos — AC3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results", default="./results",
                        help="Diretório com subpastas de resultados do gem5")
    parser.add_argument("--outdir",  default="./plots",
                        help="Diretório onde os gráficos serão salvos")
    parser.add_argument("--show",    action="store_true",
                        help="Exibe gráficos na tela (requer display)")
    args = parser.parse_args()

    results_dir = args.results
    plots_dir   = args.outdir

    if not os.path.isdir(results_dir):
        print(f"Erro: diretório de resultados não encontrado: '{results_dir}'")
        sys.exit(1)

    Path(plots_dir).mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  gem5 Result Parser & Plotter")
    print("=" * 60)
    print(f"\n  Lendo resultados de: {results_dir}")

    all_data = load_all_results(results_dir)

    if not all_data:
        print("\n  Nenhum resultado encontrado.")
        print("  Verifique se as simulações foram executadas e se os")
        print("  diretórios seguem o padrão  e1_*/stats.txt")
        sys.exit(1)

    print(f"\n  Experimentos encontrados: {sorted(all_data.keys())}")

    for exp_id, runs in sorted(all_data.items()):
        print(f"\n  {'─'*50}")
        print(f"  {EXP_CONFIG.get(exp_id, {}).get('name', exp_id)}  ({len(runs)} pontos)")
        for r in runs:
            m = r["metrics"]
            ipc    = m.get("ipc",           float("nan"))
            l1dmr  = m.get("l1d_miss_rate", float("nan"))
            mpki   = m.get("mpki",          float("nan"))
            print(f"    {r['vary_value']:>20s}  IPC={ipc:.4f}  "
                  f"L1D-MR={l1dmr:.4f}  MPKI={mpki:.2f}")

        plot_experiment(exp_id, runs, plots_dir, args.show)

    print(f"\n  {'─'*50}")
    plot_summary_ipc(all_data, plots_dir, args.show)
    export_csv(all_data, plots_dir)

    print(f"\n{'='*60}")
    print(f"  Pronto! Gráficos em: {plots_dir}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
