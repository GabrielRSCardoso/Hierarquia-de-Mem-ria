"""
run_experiments.py
==================
Script de automação de experimentos para o gem5 (SE mode).
Trabalho de Arquitetura de Computadores 3.

Estrutura de experimentos (variação controlada — um parâmetro por vez):
  E1 — Tamanho de cache L1 (baseline: assoc=4, sem prefetch, 1 núcleo)
  E2 — Associatividade      (baseline: l1_size=32kB, sem prefetch, 1 núcleo)
  E3 — Prefetchers          (baseline: l1_size=32kB, assoc=4, 1 núcleo)
  E4 — Número de núcleos    (baseline: l1_size=32kB, assoc=4, sem prefetch)

Uso:
  python3 run_experiments.py [opções]

  --gem5       caminho para o binário gem5    (padrão: ~/gem5/build/X86/gem5.opt)
  --script     caminho para o config script   (padrão: ~/gem5/configs/example/se.py)
  --benchdir   diretório com os benchmarks    (padrão: ./benchmarks)
  --outdir     diretório de saída             (padrão: ./results)
  --exp        experimento(s) a rodar: e1 e2 e3 e4 all  (padrão: all)
  --dry-run    imprime comandos sem executar

Dependências: Python 3.7+, gem5 compilado para X86.
"""

import argparse
import os
import subprocess
import sys
import json
import time
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# BASELINE — valores fixos quando um parâmetro NÃO está sendo variado
# ---------------------------------------------------------------------------
BASELINE = {
    "l1d_size":    "32kB",
    "l1i_size":    "32kB",
    "l2_size":     "256kB",
    "l1d_assoc":   4,
    "l1i_assoc":   4,
    "l2_assoc":    8,
    "cacheline":   64,          # bytes
    "prefetcher":  "NULL",      # sem prefetcher
    "num_cpus":    1,
    "cpu_type":    "O3CPU",
    "mem_size":    "512MB",
}

# ---------------------------------------------------------------------------
# DEFINIÇÃO DOS EXPERIMENTOS
# ---------------------------------------------------------------------------
# Cada experimento é uma lista de dicts com os parâmetros que VARIAM.
# Os demais parâmetros são completados a partir de BASELINE.

EXPERIMENTS = {

    # E1: Variação do tamanho da cache L1 (data + inst, simétricas)
    "e1": {
        "name":        "Tamanho de Cache L1",
        "benchmark":   "b1_sequential",   # localidade espacial — mais sensível ao tamanho
        "vary_param":  "l1d_size",
        "configs": [
            {"l1d_size": "8kB",  "l1i_size": "8kB"},
            {"l1d_size": "16kB", "l1i_size": "16kB"},
            {"l1d_size": "32kB", "l1i_size": "32kB"},   # ← baseline
            {"l1d_size": "64kB", "l1i_size": "64kB"},
            {"l1d_size": "128kB","l1i_size": "128kB"},
        ],
    },

    # E2: Variação da associatividade da L1
    "e2": {
        "name":        "Associatividade L1",
        "benchmark":   "b3_strided",      # acesso strided amplifica conflitos
        "vary_param":  "l1d_assoc",
        "configs": [
            {"l1d_assoc": 1,  "l1i_assoc": 1},   # direct-mapped
            {"l1d_assoc": 2,  "l1i_assoc": 2},
            {"l1d_assoc": 4,  "l1i_assoc": 4},   # ← baseline
            {"l1d_assoc": 8,  "l1i_assoc": 8},
            {"l1d_assoc": 16, "l1i_assoc": 16},
        ],
    },

    # E3: Variação do prefetcher
    "e3": {
        "name":        "Prefetchers",
        "benchmark":   "b1_sequential",   # acesso sequencial maximiza diferença entre prefetchers
        "vary_param":  "prefetcher",
        "configs": [
            {"prefetcher": "NULL"},                             # sem prefetch   ← baseline
            {"prefetcher": "StridePrefetcher"},                 # stride clássico
            {"prefetcher": "TaggedPrefetcher"},                 # tagged/next-line
            {"prefetcher": "BOPPrefetcher"},                    # best-offset
            {"prefetcher": "SignaturePathPrefetcher"},          # SPP
        ],
    },

    # E4: Variação do tamanho de linha de cache (cacheline size)
    # Linhas menores → mais entradas na cache, mais overhead de controle
    # Linhas maiores → melhor prefetch espacial implícito, mas mais desperdício em acessos aleatórios
    # b1_sequential: acesso sequencial explora bem linhas grandes (localidade espacial alta)
    # b3_strided: acesso strided pode desperdiçar linhas grandes (comparar é interessante)
    "e4": {
        "name":        "Tamanho de Linha de Cache",
        "benchmark":   "b1_sequential",
        "vary_param":  "cacheline",
        "configs": [
            {"cacheline": 64},    # ← baseline (padrão x86 moderno, mínimo suportado)
            {"cacheline": 128},   # linhas maiores — melhor spatial prefetch implícito
            {"cacheline": 256},   # muito grande — bom p/ sequencial, ruim p/ strided
            {"cacheline": 512},   # extremo — útil para ver ponto de saturação
        ],
    },
}

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def merge(baseline: dict, overrides: dict) -> dict:
    """Retorna baseline com overrides aplicados (não modifica o original)."""
    cfg = baseline.copy()
    cfg.update(overrides)
    return cfg


def build_gem5_cmd(gem5_bin: str, se_script: str, binary: str,
                   cfg: dict, out_dir: str) -> list:
    """
    Monta a lista de argumentos para invocar o gem5 em SE mode.

    Referência de flags do se.py:
      --cpu-type         modelo de CPU
      --num-cpus         número de núcleos
      --caches           habilita L1 I+D
      --l2cache          habilita L2
      --l1d_size         tamanho L1-data
      --l1i_size         tamanho L1-inst
      --l2_size          tamanho L2
      --l1d_assoc        associatividade L1-data
      --l1i_assoc        associatividade L1-inst
      --l2_assoc         associatividade L2
      --cacheline_size   tamanho da linha de cache
      --mem-size         tamanho da memória principal
      -c                 binário a executar
      -o                 argumentos do binário
    """
    num_cpus   = cfg["num_cpus"]
    bench_args = ""   # sem argumentos para os benchmarks atuais

    cmd = [
        gem5_bin,
        "--outdir", out_dir,
        se_script,
        "--cpu-type",      cfg["cpu_type"],
        "--num-cpus",      str(num_cpus),
        "--caches",
        "--l2cache",
        "--l1d_size",      cfg["l1d_size"],
        "--l1i_size",      cfg["l1i_size"],
        "--l2_size",       cfg["l2_size"],
        "--l1d_assoc",     str(cfg["l1d_assoc"]),
        "--l1i_assoc",     str(cfg["l1i_assoc"]),
        "--l2_assoc",      str(cfg["l2_assoc"]),
        "--cacheline_size",str(cfg["cacheline"]),
        "--mem-size",      cfg["mem_size"],
        "-c",              binary,
    ]

    if bench_args:
        cmd += ["-o", bench_args]

    # Prefetcher: apenas adiciona a flag se não for NULL
    if cfg["prefetcher"] != "NULL":
        cmd += ["--l1d-hwp-type", cfg["prefetcher"]]

    return cmd


def run_cmd(cmd: list, dry_run: bool) -> tuple:
    """Executa o comando e retorna (returncode, elapsed_seconds)."""
    print("\n$ " + " ".join(cmd))
    if dry_run:
        print("  [dry-run — não executado]")
        return 0, 0.0

    t0 = time.time()
    result = subprocess.run(cmd, capture_output=False)
    elapsed = time.time() - t0
    return result.returncode, elapsed


def label_for(exp_id: str, cfg: dict, vary_param: str) -> str:
    """Gera um label legível para o diretório de saída."""
    val = cfg.get(vary_param, "?")
    return f"{exp_id}_{vary_param}_{val}"


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Automação de experimentos gem5 — AC3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--gem5",     default=os.path.expanduser("~/gem5/build/X86/gem5.opt"))
    parser.add_argument("--script",   default=os.path.expanduser("~/gem5/configs/deprecated/example/se.py"))
    parser.add_argument("--benchdir", default="./benchmarks")
    parser.add_argument("--outdir",   default="./results")
    parser.add_argument("--exp",      default="all",
                        help="Experimentos a rodar: e1 e2 e3 e4 all (separados por espaço)")
    parser.add_argument("--dry-run",  action="store_true",
                        help="Imprime comandos sem executar")
    args = parser.parse_args()

    # Seleciona experimentos
    exp_keys = list(EXPERIMENTS.keys()) if args.exp == "all" \
               else [k.strip().lower() for k in args.exp.split()]

    invalid = [k for k in exp_keys if k not in EXPERIMENTS]
    if invalid:
        print(f"Erro: experimentos desconhecidos: {invalid}")
        sys.exit(1)

    # Verifica existência do gem5 e do se.py
    if not args.dry_run:
        for path, label in [(args.gem5, "gem5 binary"), (args.script, "se.py")]:
            if not os.path.exists(path):
                print(f"Erro: {label} não encontrado em '{path}'")
                print("  Use --gem5 e --script para especificar os caminhos corretos.")
                sys.exit(1)

    # Cria diretório de resultados
    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    summary = []   # registro de todas as execuções

    print("=" * 70)
    print(f"  gem5 Experiment Runner — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 70)

    for exp_id in exp_keys:
        exp       = EXPERIMENTS[exp_id]
        bench     = exp["benchmark"]
        vary_p    = exp["vary_param"]
        binary    = os.path.join(args.benchdir, bench)

        print(f"\n{'─'*70}")
        print(f"  Experimento {exp_id.upper()}: {exp['name']}")
        print(f"  Benchmark : {bench}")
        print(f"  Parâmetro variado: {vary_p}")
        print(f"{'─'*70}")

        if not args.dry_run and not os.path.exists(binary):
            print(f"  ⚠ Binário '{binary}' não encontrado — pulando {exp_id}.")
            print(f"    Compile com: gcc -O0 -pthread -o {binary} {bench}.c")
            continue

        for i, overrides in enumerate(exp["configs"]):
            cfg     = merge(BASELINE, overrides)
            lbl     = label_for(exp_id, cfg, vary_p)
            out_dir = os.path.join(args.outdir, lbl)
            Path(out_dir).mkdir(parents=True, exist_ok=True)

            print(f"\n  [{i+1}/{len(exp['configs'])}] {lbl}")

            cmd = build_gem5_cmd(
                gem5_bin  = args.gem5,
                se_script = args.script,
                binary    = binary,
                cfg       = cfg,
                out_dir   = out_dir,
            )

            rc, elapsed = run_cmd(cmd, args.dry_run)

            entry = {
                "exp":        exp_id,
                "label":      lbl,
                "vary_param": vary_p,
                "vary_value": str(cfg.get(vary_p, "?")),
                "config":     cfg,
                "out_dir":    out_dir,
                "returncode": rc,
                "elapsed_s":  round(elapsed, 1),
            }
            summary.append(entry)

            status = "✓" if rc == 0 else f"✗ (rc={rc})"
            print(f"  {status}  tempo: {elapsed:.1f}s  →  {out_dir}")

    # Salva resumo em JSON para facilitar parsing na análise
    summary_path = os.path.join(args.outdir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*70}")
    total   = len(summary)
    success = sum(1 for e in summary if e["returncode"] == 0)
    print(f"  Concluído: {success}/{total} simulações com sucesso.")
    print(f"  Resumo salvo em: {summary_path}")
    print(f"{'='*70}\n")

    # Dicas de análise
    print("Próximos passos:")
    print("  1. Extraia métricas dos stats.txt com parse_results.py (veja README)")
    print("  2. Métricas principais no gem5:")
    print("     • system.cpu.dcache.overall_miss_rate::total  → miss rate L1-D")
    print("     • system.cpu.ipc                              → IPC")
    print("     • system.cpu.dcache.overall_mshr_miss_latency → latência média")
    print("     • system.l2.overall_miss_rate::total          → miss rate L2")
    print("  3. Gere gráficos com matplotlib agrupando por experimento.")


if __name__ == "__main__":
    main()
