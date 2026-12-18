"""Um comando reproduz o experimento simulado e todas as leituras.

Uso:  python scripts/reproduzir_analise.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from experimento import (P_A, P_B, bandit_thompson, leitura_bayesiana,  # noqa: E402
                         leitura_frequentista, peeking, simular_experimento,
                         tamanho_amostra)


def main():
    reports = ROOT / "reports"; reports.mkdir(exist_ok=True)
    n = tamanho_amostra()
    conv_a, conv_b = simular_experimento(n)
    freq = leitura_frequentista(conv_a, conv_b, n)
    bayes = leitura_bayesiana(conv_a, conv_b, n)
    espia = peeking()
    bandit = bandit_thompson()

    resumo = {"simulado": True, "verdade": {"p_a": P_A, "p_b": P_B},
              "n_por_grupo_planejado": n,
              "conversoes": {"a": conv_a, "b": conv_b},
              "frequentista": freq, "bayesiano": bayes,
              "peeking_sob_h0": espia, "bandit": bandit}
    (reports / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([{"metodo": "frequentista", **freq},
                  {"metodo": "bayesiano", **bayes}]).to_csv(reports / "leituras.csv", index=False)

    rng = np.random.default_rng(42)
    post_a = rng.beta(1 + conv_a, 1 + n - conv_a, 50_000)
    post_b = rng.beta(1 + conv_b, 1 + n - conv_b, 50_000)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(post_a * 100, bins=60, alpha=0.6, label="A")
    axes[0].hist(post_b * 100, bins=60, alpha=0.6, label="B")
    axes[0].axvline(P_A * 100, color="black", linestyle="--", linewidth=0.8)
    axes[0].axvline(P_B * 100, color="crimson", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("Conversão (%)"); axes[0].set_ylabel("Amostras da posterior")
    axes[0].set_title("Posteriores bayesianas (linhas: verdade)"); axes[0].legend()
    rotulos = ["Fixo 50/50", "Bandit", "Oráculo"]
    valores = [bandit["conversoes_fixo_50_50"], bandit["conversoes_bandit"],
               bandit["conversoes_esperadas_oraculo"]]
    axes[1].bar(rotulos, valores, color=["#969696", "#2c7fb8", "#31a354"])
    axes[1].set_ylabel("Conversões em 20 mil visitas")
    axes[1].set_title("Bandit aprende e aloca; fixo só mede")
    fig.tight_layout(); fig.savefig(reports / "figura_resumo.png", dpi=150); plt.close(fig)

    print(json.dumps(resumo, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
