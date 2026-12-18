"""Teste A/B simulado e rotulado: frequentista, bayesiano, peeking e bandit.

Verdade conhecida: conversão A = 10%, B = 11%. O estudo compara leituras
sobre o mesmo experimento e mede o custo de espiar e parar cedo.
"""
import numpy as np
from scipy import stats

P_A, P_B = 0.10, 0.11


def tamanho_amostra(p_a=P_A, mde=0.01, alfa=0.05, poder=0.80):
    """n por grupo, aproximação normal para duas proporções."""
    p_b = p_a + mde
    z_a = stats.norm.ppf(1 - alfa / 2)
    z_b = stats.norm.ppf(poder)
    p_bar = (p_a + p_b) / 2
    n = ((z_a * np.sqrt(2 * p_bar * (1 - p_bar))
          + z_b * np.sqrt(p_a * (1 - p_a) + p_b * (1 - p_b))) / mde) ** 2
    return int(np.ceil(n))


def simular_experimento(n_por_grupo, seed=42, p_a=P_A, p_b=P_B):
    rng = np.random.default_rng(seed)
    return int(rng.binomial(n_por_grupo, p_a)), int(rng.binomial(n_por_grupo, p_b))


def leitura_frequentista(conv_a, conv_b, n):
    p_a, p_b = conv_a / n, conv_b / n
    p_pool = (conv_a + conv_b) / (2 * n)
    se = np.sqrt(p_pool * (1 - p_pool) * 2 / n)
    z = (p_b - p_a) / se
    return {"taxa_a": p_a, "taxa_b": p_b, "diferenca_pp": (p_b - p_a) * 100,
            "z": float(z), "p_valor": float(2 * (1 - stats.norm.cdf(abs(z)))),
            "ic95_diferenca_pp": [float((p_b - p_a - 1.96 * se) * 100),
                                  float((p_b - p_a + 1.96 * se) * 100)]}


def leitura_bayesiana(conv_a, conv_b, n, seed=42, amostras=200_000):
    rng = np.random.default_rng(seed)
    post_a = rng.beta(1 + conv_a, 1 + n - conv_a, amostras)
    post_b = rng.beta(1 + conv_b, 1 + n - conv_b, amostras)
    return {"prob_b_melhor": float((post_b > post_a).mean()),
            "perda_esperada_escolher_b_pp": float(np.maximum(post_a - post_b, 0).mean() * 100),
            "diferenca_media_pp": float((post_b - post_a).mean() * 100)}


def peeking(n_experimentos=2000, n_max=5000, olhadas=20, seed=42):
    """Sob H0 (A=B), parar no primeiro p<0,05 infla o falso positivo."""
    rng = np.random.default_rng(seed)
    pontos = np.linspace(n_max / olhadas, n_max, olhadas).astype(int)
    falsos = 0
    for _ in range(n_experimentos):
        a = np.cumsum(rng.binomial(np.diff(np.r_[0, pontos]), P_A))
        b = np.cumsum(rng.binomial(np.diff(np.r_[0, pontos]), P_A))
        for conv_a, conv_b, n in zip(a, b, pontos):
            if leitura_frequentista(conv_a, conv_b, n)["p_valor"] < 0.05:
                falsos += 1
                break
    return {"taxa_falso_positivo_espiando": falsos / n_experimentos,
            "olhadas": olhadas, "n_experimentos": n_experimentos}


def bandit_thompson(horizonte=20000, seed=42):
    """Thompson sampling contra alocação fixa 50/50, mesmo horizonte."""
    rng = np.random.default_rng(seed)
    alfa = np.ones(2); beta = np.ones(2); recompensa = 0; escolhas_b = 0
    for _ in range(horizonte):
        braco = int(np.argmax(rng.beta(alfa, beta)))
        sucesso = int(rng.random() < [P_A, P_B][braco])
        alfa[braco] += sucesso; beta[braco] += 1 - sucesso
        recompensa += sucesso; escolhas_b += braco
    fixo = rng.binomial(horizonte // 2, P_A) + rng.binomial(horizonte // 2, P_B)
    oraculo = horizonte * P_B
    return {"conversoes_bandit": int(recompensa), "conversoes_fixo_50_50": int(fixo),
            "conversoes_esperadas_oraculo": oraculo,
            "parcela_trafego_b_bandit": escolhas_b / horizonte}
