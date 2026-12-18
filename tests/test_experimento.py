import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experimento import (bandit_thompson, leitura_bayesiana,  # noqa: E402
                         leitura_frequentista, peeking, tamanho_amostra)


def test_tamanho_amostra_cresce_com_mde_menor():
    assert tamanho_amostra(mde=0.005) > tamanho_amostra(mde=0.01) > tamanho_amostra(mde=0.02)


def test_leituras_coerentes():
    freq = leitura_frequentista(1000, 1150, 10000)
    bayes = leitura_bayesiana(1000, 1150, 10000)
    assert freq["diferenca_pp"] > 0 and freq["p_valor"] < 0.01
    assert bayes["prob_b_melhor"] > 0.99


def test_peeking_infla_falso_positivo():
    resultado = peeking(n_experimentos=400, olhadas=20)
    assert resultado["taxa_falso_positivo_espiando"] > 0.10  # muito acima dos 5% nominais


def test_bandit_aloca_mais_no_melhor_braco():
    resultado = bandit_thompson(horizonte=20000)
    assert resultado["parcela_trafego_b_bandit"] > 0.55
