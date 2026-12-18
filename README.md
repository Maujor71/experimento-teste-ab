# Teste A/B: frequentista, bayesiano, bandit — e o custo de espiar

[![CI](https://github.com/Maujor71/experimento-teste-ab/actions/workflows/ci.yml/badge.svg)](https://github.com/Maujor71/experimento-teste-ab/actions/workflows/ci.yml)

**Experimento simulado e rotulado como simulado**, com verdade conhecida: A converte 10%, B converte 11%. O mesmo experimento é lido de três formas, e o erro mais comum da prática — espiar o p-valor e parar cedo — é medido em simulação.

![Posteriores e bandit](reports/figura_resumo.png)

## Resultado

Planejamento para detectar 1 ponto percentual com 80% de poder: **14.751 usuários por grupo**. Na realização simulada, A converteu 10,08% e B 10,54% (diferença de 0,46 pp):

- **Frequentista:** p = 0,193, IC95 da diferença de −0,23 a +1,16 pp. Não rejeita diferença zero — e também não prova que B não ajuda; o intervalo contém o efeito verdadeiro.
- **Bayesiano:** P(B melhor) = 90,3%, perda esperada de escolher B de apenas 0,016 pp. Para decidir com custo baixo de troca, isso pode bastar; para afirmar efeito, não.
- **Espiar custa caro:** sob hipótese nula verdadeira, 20 olhadas parando no primeiro p < 0,05 elevam o falso positivo de 5% nominais para **23,6%**.
- **Bandit:** Thompson sampling alocou 67% do tráfego em B e converteu 2.234 contra 2.173 do fixo 50/50 no mesmo horizonte de 20 mil visitas. Ganha recompensa, perde inferência limpa: bandit otimiza, teste fixo estima.

As três leituras respondem perguntas diferentes. O erro não é escolher uma; é escolher depois de ver o resultado, ou parar quando o número agrada.

## Por que simulação, e não o material original

A pasta TESTE A B do curso contém 87 itens, todos material de aula de terceiros, sem dado nem notebook autoral com licença comprovada. Os documentos de estudo do autor na pasta compartilhada — síntese sobre teste bayesiano/MAB e prompt de sistema de análise — foram consultados como fonte de contexto, mas são material de estudo, não dado nem resultado, e não são republicados aqui. O método é reconstruído com verdade conhecida, no mesmo padrão dos estudos de elasticidade e SHAP.

## Como reproduzir

```bash
pip install -r requirements.txt
python scripts/reproduzir_analise.py
```

Testes:

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

## Estrutura

```text
notebooks/01-teste-ab.ipynb   narrativa
src/experimento.py            planejamento, leituras, peeking, bandit
scripts/reproduzir_analise.py um comando regenera tudo
reports/                      leituras, figura e resumo em JSON
tests/                        amostra, coerência, peeking, alocação
```

## Limites

Conversão Bernoulli sem sazonalidade, efeito novidade, interferência entre usuários ou custo de implementação. Em produção: métrica primária e guardrails pré-registrados, horizonte fixo ou regra sequencial válida declarados antes do início, segmentação prévia e decisão por perda esperada e custo — não por p-valor sozinho. Bandit exige ainda monitoramento de deriva e critério de parada próprio.

## Licença

Código e texto: licença MIT (ver `LICENSE`). Dado simulado neste repositório, gerado por semente fixa — nenhum dado de origem é redistribuído.
