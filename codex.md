# Contexto do projeto

## Objetivo

Projeto de estudo de ciência de dados para preparar e analisar o conjunto de
dados de custos de seguro médico individual, seguido de experimentos de
regressão para estimar `custo_seguro`.

## Estrutura verificada

- `data/raw/insurance.csv`: conjunto de dados bruto.
- `data/processed/insurance_processed.csv`: dados tratados e traduzidos para
  português.
- `data/pickle/features/`: variáveis independentes serializadas e o conjunto
  completo de features.
- `data/pickle/target/target.pkl`: variável alvo serializada.
- `notebooks/preprocessed.ipynb`: preparação dos dados e geração dos arquivos
  processados e pickle.
- `notebooks/eda.ipynb`: análise exploratória.
- `notebooks/regressao.ipynb`: experimentos e visualizações de regressão.
- `src/functions.py`: funções auxiliares para visualizações e relatórios de
  avaliação de modelos.
- `charts/` e `figures/`: gráficos gerados pelos notebooks.
- `requirements.txt`: dependências Python fixadas por versão.

## Fluxo de dados

1. O notebook `preprocessed.ipynb` lê ou obtém o dataset bruto.
2. As colunas são traduzidas para português e o resultado é salvo em
   `data/processed/insurance_processed.csv`.
3. As features individuais, o conjunto de features e o target são salvos em
   `data/pickle/` com `pickle`.
4. Os notebooks de EDA e regressão usam os dados preparados para análise e
   modelagem.

## Dependências e ambiente

O projeto usa Python 3.12.10 no kernel registrado no notebook. As dependências
estão declaradas em `requirements.txt` e incluem pandas, numpy, scikit-learn,
plotly, xgboost, lightgbm, catboost, statsmodels, kagglehub e bibliotecas de
apoio.

## Validação e execução

Não há suíte de testes automatizados identificada. A validação disponível é a
execução dos notebooks e a inspeção dos arquivos gerados. Os notebooks devem
ser executados em ordem começando por `preprocessed.ipynb`.

## Limitação conhecida

Na célula que salva as features individuais de `preprocessed.ipynb`, a chave
está escrita como `'filhos:'`, embora a coluna seja `filhos`. O código usa essa
chave para montar `f'{c}.pkl'`. No Windows, o `:` é interpretado como parte de
um fluxo alternativo do arquivo, por isso a execução atual deixa um arquivo
`data/pickle/features/filhos` vazio e não atualiza o esperado `filhos.pkl`.
O nome correto da chave é `'filhos'`.

## Histórico

### 2027-01-01

- Documentado o fluxo de preparação, análise e regressão.
- Registrada a causa do problema de persistência da feature `filhos`.
