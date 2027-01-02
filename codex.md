# Contexto do projeto

## Objetivo

Projeto de estudo de ciência de dados para preparar e analisar o conjunto de
dados de custos de seguro médico individual, seguido de experimentos de
regressão para estimar `custo_seguro`.

## Estrutura verificada

- `data/raw/insurance.csv`: conjunto de dados bruto.
- `data/processed/insurance_processed.csv`: dados tratados e traduzidos para
  português.
- `data/pickle/features/features.pkl`: conjunto completo de features
  serializado.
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
3. O conjunto completo de features e o target são salvos em `data/pickle/`
   com `pickle`.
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

Na função `make_regression_comparative_report_md`, a validação cruzada usa um
pré-processador que separa colunas numéricas e categóricas. Colunas numéricas
recebem imputação pela média e, quando solicitado, escalonamento. Colunas
categóricas recebem imputação pela moda e codificação one-hot, com tratamento
para categorias desconhecidas. Essa etapa é necessária porque as features do
projeto incluem textos como `genero`, `fumante` e `regiao`.

## Histórico

### 2027-01-01

- Documentado o fluxo de preparação, análise e regressão.
- Registrada a causa do problema de persistência da feature `filhos`.

### 2027-01-02

- Corrigido o pré-processamento usado pelo ranking de modelos de regressão
  para aceitar features numéricas e categóricas na validação cruzada.
- Validada a função com o CSV processado e `LinearRegression`, usando três
  folds, sem o erro de conversão de `feminino` para número.
- Confirmado que `preprocessed.ipynb` exporta somente `features.pkl` e
  `target.pkl`, sem arquivos pickle individuais por coluna.
