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
- `notebooks/regression.ipynb`: experimentos e visualizações de regressão.
- `src/functions.py`: funções auxiliares para visualizações e o ranking de
  avaliação dos modelos de regressão.
- `charts/` e `figures/`: gráficos gerados pelos notebooks.
- `docs/md/justificativa_modelo_vencedor.md`: justificativa documentada para a
  seleção do LightGBM.
- `requirements.txt`: dependências Python usadas pelo projeto, fixadas por
  versão.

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

Na função `make_regression_comparative_report_md`, a validação cruzada reutiliza
pipelines que já possuem pré-processamento e mantém o DataFrame original para
modelos com suporte nativo a variáveis categóricas, como CatBoost, LightGBM e
XGBoost. Para estimadores simples, a função cria um pré-processador que imputa
colunas numéricas pela média, imputa categóricas pela moda e aplica one-hot
encoding. Essa distinção evita duplicar o `ColumnTransformer` dos modelos do
notebook e preserva as colunas `genero`, `fumante` e `regiao`. Se as features
forem passadas como array, a função tenta reconstruir um DataFrame usando os
nomes e os grupos de colunas do `ColumnTransformer` existente.

Como `CatBoostRegressor` pode rejeitar o `clone()` do scikit-learn por alterar
internamente `cat_features`, a validação cruzada possui um fallback que cria
uma cópia independente do estimador para cada fold.

Durante o ranking, colunas textuais são convertidas para `category` somente
para as validações de XGBoost e LightGBM. Isso mantém `features_cv` original
para os demais modelos e atende ao requisito de dtype desses dois estimadores.

O notebook `notebooks/regression.ipynb` mantém resultados de validação cruzada
separados por modelo, evita alterar `x_train` e `x_test` ao preparar o
LightGBM e salva o artefato `data/pickle/predictions/modelo_vencedor.pkl` com
o modelo LightGBM e as categorias necessárias para reconstruir o
pré-processamento categórico.

O dataset original utilizado pelo projeto está disponível no
[Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance/data). A
justificativa completa da escolha do modelo vencedor está em
`docs/md/justificativa_modelo_vencedor.md`.

O módulo `src/functions.py` mantém apenas o ranking de regressão e seus
helpers internos utilizados pelo notebook atual. As funções antigas de
classificação e matriz de confusão foram removidas por não terem referências
no projeto.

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
- Ajustado o ranking para reutilizar pipelines e suporte categórico nativo,
  sem aplicar um pré-processador externo duas vezes.
- Adicionado suporte ao caso em que `features_cv` chega como array, validado
  com as features do projeto convertidas por `to_numpy()`.
- Adicionado fallback de validação cruzada para CatBoost, validado com três
  folds e features categóricas do projeto.
- Corrigida a validação de XGBoost e LightGBM para converter categóricas
  textuais durante os folds, validada com ambos os estimadores.
- Padronizado o notebook de regressão, preenchida a validação cruzada do modelo
  polinomial e corrigido o salvamento do modelo vencedor com metadados de
  categorias.
- Documentada a escolha do LightGBM como modelo vencedor e adicionada a fonte
  original do dataset no README.
- Reduzido o `requirements.txt` às dependências efetivamente usadas e removidas
  funções sem referências em `src/functions.py`.
