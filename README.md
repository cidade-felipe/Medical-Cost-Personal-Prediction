# Medical Cost Personal Prediction

Projeto de estudo de ciência de dados para preparar, explorar e modelar custos de seguro médico individual.

## Visão geral

O projeto parte do dataset de seguros médicos e organiza um fluxo de pré-processamento, análise exploratória e regressão. O notebook de preparação traduz as colunas para português, gera um CSV processado e serializa as features e o target em arquivos pickle para uso posterior.

## Componentes

- `notebooks/preprocessed.ipynb`: preparação dos dados e geração dos artefatos.
- `notebooks/eda.ipynb`: análise exploratória dos dados.
- `notebooks/regression.ipynb`: experimentos de regressão e visualizações.
- `src/functions.py`: funções auxiliares para gráficos e relatórios de
  avaliação.
- `data/raw/insurance.csv`: dataset bruto versionado no projeto.
- `data/processed/insurance_processed.csv`: dataset após o pré-processamento.
- `data/pickle/features/features.pkl`: conjunto de features serializado.
- `data/pickle/target/target.pkl`: target serializado.
- `charts/` e `figures/`: gráficos produzidos durante as análises.
- `requirements.txt`: dependências Python do projeto.

## Dados

O conjunto processado contém as colunas `idade`, `genero`, `imc`, `filhos`, `fumante`, `regiao` e `custo_seguro`. A coluna `custo_seguro` é o target das análises de regressão.

O dataset original está disponível no [Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance/data).

## Modelo vencedor

O LightGBM foi selecionado por apresentar o menor RMSE médio na validação cruzada, além do maior R² médio entre os modelos avaliados. A justificativa completa, incluindo a comparação com XGBoost, Random Forest, CatBoost, árvore de decisão e regressão polinomial, está em [docs/md/justificativa_modelo_vencedor.md](docs/md/justificativa_modelo_vencedor.md).

## Requisitos

- Python 3.12.10, conforme o kernel registrado nos notebooks.
- Dependências listadas em `requirements.txt`.
- Um ambiente capaz de abrir e executar notebooks Jupyter.

Para instalar as dependências em um ambiente virtual:

```bash
python -m venv venv
```

Ative o ambiente conforme o seu sistema operacional e instale:

```bash
python -m pip install -r requirements.txt
```

## Ordem de uso

1. Execute `notebooks/preprocessed.ipynb` para preparar os dados.
2. Execute `notebooks/eda.ipynb` para consultar a análise exploratória.
3. Execute `notebooks/regression.ipynb` para os experimentos de regressão.

O notebook de preparação usa caminhos relativos à raiz do projeto e cria os
diretórios de dados, gráficos e pickle quando necessário.

## Estrutura

```text
Medical-Cost-Personal-Prediction/
├── charts/
├── data/
│   ├── pickle/
│   ├── processed/
│   └── raw/
├── figures/
├── docs/
│   └── md/
├── notebooks/
├── src/
├── LICENSE
├── README.md
├── codex.md
└── requirements.txt
```

## Licença

Este projeto está distribuído sob a licença disponível em [LICENSE](LICENSE).
