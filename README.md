# Medical Cost Personal Prediction

Projeto de estudo de ciência de dados para preparar, explorar e modelar custos
de seguro médico individual.

## Visão geral

O projeto parte do dataset de seguros médicos e organiza um fluxo de
pré-processamento, análise exploratória e regressão. O notebook de preparação
traduz as colunas para português, gera um CSV processado e serializa as
features e o target em arquivos pickle para uso posterior.

## Componentes

- `notebooks/preprocessed.ipynb`: preparação dos dados e geração dos artefatos.
- `notebooks/eda.ipynb`: análise exploratória dos dados.
- `notebooks/regressao.ipynb`: experimentos de regressão e visualizações.
- `src/functions.py`: funções auxiliares para gráficos e relatórios de
  avaliação.
- `data/raw/insurance.csv`: dataset bruto versionado no projeto.
- `data/processed/insurance_processed.csv`: dataset após o pré-processamento.
- `data/pickle/`: features e target serializados com `pickle`.
- `charts/` e `figures/`: gráficos produzidos durante as análises.
- `requirements.txt`: dependências Python do projeto.

## Dados

O conjunto processado contém as colunas `idade`, `genero`, `imc`, `filhos`,
`fumante`, `regiao` e `custo_seguro`. A coluna `custo_seguro` é o target das
análises de regressão.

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
3. Execute `notebooks/regressao.ipynb` para os experimentos de regressão.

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
├── notebooks/
├── src/
├── LICENSE
├── README.md
├── codex.md
└── requirements.txt
```

## Limitação conhecida

Há um erro de digitação na célula que salva as features individuais de
`notebooks/preprocessed.ipynb`: a chave está como `filhos:` em vez de `filhos`.
Como o nome da chave é usado para formar o caminho do arquivo, no Windows a
execução deixa `data/pickle/features/filhos` vazio e não salva corretamente a
feature como `filhos.pkl`. A chave deve ser corrigida para `filhos` antes de
regenerar os pickles.

## Licença

Este projeto está distribuído sob a licença disponível em [LICENSE](LICENSE).
