from copy import deepcopy

import numpy as np
import pandas as pd
import plotly.express as px
from IPython.display import Markdown, display
from sklearn.compose import (
   ColumnTransformer,
   TransformedTargetRegressor,
   make_column_selector,
)
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
   mean_absolute_error,
   mean_squared_error,
   r2_score,
)
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
   OneHotEncoder,
   StandardScaler,
)


def _inferir_colunas_features(resultados, dados):
   """Reconstrói nomes de colunas quando as features chegam como array."""
   dados = pd.DataFrame(dados)
   for resultado in resultados.values():
      estimador = resultado.get("estimador")
      if not isinstance(estimador, Pipeline):
         continue

      for _, etapa in estimador.steps:
         if not isinstance(etapa, ColumnTransformer):
            continue

         colunas_numericas = []
         colunas_categoricas = []
         for _, transformador, colunas_etapa in etapa.transformers:
            if isinstance(colunas_etapa, (list, tuple)):
               nomes = [
                  coluna
                  for coluna in colunas_etapa
                  if isinstance(coluna, str)
               ]
               possui_onehot = isinstance(transformador, OneHotEncoder)
               if isinstance(transformador, Pipeline):
                  possui_onehot = any(
                     isinstance(etapa_pipeline, OneHotEncoder)
                     for _, etapa_pipeline in transformador.steps
                  )
               destino = (
                  colunas_categoricas
                  if possui_onehot
                  else colunas_numericas
               )
               destino.extend(nomes)

         nomes_disponiveis = (
            colunas_numericas + colunas_categoricas
         )
         if len(nomes_disponiveis) != dados.shape[1]:
            continue

         posicoes_numericas = []
         for posicao in dados.columns:
            valores = dados[posicao]
            convertidos = pd.to_numeric(valores, errors="coerce")
            validos = valores.notna()
            posicoes_numericas.append(
               convertidos[validos].notna().all()
            )

         nomes = []
         restantes_numericas = iter(colunas_numericas)
         restantes_categoricas = iter(colunas_categoricas)
         for eh_numerica in posicoes_numericas:
            nomes.append(
               next(
                  restantes_numericas
                  if eh_numerica
                  else restantes_categoricas
               )
            )
         return nomes

   return None


def _selecionar_indices(dados, indices):
   if hasattr(dados, "iloc"):
      return dados.iloc[indices]
   return np.asarray(dados)[indices]


def _cross_validate_regressao_resiliente(
   estimador,
   features,
   target,
   cv,
   scoring,
):
   """Executa CV com fallback para estimadores incompatíveis com clone()."""
   try:
      return cross_validate(
         estimador,
         features,
         target,
         scoring=scoring,
         cv=cv,
         n_jobs=1,
         error_score="raise",
      )
   except RuntimeError as erro:
      if "Cannot clone object" not in str(erro):
         raise

   metricas = {f"test_{nome}": [] for nome in scoring}
   for indices_treino, indices_validacao in cv.split(features, target):
      estimador_fold = deepcopy(estimador)
      features_treino = _selecionar_indices(features, indices_treino)
      features_validacao = _selecionar_indices(features, indices_validacao)
      target_treino = _selecionar_indices(target, indices_treino)
      target_validacao = _selecionar_indices(target, indices_validacao)

      estimador_fold.fit(features_treino, target_treino)
      previsoes = np.asarray(
         estimador_fold.predict(features_validacao)
      ).reshape(-1)
      target_validacao = np.asarray(target_validacao).reshape(-1)

      metricas["test_mae"].append(
         -mean_absolute_error(target_validacao, previsoes)
      )
      metricas["test_rmse"].append(
         -np.sqrt(mean_squared_error(target_validacao, previsoes))
      )
      metricas["test_r2"].append(
         r2_score(target_validacao, previsoes)
      )

   return {
      nome: np.asarray(valores)
      for nome, valores in metricas.items()
   }


def _preparar_features_categoricas(features, modulo_estimador):
   """Converte strings para category nos estimadores nativos que exigem isso."""
   if not any(
      biblioteca in modulo_estimador
      for biblioteca in ("lightgbm", "xgboost")
   ):
      return features

   features_preparadas = features.copy()
   colunas_texto = features_preparadas.select_dtypes(
      include=["object", "string"]
   ).columns
   for coluna in colunas_texto:
      categorias = sorted(features_preparadas[coluna].dropna().unique())
      tipo_categoria = pd.CategoricalDtype(categories=categorias)
      features_preparadas[coluna] = features_preparadas[coluna].astype(
         tipo_categoria
      )
   return features_preparadas


def make_regression_comparative_report_md(
   y_real,
   resultados,
   features_cv,
   target_cv,
   top_n=None,
   n_splits=5,
   random_state=42,
   criterio="rmse",
):
   """Compara modelos de regressão no holdout e em validação cruzada.

   Cada item em resultados deve conter ``estimador`` e ``y_pred``. As chaves
   opcionais ``escalonar`` e ``escalonar_target`` ativam StandardScaler para
   os atributos e o alvo, respectivamente. features_cv e target_cv devem ser
   os dados de treino originais, antes de qualquer transformação.

   O ranking usa a média da métrica ``criterio`` na validação cruzada. MAE e
   RMSE são minimizados; R² é maximizado. Em empates, prioriza RMSE e depois
   as métricas restantes.
   """
   criterios_validos = {"mae", "rmse", "r2"}
   if criterio not in criterios_validos:
      raise ValueError(
         f"criterio deve ser um de {sorted(criterios_validos)}."
      )
   if top_n is not None and top_n < 1:
      raise ValueError("top_n precisa ser pelo menos 1 ou None.")
   if n_splits < 2:
      raise ValueError("n_splits precisa ser pelo menos 2.")
   if not resultados:
      raise ValueError("resultados precisa conter pelo menos um modelo.")
   if len(features_cv) != len(target_cv):
      raise ValueError(
         "features_cv e target_cv precisam ter a mesma quantidade de amostras."
      )
   if n_splits > len(target_cv):
      raise ValueError("n_splits não pode exceder a quantidade de amostras de treino.")

   if not isinstance(features_cv, pd.DataFrame):
      features_cv = pd.DataFrame(
         features_cv,
         columns=_inferir_colunas_features(resultados, features_cv),
      )

   y_real = np.asarray(y_real).reshape(-1)
   cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
   metricas_cv = {
      "mae": "neg_mean_absolute_error",
      "rmse": "neg_root_mean_squared_error",
      "r2": "r2",
   }
   linhas = []

   for nome, resultado in resultados.items():
      estimador = resultado.get("estimador")
      if estimador is None:
         raise ValueError(f"O resultado de {nome} precisa incluir 'estimador'.")
      if "y_pred" not in resultado:
         raise ValueError(f"O resultado de {nome} precisa incluir 'y_pred'.")

      y_pred = np.asarray(resultado["y_pred"]).reshape(-1)
      if len(y_pred) != len(y_real):
         raise ValueError(
            f"{nome}: y_pred tem {len(y_pred)} amostras, "
            f"mas y_real tem {len(y_real)}."
         )

      try:
         estimador_cv = clone(estimador)
      except RuntimeError as erro:
         if "Cannot clone object" not in str(erro):
            raise
         estimador_cv = deepcopy(estimador)
      modulo_estimador = type(estimador).__module__.lower()
      aceita_categoricas = any(
         biblioteca in modulo_estimador
         for biblioteca in ("catboost", "lightgbm", "xgboost")
      )
      features_cv_modelo = _preparar_features_categoricas(
         features_cv,
         modulo_estimador,
      )

      if isinstance(estimador, Pipeline) or aceita_categoricas:
         # Esses estimadores já recebem o DataFrame original e possuem seu
         # próprio tratamento de colunas ou suporte nativo a categóricas.
         pipeline = estimador_cv
      else:
         etapas_numericas = [
            ("imputador", SimpleImputer(strategy="mean")),
         ]
         if resultado.get("escalonar", False):
            etapas_numericas.append(("scaler", StandardScaler()))

         pre_processador = ColumnTransformer(
            transformers=[
               (
                  "numericas",
                  Pipeline(etapas_numericas),
                  make_column_selector(dtype_include=np.number),
               ),
               (
                  "categoricas",
                  Pipeline([
                     (
                        "imputador",
                        SimpleImputer(strategy="most_frequent"),
                     ),
                     (
                        "onehot",
                        OneHotEncoder(
                           handle_unknown="ignore",
                           sparse_output=False,
                        ),
                     ),
                  ]),
                  make_column_selector(dtype_exclude=np.number),
               ),
            ],
         )
         pipeline = Pipeline([
            ("pre_processador", pre_processador),
            ("modelo", estimador_cv),
         ])

      if resultado.get("escalonar_target", False):
         pipeline = TransformedTargetRegressor(
            regressor=pipeline,
            transformer=StandardScaler(),
         )

      scores_cv = _cross_validate_regressao_resiliente(
         pipeline,
         features_cv_modelo,
         target_cv,
         scoring=metricas_cv,
         cv=cv,
      )

      metricas_media_dp = {}
      for metrica in metricas_cv:
         valores = scores_cv[f"test_{metrica}"]
         if metrica in {"mae", "rmse"}:
            valores = -valores
         metricas_media_dp[metrica] = (
            valores.mean(),
            valores.std(ddof=1),
         )

      linhas.append({
         "modelo": nome,
         "mae_teste": mean_absolute_error(y_real, y_pred),
         "rmse_teste": np.sqrt(mean_squared_error(y_real, y_pred)),
         "r2_teste": r2_score(y_real, y_pred),
         "cv": metricas_media_dp,
      })

   chaves_ordenacao = {
      "rmse": lambda linha: (
         linha["cv"]["rmse"][0],
         linha["cv"]["mae"][0],
         -linha["cv"]["r2"][0],
      ),
      "mae": lambda linha: (
         linha["cv"]["mae"][0],
         linha["cv"]["rmse"][0],
         -linha["cv"]["r2"][0],
      ),
      "r2": lambda linha: (
         -linha["cv"]["r2"][0],
         linha["cv"]["rmse"][0],
         linha["cv"]["mae"][0],
      ),
   }
   linhas.sort(key=chaves_ordenacao[criterio])
   if top_n is not None:
      linhas = linhas[:top_n]

   tabela = [
      "| Rank | Modelo | MAE teste | RMSE teste | R² teste | MAE CV (média ± DP) | RMSE CV (média ± DP) | R² CV (média ± DP) |",
      "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
   ]
   for posicao, linha in enumerate(linhas, start=1):
      cv_texto = {
         metrica: f"{media:.3f} ± {desvio:.3f}"
         for metrica, (media, desvio) in linha["cv"].items()
      }
      tabela.append(
         f"| {posicao} | {linha['modelo']} "
         f"| {linha['mae_teste']:.2f} "
         f"| {linha['rmse_teste']:.2f} "
         f"| {linha['r2_teste']:.3f} "
         f"| {cv_texto['mae']} "
         f"| {cv_texto['rmse']} "
         f"| {cv_texto['r2']} |"
      )

   nomes_criterios = {"mae": "MAE", "rmse": "RMSE", "r2": "R²"}
   direcao = "maior" if criterio == "r2" else "menor"
   quantidade = f"Top {top_n}" if top_n is not None else "Todos os modelos"
   report = (
      f"## Ranking dos modelos de regressão ({quantidade})\n\n"
      f"Ordenado pelo {direcao} valor médio de {nomes_criterios[criterio]} "
      f"na validação cruzada K-Fold de {n_splits} folds. "
      "MAE e RMSE do holdout usam a unidade original do target; "
      "as métricas de validação cruzada são apresentadas como média ± desvio padrão.\n\n"
      + "\n".join(tabela)
   )
   return display(Markdown(report))
