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
   accuracy_score,
   classification_report,
   confusion_matrix,
   f1_score,
   mean_absolute_error,
   mean_squared_error,
   make_scorer,
   precision_score,
   recall_score,
   r2_score,
   roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
   OneHotEncoder,
   RobustScaler,
   StandardScaler,
)


def make_confunsion_matrix(model : str, y_test, y_pred, height=600, width=1200, color_right='green', color_wrong='red'):
   classes = [0,1]
   nomes = [str(c) for c in classes]
   cm = confusion_matrix(y_test, y_pred, labels=classes)
   # 1 na diagonal (acerto), 0 fora dela (erro)
   cores = np.eye(len(nomes), dtype=int)

   fig = px.imshow(
      cores,
      x=nomes,
      y=nomes,
      height=height,
      width=width,
      color_continuous_scale=[color_wrong, color_right],  # vermelho, verde
      range_color=[0, 1],
      labels={"x": "Classe prevista", "y": "Classe real"},
      title=f"Matriz de confusão do {model} - {color_right}: acertos | {color_wrong}: erros",
   )

   tooltip = [
      [
         f"Real: {real}<br>Prevista: {prevista}<br>Quantidade: {cm[i, j]}"
         for j, prevista in enumerate(nomes)
      ]
      for i, real in enumerate(nomes)
   ]

   fig.update_traces(
      text=cm,
      texttemplate="%{text}",
      textfont_size=18,       # tamanho dos números nas células
      hovertext=tooltip,
      hoverinfo="text",
      hovertemplate=None,     # remove o template anterior
   )

   fig.update_coloraxes(showscale=False)
   fig.update_layout(title_font_size=18)                 # título do gráfico
   fig.update_xaxes(title_font_size=14, tickfont_size=14) # rótulo do eixo X e classes 0/1
   fig.update_yaxes(title_font_size=14, tickfont_size=14) # rótulo do eixo Y e classes 0/1
   fig.update_traces(hoverlabel_font_size=14)             # texto ao passar o mouse
   return fig


def make_classification_report_md(model: str, y_test, y_pred, y_score) -> str:
   report = classification_report(
      y_test, y_pred, output_dict=True, zero_division=0
   )

   total = len(y_test)
   acertos = int(accuracy_score(y_test, y_pred, normalize=False))
   erros = total - acertos
   accuracy = acertos / total

   if len(set(y_test)) == 1:
      auc_md = "Indefinida (apenas uma classe no conjunto de teste)"
   else:
      auc_md = f"{roc_auc_score(y_test, y_score):.3f}"

   nomes = {
      "macro avg": "Média macro",
      "weighted avg": "Média ponderada",
   }

   linhas = [
      f"## Relatório de classificação — {model}",
      "",
      f"#### Acurácia: {accuracy:.2%}",
      "",
      f"- ROC AUC: {auc_md}",
      f"- Acertos: {acertos} de {total}",
      f"- Erros: {erros} de {total}",
      "",
      "| Classe | Precisão | Recall | F1-score | Suporte |",
      "| :--- | ---: | ---: | ---: | ---: |",
   ]

   for classe, metricas in report.items():
      if classe == "accuracy":
         continue

      nome = nomes.get(classe, classe)
      linhas.append(
         f"| {nome} | {metricas['precision']:.3f} "
         f"| {metricas['recall']:.3f} | {metricas['f1-score']:.3f} "
         f"| {metricas['support']:.0f} |"
      )
   report = "\n".join(linhas)
   return display(Markdown(report))




def make_comparative_report_md(
   y_real,
   resultados,
   features_cv,
   target_cv,
   classe_positiva=1,
   top_n=5,
   n_splits=5,
   random_state=42,
):
   """Compara as previsões de teste e calcula validação cruzada estratificada.

   Cada modelo em resultados deve informar y_pred, y_score, estimador e
   escalonar. features_cv e target_cv devem ser os dados de treino originais,
   antes de qualquer imputação ou escalonamento.
   """
   if top_n is not None and top_n < 1:
      raise ValueError("top_n precisa ser pelo menos 1 ou None.")
   if n_splits < 2:
      raise ValueError("n_splits precisa ser pelo menos 2.")

   cv = StratifiedKFold(
      n_splits=n_splits,
      shuffle=True,
      random_state=random_state,
   )
   metricas_cv = {
      "acuracia": "accuracy",
      "precisao": "precision_weighted",
      "recall": make_scorer(
         recall_score,
         pos_label=classe_positiva,
         zero_division=0,
      ),
      "f1": "f1_weighted",
      "auc": "roc_auc",
   }
   linhas = []

   for nome, resultado in resultados.items():
      estimador = resultado.get("estimador")
      if estimador is None:
         raise ValueError(
            f"O resultado de {nome} precisa incluir 'estimador'."
         )

      etapas = [("imputador", SimpleImputer(strategy="mean"))]
      if resultado.get("escalonar", False):
         etapas.append(("scaler", RobustScaler()))
      etapas.append(("modelo", estimador))
      pipeline = Pipeline(etapas)

      scores_cv = cross_validate(
         pipeline,
         features_cv,
         target_cv,
         scoring=metricas_cv,
         cv=cv,
         n_jobs=1,
         error_score="raise",
      )

      metricas_media_dp = {}
      for metrica in metricas_cv:
         valores = scores_cv[f"test_{metrica}"]
         metricas_media_dp[metrica] = (
            valores.mean(),
            valores.std(ddof=1),
         )

      y_pred = resultado["y_pred"]
      y_score = resultado.get("y_score")
      auc_teste = None
      if y_score is not None and len(set(y_real)) == 2:
         auc_teste = roc_auc_score(y_real, y_score)

      linhas.append({
         "modelo": nome,
         "acuracia_teste": accuracy_score(y_real, y_pred),
         "precisao_teste": precision_score(
            y_real, y_pred, average="weighted", zero_division=0
         ),
         "recall_teste": recall_score(
            y_real,
            y_pred,
            pos_label=classe_positiva,
            average="binary",
            zero_division=0,
         ),
         "f1_teste": f1_score(
            y_real, y_pred, average="weighted", zero_division=0
         ),
         "auc_teste": auc_teste,
         "cv": metricas_media_dp,
      })

   linhas.sort(
      key=lambda linha: (
         linha["cv"]["recall"][0],
         linha["cv"]["f1"][0],
      ),
      reverse=True,
   )
   if top_n is not None:
      linhas = linhas[:top_n]

   tabela = [
      "| Rank | Algoritmo | Acurácia teste | Precisão teste | Recall teste | F1 teste | AUC teste | Acurácia CV (média ± DP) | Precisão CV (média ± DP) | Recall CV (média ± DP) | F1 CV (média ± DP) | AUC CV (média ± DP) |",
      "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
   ]

   for posicao, linha in enumerate(linhas, start=1):
      cv_texto = {
         metrica: f"{media:.3f} ± {desvio:.3f}"
         for metrica, (media, desvio) in linha["cv"].items()
      }
      auc_teste = (
         f"{linha['auc_teste']:.3f}"
         if linha["auc_teste"] is not None
         else "—"
      )
      tabela.append(
         f"| {posicao} | {linha['modelo']} "
         f"| {linha['acuracia_teste']:.3f} "
         f"| {linha['precisao_teste']:.3f} "
         f"| {linha['recall_teste']:.3f} "
         f"| {linha['f1_teste']:.3f} "
         f"| {auc_teste} "
         f"| {cv_texto['acuracia']} "
         f"| {cv_texto['precisao']} "
         f"| {cv_texto['recall']} "
         f"| {cv_texto['f1']} "
         f"| {cv_texto['auc']} |"
      )

   quantidade = f"Top {top_n}" if top_n is not None else "Todos os modelos"
   report = (
      f"## Comparação dos modelos ({quantidade})\n\n"
      f"Ranking ordenado pela média do recall da classe **{classe_positiva}** "
      f"na validação cruzada estratificada de {n_splits} folds; "
      "desempate pela média do F1-score ponderado. As métricas de teste "
      "vêm da partição holdout. Valores de CV estão em média ± desvio padrão.\n\n"
      + "\n".join(tabela)
   )
   return display(Markdown(report))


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
