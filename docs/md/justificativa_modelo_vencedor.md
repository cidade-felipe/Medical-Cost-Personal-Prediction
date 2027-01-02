# Justificativa do modelo vencedor

## Modelo selecionado

O LightGBM foi selecionado como modelo vencedor para a estimativa de `custo_seguro`.

A escolha foi baseada principalmente no RMSE médio da validação cruzada de cinco folds, que foi o critério usado no ranking comparativo do notebook `notebooks/regression.ipynb`. O RMSE foi priorizado por penalizar mais fortemente erros grandes e permanecer na mesma unidade do custo do seguro.

## Evidências do ranking

| Modelo               | MAE holdout | RMSE holdout | R² holdout |             MAE CV |            RMSE CV |         R² CV |
|:---------------------|------------:|-------------:|-----------:|-------------------:|-------------------:|--------------:|
| LightGBM             |     2479,23 |      4118,13 |      0,894 | 2653,724 ± 276,453 | 4725,587 ± 530,630 | 0,840 ± 0,031 |
| XGBoost              |     2477,28 |      4205,46 |      0,889 | 2678,396 ± 216,970 | 4773,501 ± 417,494 | 0,837 ± 0,026 |
| Random Forest        |     2541,05 |      4310,98 |      0,883 | 2734,551 ± 249,741 | 4839,406 ± 508,550 | 0,831 ± 0,037 |
| CatBoost             |     2543,36 |      4192,52 |      0,890 | 2719,409 ± 346,393 | 4840,633 ± 536,468 | 0,831 ± 0,036 |
| Árvore de Decisão    |     2836,78 |      5288,17 |      0,825 | 2972,344 ± 144,069 | 5267,835 ± 376,757 | 0,800 ± 0,036 |
| Regressão polinomial |     4108,34 |      5745,26 |      0,793 | 4463,273 ± 286,035 | 6286,696 ± 328,036 | 0,717 ± 0,035 |

## Fundamentação

O LightGBM apresentou o menor RMSE médio na validação cruzada, com `4725,587`, contra `4773,501` do XGBoost, o segundo colocado. Também obteve o menor MAE médio de validação cruzada entre os modelos avaliados e o maior R² médio, com `0,840`.

No holdout, o XGBoost apresentou MAE ligeiramente menor, `2477,28` contra `2479,23` do LightGBM. Essa diferença é pequena e não supera a vantagem do LightGBM no RMSE e no R² médios da validação cruzada. Por isso, a decisão não foi baseada apenas em uma partição de teste, mas no desempenho médio observado em diferentes folds.

O LightGBM também apresentou o menor RMSE no holdout, `4118,13`, e o maior R², `0,894`. Esses resultados são consistentes com sua posição no ranking e indicam um bom equilíbrio entre erro absoluto, penalização de erros grandes e capacidade explicativa no conjunto avaliado.

## Limitações da escolha

Os resultados não garantem o mesmo desempenho em novos dados. A comparação foi realizada em um único dataset, com uma divisão holdout e uma validação cruzada de cinco folds. A decisão deve ser revisitada se novos dados, novos critérios de negócio ou métricas diferentes forem incorporados.

O artefato salvo pelo notebook é `data/pickle/predictions/modelo_vencedor.pkl`. Ele contém o modelo LightGBM, a lista de features, o nome do target e as categorias usadas no pré-processamento das variáveis categóricas.
