"""NPL 5+: доменный стекинг и Shapley Flow (кредит на рёбрах DAG).

Где лежит код (ноутбук только вызывает пайплайн):

- ``npl.catalogs`` — имена фичей и драйверов из ``npl_modules``
- ``npl.causal`` — рёбра DAG (``merge_all_causal_links``)
- ``npl.synthetic`` — синтетика вдоль DAG
- ``npl.stacking`` — OOF XGB доменов + мета
- ``npl.flow_utils`` — Graph, рейтинг |credit(f→score)|, ASV
- ``npl.audit`` — recovery / TreeSHAP / KernelSHAP
- ``npl.inspect_utils`` — печать docstring'ов вендора
- ``npl_modules`` — экспертный каталог и causal links по доменам
"""
