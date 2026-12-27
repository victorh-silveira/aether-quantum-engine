# Politica de Retencao, Backup e Restauracao de Datasets Contratuais

## 1. Retencao por Tipo de Artefato

- **Snapshots Parquet particionados (`decisions`, `quotes`, `ticks`, `labels`, `executions`):** retencao minima de **24 meses** em armazenamento versionado e imutavel (`append-only`).
- **Manifestos JSON (`manifests/*.json`) e Relatorios de Qualidade (`reports/*_quality.{json,md}`):** retencao **permanente** para rastreabilidade historica, auditoria estatistica e reproducao de experimentos.

## 2. Backup Semanal

- Frequencia: **semanal** (domingo 03:00 UTC), sincronizando snapshots Parquet, manifestos e relatorios para copia externa criptografada.
- Todo backup deve preservar a estrutura `table/date=YYYY-MM-DD/part-000.parquet`, `manifests/` e `reports/`.

## 3. Verificacao Trimestral de Restauracao

- Frequencia: **trimestral** (primeira semana de cada trimestre).
- Procedimento obrigatorio em ambiente isolado:
  1. Restaurar snapshot completo de amostra do backup externo.
  2. Executar `verify_snapshot_files(manifest, restored_root)` validando o `digest` SHA-256 do manifesto e os hashes de todos os arquivos Parquet.
  3. Reabrir as 5 tabelas via Polars e DuckDB (`query_parquet_table`) e confirmar contagens identicas a `manifest.table_row_counts`.
  4. Registrar evidencia da simulacao de restauracao com data, `experiment_id` e resultado.
