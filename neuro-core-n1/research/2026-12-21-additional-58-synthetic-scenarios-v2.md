# NEURO CORE N1 — дополнительный набор из 58 синтетических сценариев

Дата создания: 2026-12-21

## Статус и назначение

Новый набор синтетических сценариев для проверки покрытия восьми классов и устойчивости пайплайна. Это **не восстановление** train_reviewed_v4.jsonl, не реальные наблюдения телеметрии и не независимая человеческая проверка. Все строки имеют synthetic=true и review_status=pending_review. Использование для обычного обучения и заявлений о качестве запрещено.

## Состав

- Всего: 58 примеров.
- Уникальные нормализованные пользовательские сценарии: 58.
- Распределение классов: {"record_baseline":8,"inspect_low_activity_nodes":8,"test_safe_signal":7,"inspect_ecosystem_balance":7,"compare_forecast":7,"diagnose_runtime":7,"propose_recovery":7,"summarize_cycle":7}.
- Формат: system/user/assistant; assistant target — JSON n1.v1.
- Сценарии сформулированы как отдельные ситуации, без повторяющегося шаблонного суффикса.

## Ограничения

Выходы отражают проектный контракт, а не наблюдавшиеся решения экспертов. target=null означает, что числовая цель не выдумывается. Для human-reviewed корпуса необходим независимый источник (observed_telemetry или human_authored), проверка по REVIEW_PROTOCOL_RECREATED_CANDIDATES.md и отдельная запись аудита. Нельзя просто снять synthetic-флаг или поменять review_status.

## Проверка

```bash
python scripts/validate_data.py data/recreated_candidates/train_recreated_pending_v2.jsonl --kind train
```

Существующий auditor v1 закреплён на предыдущем наборе 58/200 и не применяется к v2 без расширения интерфейса.
