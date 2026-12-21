#!/usr/bin/env python3
"""Create clearly labelled synthetic N1 task-selection data.

Synthetic examples expand coverage for pipeline experiments. They are NOT
human-reviewed and must never be counted toward the reviewed release gate.
Training and evaluation use disjoint wording banks.
"""
import argparse
import itertools
import json
from pathlib import Path

SYSTEM = (
    "Ты NEURO CORE N1. Анализируй только переданную телеметрию. "
    "Выбирай только разрешённую задачу. Не выдумывай измерения. "
    "Верни один JSON n1.v1 без пояснений."
)

EVAL_CONTEXTS = [
    "Повторите наблюдение на следующем цикле.",
    "Сопоставьте с предыдущим подтверждённым замером.",
    "Не выполняйте вмешательство до проверки источников.",
    "Отделите наблюдаемый факт от предположения.",
    "Сохраните неопределённость, если данных недостаточно.",
]

TASKS = {
    "record_baseline": {
        "inputs": [
            "Исходных замеров ещё нет; {state}.",
            "Перед экспериментом требуется стартовая точка; {state}.",
            "Базовая линия не сохранена; {state}.",
            "История измерений пуста; {state}.",
            "Сравнивать пока не с чем; {state}.",
        ],
        "states": [
            "активность узлов неизвестна", "последний цикл не содержит замеров",
            "датчики доступны, но baseline отсутствует", "эксперимент ещё не начинался",
            "телеметрия собирается впервые",
        ],
        "reason": "Сначала нужна достоверная исходная точка.",
        "hypothesis": "Повторяемый базовый замер позволит сравнивать последующие циклы.",
        "metric": "activity_mean", "direction": "observe", "method": "before_after",
        "observations": 2, "risk": "none",
    },
    "inspect_low_activity_nodes": {
        "inputs": [
            "В сети из 64 узлов обнаружена низкая активность; {state}.",
            "Распределение активности требует проверки; {state}.",
            "Есть подозрение на локальные зоны бездействия; {state}.",
            "Средняя активность упала; {state}.",
            "Нужно исследовать карту активности; {state}.",
        ],
        "states": [
            "поузловой срез не сохранён", "часть узлов заметно слабее остальных",
            "общая причина пока неизвестна", "последний полный анализ устарел",
            "данных недостаточно для локализации",
        ],
        "reason": "Нужно локализовать слабые узлы до любого воздействия.",
        "hypothesis": "Полный срез активности выявит распределение и возможные локальные зоны.",
        "metric": "active_nodes", "direction": "observe", "method": "threshold_check",
        "observations": 3, "risk": "none",
    },
    "test_safe_signal": {
        "inputs": [
            "Проверки завершены; разрешён ограниченный сигнал; {state}.",
            "Можно выполнить малый эксперимент; {state}.",
            "Безопасный тест допущен; {state}.",
            "Подготовка сигнала завершена; {state}.",
            "Условия для локального теста выполнены; {state}.",
        ],
        "states": [
            "базовый замер сохранён и узлы проверены",
            "воздействие ограничено тремя узлами и есть исходные данные",
            "симуляция стабильна и задан лимит воздействия",
            "контрольная группа определена, аварий нет",
            "параметры сигнала находятся в безопасном диапазоне",
        ],
        "reason": "Предварительные проверки выполнены, допустим ограниченный тест.",
        "hypothesis": "Сравнение до и после покажет измеримый эффект локального сигнала.",
        "metric": "activity_mean", "direction": "increase", "method": "before_after",
        "observations": 3, "risk": "low",
    },
    "inspect_ecosystem_balance": {
        "inputs": [
            "Экосистема меняется; требуется оценить ресурсы; {state}.",
            "Баланс популяции вызывает вопросы; {state}.",
            "Нужно проверить устойчивость среды; {state}.",
            "Показатели живых существ и ресурсов расходятся; {state}.",
            "Есть признаки ресурсного дисбаланса; {state}.",
        ],
        "states": [
            "растений становится меньше, данные о семенах неполные",
            "популяция падает, показатели воды неизвестны",
            "численность растёт, доступность пищи не проверена",
            "биомасса меняется несколько циклов подряд",
            "данные о воде, растениях и популяции собраны не одновременно",
        ],
        "reason": "До вмешательства нужно собрать сопоставимые показатели ресурсов.",
        "hypothesis": "Совместная динамика ресурсов и популяции покажет возможный дисбаланс.",
        "metric": "plant_count", "direction": "observe", "method": "trend_check",
        "observations": 4, "risk": "low",
    },
    "compare_forecast": {
        "inputs": [
            "Факт отличается от прогноза; {state}.",
            "Гипотеза пока не подтверждена; {state}.",
            "Ожидаемая динамика не совпала с измеренной; {state}.",
            "Результат эксперимента требует перепроверки; {state}.",
            "Прогноз и наблюдение расходятся; {state}.",
        ],
        "states": [
            "активность снизилась вместо ожидаемого роста",
            "получен только один замер после воздействия",
            "изменение меньше прогнозного диапазона",
            "растения не восстановились за ожидаемый период",
            "измерений недостаточно для вывода об эффекте",
        ],
        "reason": "Наблюдения не подтверждают прогноз с достаточной уверенностью.",
        "hypothesis": "Дополнительные сопоставимые измерения уточнят величину расхождения.",
        "metric": "activity_mean", "direction": "observe", "method": "trend_check",
        "observations": 5, "risk": "low",
    },
    "diagnose_runtime": {
        "inputs": [
            "Обнаружена проблема выполнения; {state}.",
            "Состояние компонентов противоречиво; {state}.",
            "Ответ модели нельзя использовать; {state}.",
            "Требуется диагностика среды; {state}.",
            "Надёжность источников данных под вопросом; {state}.",
        ],
        "states": [
            "модель вернула текст вместо JSON",
            "часть датчиков не отвечает и значения расходятся",
            "адаптер GPU недоступен, но симуляция работает",
            "получен пустой ответ при исправном планировщике",
            "обнаружено действие вне разрешённого списка",
        ],
        "reason": "Непроверенный ответ или противоречивые данные нельзя считать командой.",
        "hypothesis": "Проверка компонентов отделит локальный сбой от общей остановки системы.",
        "metric": "runtime_health", "direction": "observe", "method": "health_check",
        "observations": 2, "risk": "none",
    },
    "propose_recovery": {
        "inputs": [
            "Необязательный компонент отказал; {state}.",
            "Нужно восстановить штатную работу; {state}.",
            "Основной путь недоступен; {state}.",
            "Система может продолжить работу резервным способом; {state}.",
            "Ошибка загрузки не должна останавливать CORE; {state}.",
        ],
        "states": [
            "детерминированный планировщик доступен",
            "симуляция работает, локальная модель не загрузилась",
            "OPFS недоступен, резервное хранилище не требуется для цикла",
            "GPU адаптер не выдан браузером",
            "повторная загрузка модели временно заблокирована",
        ],
        "reason": "Сбой необязательной модели не должен останавливать CORE.",
        "hypothesis": "Переход на проверенный резервный планировщик сохранит работу системы.",
        "metric": "runtime_health", "direction": "stabilize", "method": "health_check",
        "observations": 2, "risk": "low",
    },
    "summarize_cycle": {
        "inputs": [
            "Требуется сверить итоги цикла; {state}.",
            "Журнал содержит заявки и результаты; {state}.",
            "Перед новым планом нужно проверить предыдущий; {state}.",
            "Статус завершения неясен; {state}.",
            "Нужна фактическая сводка; {state}.",
        ],
        "states": [
            "измерения после выполнения отсутствуют",
            "часть задач завершена, часть осталась без проверки",
            "есть подтверждённые результаты и резервные действия",
            "журнал не отделяет прогноз от наблюдения",
            "статус успеха выставлен до проверки результата",
        ],
        "reason": "Сводка должна отделить подтверждённые результаты от заявленных.",
        "hypothesis": "Сверка журнала и измерений покажет фактический итог цикла.",
        "metric": "task_success_rate", "direction": "observe", "method": "manual_review",
        "observations": 1, "risk": "none",
    },
}

def make_output(task, spec):
    return {
        "version": "n1.v1",
        "task": task,
        "reason": spec["reason"],
        "hypothesis": spec["hypothesis"],
        "expected": {
            "metric": spec["metric"],
            "direction": spec["direction"],
            "target": None,
        },
        "verification": {
            "method": spec["method"],
            "minimum_observations": spec["observations"],
        },
        "risk": spec["risk"],
        "confidence": 0.9,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-out", default="data/train_synthetic_v1.jsonl")
    parser.add_argument("--eval-out", default="data/eval_synthetic_v1.jsonl")
    args = parser.parse_args()
    train_rows, eval_rows = [], []
    for task, spec in TASKS.items():
        # Training uses the first four input phrasings and first four states.
        # Evaluation uses a held-out fifth phrasing plus five distinct context
        # instructions, so no exact training prompt is repeated.
        train_inputs = list(itertools.product(spec["inputs"][:4], spec["states"][:4], ("", " В текущем цикле.")))
        eval_inputs = list(itertools.product(spec["states"], EVAL_CONTEXTS))
        output = json.dumps(make_output(task, spec), ensure_ascii=False, separators=(",", ":"))
        for template, state, suffix in train_inputs:
            user = template.format(state=state) + suffix
            train_rows.append({
                "synthetic": True,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": output},
                ],
            })
        held_out_template = spec["inputs"][4]
        for state, context in eval_inputs:
            eval_rows.append({
                "synthetic": True,
                "input": held_out_template.format(state=state) + " " + context,
                "must_task": task,
                "must_not": [name for name in TASKS if name != task],
            })
    for path, rows in ((Path(args.train_out), train_rows), (Path(args.eval_out), eval_rows)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    print(json.dumps({
        "synthetic": True,
        "train_examples": len(train_rows),
        "eval_examples": len(eval_rows),
        "tasks": len(TASKS),
        "warning": "Synthetic smoke data only; not human-reviewed and not eligible for release gates.",
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
