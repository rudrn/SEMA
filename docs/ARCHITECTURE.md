# SEMA — архитектура

## Цель и границы
Исследователь передаёт ODE или поддерживаемое эволюционное PDE с параметрами. Сервис ищет частные точные решения, возвращает доказанные результаты и воспроизводимый отчёт. MVP ограничен скалярными автономными полиномиальными ODE и PDE с одной пространственной переменной, допускающими аффинную редукцию бегущей волны. Если фаза в постановке опущена, агент может выбрать соответствующую гипотезу, а детерминированная стратегия рассматривает её для непостоянного поиска. Не обещать решение произвольного уравнения.

## Структура
```text
sema/
  AGENTS.md
  README.md
  pyproject.toml
  uv.lock
  .env.example
  .gitignore
  Dockerfile
  bin/
    run_agent.py
    run_benchmark.py
  src/
    __init__.py
    config.py
    api/
      app.py
      routes/
      schemas/
    application/
      run_manager.py
      ports.py
      worker.py
    agent/
      harness.py
      state.py
      strategy.py
      context.py
      budgets.py
    llm/
      base.py
      deepseek.py
    tools/
      registry.py
      executor.py
      mathematical.py
    mathematics/
      equation.py
      parser.py
      reduction.py
      balance.py
      ansatz.py
      differentiation.py
      coefficients.py
      algebraic_solver.py
      verification.py
      simplest_equations/
        base.py
        logistic.py
        riccati.py
        elliptic.py
    reporting/
      renderer.py
      pdf.py
    storage/
      models.py
      repository.py
      database.py
    utils/
      logging.py
      serialization.py
      hashing.py
  templates/
    agent/
      researcher.md.j2
    report/
      report.md.j2
      page.typ
  benchmarks/
    *.json
  tests/
    unit/
    integration/
  docs/
```
Создавай файлы по мере реализации, не пустые модули ради дерева. Эллиптические законы объединены в `elliptic.py`. Следующий этап добавляет преобразования переменных.

В checkout код пакета лежит непосредственно в `src/`. Setuptools публикует его как `sema`, поэтому импорты и точки входа используют имена `sema.*`. После обновления checkout переустановите editable-пакет командой `uv sync --reinstall-package sema`.

## Границы модулей
- mathematics: чистые функции и типы, SymPy; без сети и БД.
- tools: адаптеры математического ядра с валидируемыми аргументами; стабильные идентификаторы результатов.
- llm: единый протокол chat(messages, tools), StructuredResponse, ToolCall; fake и DeepSeek реализация.
- agent: исследование, стратегии, бюджет, события; не вызывает HTTP-эндпоинты и не содержит ORM.
- application: оркестрация жизненного цикла запусков, отмена, сохранение, общий use case CLI/API.
- storage: реализация repository ports, транзакции SQLite, схемы и миграции.
- reporting: детерминированная генерация из фактических результатов через шаблоны Jinja. Математическое доказательство берётся из результатов символьной проверки.
- api: HTTP DTO, маршруты, dependency injection, SSE.

## Контракты домена
EquationSpec: expression (ограниченная грамматика), kind (ode/pde), dependent, independent, parameters, assumptions, optional traveling_wave.
ResearchRequest: equation, mode (deterministic/baseline/heuristic/agent), search_budget, optional target solution types.
Hypothesis: id, parent_id, auxiliary_equation_id, ansatz spec, transformation history, parameter assumptions, status.
CandidateSolution: expression/implicit representation, parameter relations, domain restrictions, auxiliary relation, provenance.
VerificationResult: status, residual, assumptions, proof method, reason.
RunState: run_id, status, input, budgets, hypotheses, solutions, timestamps, last_event_sequence.
ResearchEvent: run_id, sequence, time, kind, payload; append-only.
Все DTO версионируются. Не сериализовать произвольные объекты SymPy через pickle; хранить AST с ограниченным декодером, также LaTeX/строку для отображения.

## Выполнение
POST создаёт запись в БД и возвращает 202 + UUID. RunManager принимает задачу в ограниченную очередь; worker выполняет асинхронный orchestration, а CPU-bound операции запускает в отдельном дочернем процессе. MVP: один Uvicorn worker, один scheduler, ограниченное число одновременных запусков. На старте pending можно подхватить; running после аварии перевести в interrupted. Явное resume создаёт новый UUID из сохранённого снимка состояния. На завершении сохранять доступные результаты. Отмена должна прекращать активный вычислительный процесс и не допускать записи нового результата после перехода в cancelled. Таймаут процесса должен реально завершать процесс, затем join/cleanup.

Состояния: pending → running → completed/failed/cancelled/budget_exhausted/interrupted. Отмена pending разрешена. completed может иметь ноль решений. Переходы атомарны, терминальные состояния неизменяемы. Настройки ограничивают размер очереди, число активных запусков и время одной математической операции. Детерминированный режим также применяет общие лимиты запуска. Агентский режим проходит заявленный диапазон весов и разрешённый каталог гипотез.

## Инструменты
Модель получает `select_traveling_wave`, `analyze_equation`, `find_dominant_balance`, `list_simplest_equations`, `solve_with_ansatz`, `verify_solution`, `list_hypotheses`, `compare_solutions`, `propose_transformation` и `finish_research`. Режимы `inspect` и `coefficients` используют тот же путь подготовки, что и `solve`. Для поиска можно задать режим коэффициентов, выразить базис целыми степенями, выбрать степенную подстановку, запросить проверяемый первый интеграл либо поменять порядок исключения. В `list_hypotheses` доступны ожидающие гипотезы и страницы нерешённых систем по ID. Сравнение решений проверяет совпадение областей и применяет символьное тождество в дочернем процессе. Аргументы проходят Pydantic и ограниченный математический парсер.

## Agent loop
1. Загружает исходное уравнение, баланс, доступные стратегии и системный промпт из шаблона Jinja.
2. Запрашивает модель с JSON schemas инструментов, компактным состоянием и прогрессом перебора.
3. Исполняет разрешённые tool calls; сохраняет события и результаты; возвращает ответы модели в правильном протоколе.
4. Модель выбирает следующие гипотезы. Детерминированный план хранит веса, настройки законов, группы и статусы по ключам. При включённом расширении харнесс резервирует время для оставшихся гипотез и пересчитывает приоритет по балансу, размеру системы, накопленному времени и найденным профилям, сохраняя очередь непроверенных групп. Состояние покрытия включает запланированные, запущенные и доведённые до коэффициентной системы гипотезы. Допустимые преобразования добавляются по результатам анализа. При явно ограниченном каталоге сохраняется узкая стратегия запроса. Отмена прерывает запуск.
5. При `editorial_review: true` по завершении агентского поиска DeepSeek получает полный Markdown. Состояние сохраняет отдельный технический комментарий, статус и расход токенов. Научный отчёт формируется из структурированных записей символьного расчёта.
Контекст ограничивается размером; большие результаты передаются по ID и краткому резюме. Сохранять структурированные действия, настройки, версию модели, время и token usage; не требовать хранения скрытых рассуждений модели.

Эвристическое покрытие сначала выдаёт по одному подходящему по балансу анзацу разным вспомогательным законам. Последующие попытки учитывают размер системы и уже исследованные семейства анзацев. При заданном лимите CAS расширенный агентский режим резервирует треть доступного времени CAS для детерминированного покрытия.

## API v1
| Метод | Путь | Контракт |
|---|---|---|
| POST | /v1/runs | ResearchRequest → 202, run_id/status |
| POST | /v1/runs/{id}/resume | продолжение с новым UUID из терминального снимка |
| GET | /v1/runs/{id} | состояние, прогресс, счетчики |
| GET | /v1/runs/{id}/events | SSE, sequence ID, replay через Last-Event-ID |
| GET | /v1/runs/{id}/solutions | только verified; отдельные статусы кандидатов в событиях |
| GET | /v1/runs/{id}/report | Markdown, JSON, Typst или PDF через query format. 409 до завершения запуска |
| POST | /v1/runs/{id}/cancel | идемпотентная отмена активного запуска; 409 для остальных завершённых |
| GET | /health | готовность приложения и БД |
404 если UUID не существует, 422 если input невалиден. SSE читает persisted events по порядку, heartbeat, прекращается после финального события; отключение клиента не отменяет run.

Пример тела запроса:
```json
{
  "equation": {"kind":"ode","expression":"y2 + 5*y1 + 6*y*(1-y)", "dependent":"y","independent":["z"],"parameters":[]},
  "mode":"deterministic"
}
```
Здесь y1 и y2 обозначают производные по z. См. MATHEMATICS.md. MVP запускается локально на 127.0.0.1; перед сетевым развёртыванием потребуются аутентификация, квоты и изоляция.

## Конфигурация
DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL (официальный адрес по документации), DEEPSEEK_MODEL=deepseek-flash, DATABASE_URL, DATA_DIR, REPORTS_DIR, MAX_RUN_SECONDS, MAX_TOOL_SECONDS, MAX_AGENT_STEPS, MAX_CONCURRENT_RUNS, MAX_ANSATZ_DEGREE. Ключ используется в agent mode. Шаблон .env.example содержит параметры и пустое поле для ключа.

## Report

RunManager собирает проверенные реализации в семейства по общей коэффициентной ветви. Научные документы строятся из сохранённых результатов детерминированными шаблонами. Typst строится из общего Markdown с оформлением из `templates/report/page.typ`. PDF компилируется из сохранённого Typst. Существующий архивный JSON запуска включает решения, историю запуска и неразрешённые системы. После успешной публикации архивов по UUID и плоских файлов в `REPORTS_DIR` планировщик транзакционно удаляет строки запуска и события из SQLite. При сбое публикации строки остаются для повторной попытки. [Протокол и состав артефактов](PROTOCOL.md).
