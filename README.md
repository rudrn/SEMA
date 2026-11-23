# SEM Core

Детерминированное ядро метода простейших уравнений Н. А. Кудряшова. Оно редуцирует ПДУ бегущей волны, строит анзац, решает систему коэффициентов и символически проверяет найденные ветви по исходному уравнению.

## Установка и запуск

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-build-isolation -e .
.venv/bin/python -m pytest
```

Проект рассчитан на Python 3.11 и новее. Lock-файл фиксирует набор зависимостей для Python 3.11–3.14. Без lock-файла пакет можно установить командой `.venv/bin/python -m pip install '.[test]'`.

```sh
.venv/bin/sem-core list
.venv/bin/sem-core solve src/sem_core/data/fisher.json
.venv/bin/sem-core verify benchmarks/fisher_verify.json
.venv/bin/sem-core benchmark
```

`benchmark` без аргумента запускает конфигурацию Фишера из установленного пакета. С аргументом он запускает указанную JSON-конфигурацию и, если задан `expected_ansatz`, сверяет с ней найденные анзацы. Алгоритм поиска не получает эталонное выражение. Сохранённый результат для \(d=1\) находится в [benchmarks/fisher_result.json](benchmarks/fisher_result.json).

В JSON укажите `equation.kind`, `independent`, `dependent`, `expression` и, при необходимости, `parameters`, `assumptions` и `constraints`. Остаток задаётся выражением, которое должно обращаться в ноль. Запись `D(u(x,t),x,2,t)` означает смешанную производную \(u_{xxt}\). Для `solve` задайте `auxiliary.id`, параметры семейства и `ansatz.family` с `order`. Поле `unknowns` задаёт конкретные подбираемые символы. По умолчанию подбираются только коэффициенты анзаца. `verify` принимает явный `profile` или конфигурацию анзаца с `substitutions` и при необходимости `auxiliary.branch`. Дроби и конечные десятичные числа в математических строках обрабатываются точно.

## Пример Python

```python
import sympy as sp

from sem_core import (
    EquationSpec, ReductionSpec, W, build_ansatz, build_coefficient_system,
    get_auxiliary, reduce_to_ode, solve_exact,
)


def main():
    x, t = sp.symbols("x t", real=True)
    u = sp.Function("u")(x, t)
    equation = EquationSpec(u.diff(t) - u.diff(x, 2) - u * (1 - u),
                            (x, t), u, kind="pde")
    reduction = ReductionSpec(k=1 / sp.sqrt(6), omega=sp.Rational(5, 6))
    ode = reduce_to_ode(equation, reduction)

    auxiliary = get_auxiliary("logistic", {"k": 1})
    ansatz = build_ansatz(auxiliary, "polynomial", 2)
    system = build_coefficient_system(ode, auxiliary, ansatz, ansatz.coefficients)
    result = solve_exact(system)
    for candidate, verification in zip(result.candidates, result.verifications):
        profile = candidate.ansatz.expression.subs(candidate.substitutions)
        print(profile, verification.status)
        # Явная вспомогательная функция Q для найденного профиля y=Q².
        if profile == W**2:
            print(candidate.branch.expression)


if __name__ == "__main__":
    main()
```

Для проверки готовой формулы используйте `verify_explicit(equation, profile, reduction)`. Для проверки анзаца и выбранной вспомогательной ветви используйте `verify_solution(equation, candidate)`. При запуске из файла оставляйте вызов в блоке `if __name__ == "__main__"`, поскольку символьное решение и проверка запускаются в отдельных процессах.

Версия для Optik §4–6 строит согласованную пару из уравнения и ветви. Уже заданному уравнению ветвь можно сопоставить вызовом `optik_branch(auxiliary, **parameters)`.
Параметр `coordinate_method` выбирает доступную первообразную (`analytic`), квадратуру (`quadrature`) или автоматический выбор (`auto`).

```python
from sem_core import optik_auxiliary

auxiliary, branch = optik_auxiliary("optik_10", m0=2, m1=1, alpha=2)
identity = auxiliary.verify_auxiliary(branch)
profile = auxiliary.evaluate(branch, [-1, 0, 1])
print(identity.residual, profile.values)
```

## Математическая область

- `dominant_balance` возвращает балансы ведущих степеней с условиями, а `select_ansatz_order` определяет целый совместимый порядок, если он есть. Степень анзаца также можно указать напрямую. Для `polynomial` она ограничивает степенной базис, а в расширенных эллиптических анзацах ограничивает порядок полюса.
- Для уравнений \(w'^2=P(w)\) соотношение \(w''=P'(w)/2\) применяется на гладкой непостоянной ветви. Равновесия задаются отдельной ветвью. При разложении на \(w'=\pm S(w)\) задавайте нужную ветвь явно. Символьная редукция сохраняет ограничения знаменателей, присутствующие во входном выражении. Если SymPy успел сократить дробь при построении выражения, передайте исходное ограничение отдельно.
- Формулы Якоби реализованы для вещественных ограниченных областей с четырьмя простыми вещественными корнями. Вейерштрасс нормируется к \(w'^2=4w^3-g_2w-g_3\), для кубика с тремя простыми вещественными корнями доступны ограниченная и полюсная ветви. Другие конфигурации могут потребовать вещественных начальных данных и численного решения. Аргумент `m` функций Якоби равен квадрату модуля. Непостоянная численная ветвь для квадрата производной выбирается начальными данными и направлением. На простом корне разрешён гладкий поворот.
- Для Optik реализованы выбранные параметрические семейства §4–6 при \(C=0\) и выполнении тождеств коэффициентов. `Parametrization` хранит вспомогательную координату \(\xi\), профиль, диапазон и скорость \(d\xi/dz\). Численное обращение на выбранной связной компоненте использует монотонность, квадратуру и поиск корня. Статус точности присваивает символьная проверка.
- `Limits` ограничивает порядок производной, число операций в выражении, размер базиса, количество неизвестных и бюджет символьного решения. При тайм-ауте возвращаются уже проверенные кандидаты. `conditional_exact` перечисляет условия точности. `inconclusive` означает, что проверка или поиск остались незавершёнными. Полнота символьного поиска зависит от алгебраической системы.

Ссылки на PDF, параметры эталонов и исправленные формулы собраны в [docs/source_notes.md](docs/source_notes.md).
