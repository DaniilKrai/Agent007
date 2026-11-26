# Сравнение со скиллами и без них

Скиллы повысят число успешных попыток исправления скидки и добавления граничных тестов.

Завершено попыток: 18/18.

| Сценарий | Версия | Результат | Выбор скилла | Инструменты | Средние входные | Средние выходные | Ошибки |
|---|---|---|---|---|---|---|---|
| fix_discount | A | 0/3 | n/a | 0/3 | 1098.0 (2/3 попыток, 2/3 запросов с usage) | 7783.0 (2/3 попыток, 2/3 запросов с usage) | 1 |
| fix_discount | B | 0/3 | 0/3 | 0/3 | 1435.0 (3/3 попыток, 3/3 запросов с usage) | 5964.0 (3/3 попыток, 3/3 запросов с usage) | 0 |
| boundary_tests | A | 1/3 | n/a | 1/3 | 3054.7 (3/3 попыток, 7/7 запросов с usage) | 4921.7 (3/3 попыток, 7/7 запросов с usage) | 0 |
| boundary_tests | B | 0/3 | 0/3 | 0/3 | 1447.0 (3/3 попыток, 3/3 запросов с usage) | 3506.7 (3/3 попыток, 3/3 запросов с usage) | 0 |
| find_definition | A | 3/3 | n/a | 3/3 | 3494.0 (3/3 попыток, 9/9 запросов с usage) | 2824.7 (3/3 попыток, 9/9 запросов с usage) | 0 |
| find_definition | B | 2/3 | 3/3 | 2/3 | 3473.7 (3/3 попыток, 7/7 запросов с usage) | 2693.7 (3/3 попыток, 7/7 запросов с usage) | 0 |

Гипотеза не подтвердилась на этой серии.

- fix_discount: A 0/3, B 0/3.
- boundary_tests: A 1/3, B 0/3.
- find_definition: A 3/3, B 2/3.

## Первая пара исправления скидки

- [A1](trials/fix_discount/A1/events.jsonl) — вызовов не было. Проверка результата не прошла.
- [B1](trials/fix_discount/B1/events.jsonl) — вызовов не было. Проверка результата не прошла.

## Попытки

| Сценарий | Попытка | Состояние | Результат | Скиллы | Вызовы | Проверка |
|---|---|---|---|---|---|---|
| fix_discount | [A1](trials/fix_discount/A1/events.jsonl) | completed | False | — | — | [вывод](trials/fix_discount/A1/check.txt) |
| fix_discount | [B1](trials/fix_discount/B1/events.jsonl) | completed | False | — | — | [вывод](trials/fix_discount/B1/check.txt) |
| fix_discount | [A2](trials/fix_discount/A2/events.jsonl) | failed | False | — | — | [вывод](trials/fix_discount/A2/check.txt) |
| fix_discount | [B2](trials/fix_discount/B2/events.jsonl) | completed | False | — | — | [вывод](trials/fix_discount/B2/check.txt) |
| fix_discount | [A3](trials/fix_discount/A3/events.jsonl) | completed | False | — | — | [вывод](trials/fix_discount/A3/check.txt) |
| fix_discount | [B3](trials/fix_discount/B3/events.jsonl) | completed | False | — | — | [вывод](trials/fix_discount/B3/check.txt) |
| boundary_tests | [A1](trials/boundary_tests/A1/events.jsonl) | completed | False | — | — | [вывод](trials/boundary_tests/A1/check.txt) |
| boundary_tests | [B1](trials/boundary_tests/B1/events.jsonl) | completed | False | — | — | [вывод](trials/boundary_tests/B1/check.txt) |
| boundary_tests | [A2](trials/boundary_tests/A2/events.jsonl) | completed | False | — | — | [вывод](trials/boundary_tests/A2/check.txt) |
| boundary_tests | [B2](trials/boundary_tests/B2/events.jsonl) | completed | False | — | — | [вывод](trials/boundary_tests/B2/check.txt) |
| boundary_tests | [A3](trials/boundary_tests/A3/events.jsonl) | completed | True | — | Bash × 1, list_files × 1, read_file × 1, write_file × 1 | [вывод](trials/boundary_tests/A3/check.txt) |
| boundary_tests | [B3](trials/boundary_tests/B3/events.jsonl) | completed | False | — | — | [вывод](trials/boundary_tests/B3/check.txt) |
| find_definition | [A1](trials/find_definition/A1/events.jsonl) | completed | True | — | list_files × 1, read_file × 1 | [вывод](trials/find_definition/A1/check.txt) |
| find_definition | [B1](trials/find_definition/B1/events.jsonl) | completed | True | — | list_files × 1, read_file × 1 | [вывод](trials/find_definition/B1/check.txt) |
| find_definition | [A2](trials/find_definition/A2/events.jsonl) | completed | True | — | list_files × 1, read_file × 1 | [вывод](trials/find_definition/A2/check.txt) |
| find_definition | [B2](trials/find_definition/B2/events.jsonl) | completed | True | — | list_files × 1, read_file × 1 | [вывод](trials/find_definition/B2/check.txt) |
| find_definition | [A3](trials/find_definition/A3/events.jsonl) | completed | True | — | list_files × 1, read_file × 1 | [вывод](trials/find_definition/A3/check.txt) |
| find_definition | [B3](trials/find_definition/B3/events.jsonl) | completed | False | — | — | [вывод](trials/find_definition/B3/check.txt) |
