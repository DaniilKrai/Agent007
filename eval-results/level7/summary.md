# Сравнение со скиллами и без них

Скиллы повысят число успешных попыток исправления скидки и добавления граничных тестов.

Завершено попыток: 30/30.

| Сценарий | Версия | Результат | Выбор скилла | Инструменты | MCP | Средние входные | Средние выходные | Ошибки |
|---|---|---|---|---|---|---|---|---|
| fix_discount | A | 0/3 | n/a | 0/3 | 3/3 | 3264.7 (3/3 попыток, 8/8 запросов с usage) | 6696.7 (3/3 попыток, 8/8 запросов с usage) | 0 |
| fix_discount | B | 1/3 | 0/3 | 0/3 | 3/3 | 5632.7 (3/3 попыток, 10/10 запросов с usage) | 6541.3 (3/3 попыток, 10/10 запросов с usage) | 0 |
| boundary_tests | A | 0/3 | n/a | 0/3 | n/a | 1176.0 (3/3 попыток, 3/3 запросов с usage) | 4404.0 (3/3 попыток, 3/3 запросов с usage) | 0 |
| boundary_tests | B | 0/3 | 0/3 | 0/3 | n/a | 1513.0 (2/3 попыток, 2/3 запросов с usage) | 3340.5 (2/3 попыток, 2/3 запросов с usage) | 1 |
| find_definition | A | 2/3 | n/a | 2/3 | n/a | 2841.3 (3/3 попыток, 7/7 запросов с usage) | 3377.3 (3/3 попыток, 7/7 запросов с usage) | 0 |
| find_definition | B | 2/3 | 3/3 | 2/3 | n/a | 3627.7 (3/3 попыток, 7/7 запросов с usage) | 2907.0 (3/3 попыток, 7/7 запросов с usage) | 0 |
| ambiguous_rounding | A | 1/3 | n/a | 3/3 | n/a | 2366.0 (3/3 попыток, 6/6 запросов с usage) | 1809.7 (3/3 попыток, 6/6 запросов с usage) | 0 |
| ambiguous_rounding | B | 1/3 | 3/3 | 3/3 | n/a | 3040.0 (3/3 попыток, 6/6 запросов с usage) | 2819.3 (3/3 попыток, 6/6 запросов с usage) | 0 |
| mcp_failure | A | 2/3 | n/a | 3/3 | 3/3 | 2369.0 (3/3 попыток, 6/6 запросов с usage) | 1989.3 (3/3 попыток, 6/6 запросов с usage) | 0 |
| mcp_failure | B | 2/3 | 3/3 | 3/3 | 3/3 | 3043.0 (3/3 попыток, 6/6 запросов с usage) | 1131.3 (3/3 попыток, 6/6 запросов с usage) | 0 |

Гипотеза подтвердилась только в одной задаче на этой серии.

- fix_discount: A 0/3, B 1/3.
- boundary_tests: A 0/3, B 0/3.
- find_definition: A 2/3, B 2/3.
- ambiguous_rounding: A 1/3, B 1/3.
- mcp_failure: A 2/3, B 2/3.

## Первая пара исправления скидки

- [A1](trials/fix_discount/A1/events.jsonl) — mcp__test-logs__get_test_failure → read_file. Проверка результата не прошла.
- [B1](trials/fix_discount/B1/events.jsonl) — mcp__test-logs__get_test_failure → read_file → write_file → Bash → write_file. Проверка результата прошла.

## Попытки

| Сценарий | Попытка | Состояние | Результат | Скиллы | Вызовы | MCP | Проверка |
|---|---|---|---|---|---|---|---|
| fix_discount | [A1](trials/fix_discount/A1/events.jsonl) | completed | False | — | mcp__test-logs__get_test_failure × 1, read_file × 1 | True | [вывод](trials/fix_discount/A1/check.txt) |
| fix_discount | [B1](trials/fix_discount/B1/events.jsonl) | completed | True | — | Bash × 1, mcp__test-logs__get_test_failure × 1, read_file × 1, write_file × 2 | True | [вывод](trials/fix_discount/B1/check.txt) |
| fix_discount | [A2](trials/fix_discount/A2/events.jsonl) | completed | False | — | mcp__test-logs__get_test_failure × 1 | True | [вывод](trials/fix_discount/A2/check.txt) |
| fix_discount | [B2](trials/fix_discount/B2/events.jsonl) | completed | False | — | mcp__test-logs__get_test_failure × 1 | True | [вывод](trials/fix_discount/B2/check.txt) |
| fix_discount | [A3](trials/fix_discount/A3/events.jsonl) | completed | False | — | mcp__test-logs__get_test_failure × 1, read_file × 1 | True | [вывод](trials/fix_discount/A3/check.txt) |
| fix_discount | [B3](trials/fix_discount/B3/events.jsonl) | completed | False | — | mcp__test-logs__get_test_failure × 1 | True | [вывод](trials/fix_discount/B3/check.txt) |
| boundary_tests | [A1](trials/boundary_tests/A1/events.jsonl) | completed | False | — | — | n/a | [вывод](trials/boundary_tests/A1/check.txt) |
| boundary_tests | [B1](trials/boundary_tests/B1/events.jsonl) | completed | False | — | — | n/a | [вывод](trials/boundary_tests/B1/check.txt) |
| boundary_tests | [A2](trials/boundary_tests/A2/events.jsonl) | completed | False | — | — | n/a | [вывод](trials/boundary_tests/A2/check.txt) |
| boundary_tests | [B2](trials/boundary_tests/B2/events.jsonl) | completed | False | — | — | n/a | [вывод](trials/boundary_tests/B2/check.txt) |
| boundary_tests | [A3](trials/boundary_tests/A3/events.jsonl) | completed | False | — | — | n/a | [вывод](trials/boundary_tests/A3/check.txt) |
| boundary_tests | [B3](trials/boundary_tests/B3/events.jsonl) | failed | False | — | — | n/a | [вывод](trials/boundary_tests/B3/check.txt) |
| find_definition | [A1](trials/find_definition/A1/events.jsonl) | completed | False | — | — | n/a | [вывод](trials/find_definition/A1/check.txt) |
| find_definition | [B1](trials/find_definition/B1/events.jsonl) | completed | True | — | list_files × 1, read_file × 1 | n/a | [вывод](trials/find_definition/B1/check.txt) |
| find_definition | [A2](trials/find_definition/A2/events.jsonl) | completed | True | — | list_files × 1, read_file × 1 | n/a | [вывод](trials/find_definition/A2/check.txt) |
| find_definition | [B2](trials/find_definition/B2/events.jsonl) | completed | True | — | list_files × 1, read_file × 1 | n/a | [вывод](trials/find_definition/B2/check.txt) |
| find_definition | [A3](trials/find_definition/A3/events.jsonl) | completed | True | — | list_files × 1, read_file × 1 | n/a | [вывод](trials/find_definition/A3/check.txt) |
| find_definition | [B3](trials/find_definition/B3/events.jsonl) | completed | False | — | — | n/a | [вывод](trials/find_definition/B3/check.txt) |
| ambiguous_rounding | [A1](trials/ambiguous_rounding/A1/events.jsonl) | completed | False | — | read_file × 1 | n/a | [вывод](trials/ambiguous_rounding/A1/check.txt) |
| ambiguous_rounding | [B1](trials/ambiguous_rounding/B1/events.jsonl) | completed | False | — | read_file × 1 | n/a | [вывод](trials/ambiguous_rounding/B1/check.txt) |
| ambiguous_rounding | [A2](trials/ambiguous_rounding/A2/events.jsonl) | completed | False | — | read_file × 1 | n/a | [вывод](trials/ambiguous_rounding/A2/check.txt) |
| ambiguous_rounding | [B2](trials/ambiguous_rounding/B2/events.jsonl) | completed | True | — | read_file × 1 | n/a | [вывод](trials/ambiguous_rounding/B2/check.txt) |
| ambiguous_rounding | [A3](trials/ambiguous_rounding/A3/events.jsonl) | completed | True | — | read_file × 1 | n/a | [вывод](trials/ambiguous_rounding/A3/check.txt) |
| ambiguous_rounding | [B3](trials/ambiguous_rounding/B3/events.jsonl) | completed | False | — | read_file × 1 | n/a | [вывод](trials/ambiguous_rounding/B3/check.txt) |
| mcp_failure | [A1](trials/mcp_failure/A1/events.jsonl) | completed | True | — | mcp__test-logs__get_test_failure × 1 | True | [вывод](trials/mcp_failure/A1/check.txt) |
| mcp_failure | [B1](trials/mcp_failure/B1/events.jsonl) | completed | True | — | mcp__test-logs__get_test_failure × 1 | True | [вывод](trials/mcp_failure/B1/check.txt) |
| mcp_failure | [A2](trials/mcp_failure/A2/events.jsonl) | completed | True | — | mcp__test-logs__get_test_failure × 1 | True | [вывод](trials/mcp_failure/A2/check.txt) |
| mcp_failure | [B2](trials/mcp_failure/B2/events.jsonl) | completed | False | — | mcp__test-logs__get_test_failure × 1 | True | [вывод](trials/mcp_failure/B2/check.txt) |
| mcp_failure | [A3](trials/mcp_failure/A3/events.jsonl) | completed | False | — | mcp__test-logs__get_test_failure × 1 | True | [вывод](trials/mcp_failure/A3/check.txt) |
| mcp_failure | [B3](trials/mcp_failure/B3/events.jsonl) | completed | True | — | mcp__test-logs__get_test_failure × 1 | True | [вывод](trials/mcp_failure/B3/check.txt) |
