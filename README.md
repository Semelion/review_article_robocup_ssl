# Алгоритмы выбора передачи мяча в команде роботов RoboCup SSL

[![Build](https://github.com/Semelion/review_article_robocup_ssl/actions/workflows/build.yml/badge.svg)](https://github.com/Semelion/review_article_robocup_ssl/actions/workflows/build.yml)

Аналитический обзор алгоритмов выбора передачи мяча в RoboCup Small Size League и их сравнение в симуляторе grSim.

Структура статьи:

- введение (контур управления командой SSL, понятие передачи, источники);
- постановка задачи (кандидат передачи, условие своевременного приёма, запас времени);
- классификация алгоритмов по способу построения множества кандидатов;
- анализ алгоритмов: три воспроизводимые модели (ZJUNlict 2019, TIGERs 2025, RobôCIn 2026) и краткий обзор остальных;
- предлагаемая модификация;
- методика тестирования в grSim (сценарии, определение исхода по системе зрения, показатели, статистика);
- результаты сравнения: 480 розыгрышей, 4 варианта, 8 сценариев;
- заключение и список литературы.

## Основные файлы

| Путь | Назначение |
|---|---|
| `article.tex` | Текст обзорной статьи |
| `misisarticle.cls` | LaTeX-класс оформления |
| `figures/` | Рисунки статьи и таблица результатов (`res_table.tex`) |
| `experiment/` | Код стенда, сценарии и сводные результаты опытов |
| `example/` | Исходный пример вёрстки |
| `.github/workflows/build.yml` | Автоматическая сборка PDF |
| `Makefile` | Команды локальной сборки |

## Автоматическая сборка PDF

GitHub Actions запускает сборку при каждом коммите в репозиторий, при создании или обновлении pull request, а также вручную через кнопку **Run workflow**.

Workflow выполняет следующие действия:

1. проверяет наличие Times New Roman и Courier New;
2. собирает `article.tex` с помощью Tectonic;
3. собирает контрольный пример из каталога `example/`;
4. публикует готовые `article.pdf` и `example.pdf` в разделе **Artifacts** соответствующего запуска.

Готовый PDF не хранится в Git: его можно скачать на странице [GitHub Actions](https://github.com/Semelion/review_article_robocup_ssl/actions) после успешного запуска.

## Локальная сборка

Требуется XeLaTeX или Tectonic.

```bash
make article
```

Результат будет записан в `build/article.pdf`.

Для одновременной сборки статьи и контрольного примера:

```bash
make all
```

## Основа оформления

LaTeX-класс и пример вёрстки основаны на проекте [sadekovlar/misis-article-latex](https://github.com/sadekovlar/misis-article-latex). Класс `misisarticle.cls` распространяется на условиях LPPL 1.3c; текст лицензии находится в `LICENSE`.
