# Инструкция по запуску «Практикума ИИ»

## Запуск на macOS

Приложению нужен Python 3.11 или новее. Сервер использует стандартную библиотеку. Node.js и Playwright нужны только для отдельных испытаний. Для подготовки окружения при первой установке выполните `python3 -m venv .venv` из папки проекта.

```bash
cd ~/Desktop/AI-Assistant-Tutor
.venv/bin/python -m app.main
```

Откройте в Chrome [главную страницу приложения](http://127.0.0.1:8765). Остановить сервер можно клавишами Ctrl+C в терминале. При следующем запуске с той же базой проекты откроются с сохранённого состояния. По умолчанию используется `data/projects.sqlite3`.

Для демонстрации на отдельной базе выберите новый путь и отдельный порт. Например,

```bash
.venv/bin/python -m app.main --db /tmp/praktikum-defense-demo.sqlite3 --port 8766
```

В этом случае откройте [отдельный экземпляр приложения](http://127.0.0.1:8766). Существующий файл по указанному пути будет открыт повторно. Личные проекты останутся в рабочей базе.

Демонстрационная SQLite содержит два готовых проекта, о комнатных растениях и репетициях на гитаре. Она хранится отдельно от рабочей базы. После входа в macOS откройте новый терминал и запустите приложение с временной копией демонстрационной базы.

```bash
cd ~/Desktop/AI-Assistant-Tutor
demo_dir=$(mktemp -d /tmp/praktikum-defense.XXXXXXXX)
cp coursework_materials/demo/defense.sqlite3 "$demo_dir/defense.sqlite3"
.venv/bin/python -m app.main --db "$demo_dir/defense.sqlite3" --port 8766
```

Откройте [локальное приложение на порту 8766](http://127.0.0.1:8766). В списке выберите проект. Для повторного показа сохранённого состояния запускайте сервер с тем же путём к копии. Открытие проекта, просмотр истории и экспорт не вызывают генерацию. В ZIP доступны снимки и выгрузки обоих проектов. [Итоговые материалы и протокол запуска](test_results/dialogue_revision/live_acceptance/handoff-report/report.md)

## Университетская YandexGPT

Уже настроенный файл `.env` сохраните. На другой машине скопируйте безопасный шаблон `.env.example` в `.env`, укажите университетский ключ в `LLM_API_KEY` и замените `YOUR_FOLDER_ID` идентификатором университетского каталога. Параметры из окружения процесса имеют приоритет над файлом. После изменения настроек перезапустите сервер.

```dotenv
LLM_API_KEY=
LLM_BASE_URL=https://ai.api.cloud.yandex.net/v1
LLM_MODEL=gpt://YOUR_FOLDER_ID/yandexgpt/latest
LLM_TEMPERATURE=0.2
LLM_TIMEOUT=25
```

Храните файл `.env` локально. При наличии API-конфигурации чат и содержательная проверка могут отправлять тарифицируемые запросы. Для бесплатной проверки запуска достаточно открыть «Настройки» и увидеть выбранную модель. Это проверяет чтение настроек. Состояние ключа, квоты и сервиса подтверждает только обращение к поставщику.

## Бесплатная регрессия

```bash
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -v
node --test tests/*.cjs
```

Для отдельной браузерной проверки установите версию Playwright из `requirements-browser.txt`. Команды ниже используют установленный Chrome, учебные ответы и временные базы.

```bash
.venv/bin/python -m pip install -r requirements-browser.txt
.venv/bin/python -m experiments.browser_check --channel chrome --out /tmp/praktikum-browser
.venv/bin/python -m experiments.mentor_acceptance_browser --out /tmp/praktikum-mentor
```

Подробности испытаний приведены в [заключительном техническом отчёте](test_results/technical_final/report.md).
