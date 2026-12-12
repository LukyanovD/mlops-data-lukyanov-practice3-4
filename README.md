# MLOps — практики 3 и 4

Практика 3 посвящена версионированию данных с DVC и ClearML.
Практика 4 посвящена управлению экспериментами с MLflow и ClearML.

## Восстановление окружения

Требуется Python 3.12. После клонирования репозитория выполните из его корня:

```powershell
poetry install
poetry run python --version
poetry run python -m pip check
```

## Практика 3. Восстановление данных

Для `dvc pull` нужен каталог локального remote `mlops-data-lukyanov-dvc-storage` рядом с папкой клона. Если хранилище находится в другом месте, укажите его путь командой `poetry run dvc remote modify --local storage url "ПУТЬ"`.

```powershell
poetry run dvc pull
poetry run python check_data.py merged
```

Идентификаторы версий ClearML, хэши и результаты восстановления приведены в [REPORT.md](REPORT.md).

## Практика 4. Запуск экспериментов

Подключите SDK к workspace ClearML с доступом к Dataset из отчёта. Если SDK ещё не настроен, выполните `poetry run clearml-init`.

```powershell
poetry run python run_experiments.py --tracking-uri sqlite:///mlflow.db --dataset-id 0f056aee305d418082bb8b49e903b64f --sha256 724d80b05e39c7a72fe7631de59583c764049137f9d7089b01b5460e212c75c0
```

Скрипт создаёт шесть runs и сохраняет `comparison.csv` и `verification.json`. Повторный запуск добавляет runs в тот же experiment. Для публикации проверенного победителя из текущего запуска:

```powershell
poetry run python run_experiments.py --tracking-uri sqlite:///mlflow.db --publish-clearml
```

## Просмотр MLflow

Из корня проекта запустите:

```powershell
poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Откройте `http://127.0.0.1:5000` и выберите experiment `miit-mlops-practice-4-lukyanov`.