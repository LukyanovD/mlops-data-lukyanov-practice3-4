# Практики 3 и 4 по MLOps

[Репозиторий проекта](https://github.com/LukyanovD/mlops-data-lukyanov-practice3-4)

## Версии данных

### Окружение

Работа выполнена в Windows. Версии инструментов:

| Инструмент | Версия |
|---|---|
| Python | 3.12.7 |
| DVC | 3.67.1 |
| ClearML | 2.4.1 |
| scikit-learn | 1.10.0 |
| pandas | 3.1.2 |

Проверка `python -m pip check` завершилась с результатом `No broken requirements found.` Исходный Iris дважды сгенерирован в режиме `base`. SHA-256 файла при повторной генерации совпал.

### Git и DVC

| Состояние данных | Коммит | Тег или ветка |
|---|---|---|
| Исходный Iris | `30b8eb8` | `data-v1` |
| Исходный Iris и Wine | `2b2f5cc` | `feature/wine` |
| Iris с вычисляемыми признаками | `f957c51` | `feature/iris-features` до слияния |
| Iris с вычисляемыми признаками и Wine | `4869c6f` | Коммит слияния в истории `main` |

| Состояние | Хэш каталога из `data.dvc` | SHA-256 файла `data.dvc` |
|---|---|---|
| `data-v1` | `eb3425236c210bed53327b6c5e01b919.dir` | `6c3db78a820b203099cc5ac556523d4f853104f58de337be42619d9e456d1546` |
| После слияния | `6824bfe7cc9a875ae258ae7d6c627f74.dir` | `8fad80a9c0bbff51c10bd7bcf25ee0c663bd0a4a92676273b327f8dbf25e7778` |

Для DVC настроен remote `storage` в локальной директории `mlops-data-lukyanov-dvc-storage` рядом с репозиторием. После отправки базовой версии `dvc status -c` подтвердил синхронизацию кеша и remote.

При переключении с `feature/wine` на `main` команда `dvc checkout` убрала `wine.csv` и восстановила исходный Iris. Слияние веток автоматически объединило изменения `data.dvc`. У коммита слияния `4869c6f` два родителя — `f957c51` и `2b2f5cc`. Итоговая версия отправлена в DVC remote.

В новом клоне команда `dvc pull` вывела `3 files fetched and 2 files added`. Проверка `python check_data.py merged` показала те же столбцы, размеры и SHA-256, что и в отдельных ветках:

| Итоговый файл | Форма | SHA-256 |
|---|---|---|
| `data/iris.csv` | `(150, 7)` | `9fdb1333d90de47e21dc6b33b1ae5391d0ca0ef1b4dce4ec51ef039f3ed680f0` |
| `data/wine.csv` | `(178, 14)` | `724d80b05e39c7a72fe7631de59583c764049137f9d7089b01b5460e212c75c0` |

В обоих файлах 0 пропусков. Проверка вычисляемых признаков `sepal_area` и `petal_area` прошла.

### ClearML Dataset

Проект `MIIT/MLOps/practice_3/lukyanov`, имя набора `sklearn-tabular-lukyanov`. Три версии финализированы и скачаны по точным ID в отдельные директории.

- `BASE_ID` — `25f4bac0e3c444da9d834623c332d9d6`
- `WINE_ID` — `0f056aee305d418082bb8b49e903b64f`
- `IRIS_FEATURES_ID` — `84de0cba74c846b792e1819698d1cf36`
- `WINE_SHA256` — `724d80b05e39c7a72fe7631de59583c764049137f9d7089b01b5460e212c75c0`

Граф зависимостей:

```text
1.0.0 (BASE_ID)
├── 1.1.0 (WINE_ID)
└── 2.0.0 (IRIS_FEATURES_ID)
```

| Версия | Родитель | Полный состав | Added | Modified | Removed |
|---|---|---|---|---|---|
| `1.0.0` | — | `iris.csv` | `iris.csv` | — | — |
| `1.1.0` | `BASE_ID` | `iris.csv`, `wine.csv` | `wine.csv` | — | — |
| `2.0.0` | `BASE_ID` | `iris.csv` | — | `iris.csv` | — |

| Версия | Скачанный файл | Форма | SHA-256 |
|---|---|---|---|
| `1.0.0` | `iris.csv` | `(150, 5)` | `7d8c276f781bd47bc4abb6c9354cf6262f6d511bacb98cd445c4b8ebee86b5f7` |
| `1.1.0` | `iris.csv` | `(150, 5)` | `7d8c276f781bd47bc4abb6c9354cf6262f6d511bacb98cd445c4b8ebee86b5f7` |
| `1.1.0` | `wine.csv` | `(178, 14)` | `724d80b05e39c7a72fe7631de59583c764049137f9d7089b01b5460e212c75c0` |
| `2.0.0` | `iris.csv` | `(150, 7)` | `9fdb1333d90de47e21dc6b33b1ae5391d0ca0ef1b4dce4ec51ef039f3ed680f0` |

Столбцы скачанных таблиц в порядке записи:

- Iris в `1.0.0` и `1.1.0` — `sepal length (cm)`, `sepal width (cm)`, `petal length (cm)`, `petal width (cm)`, `target`.
- Iris в `2.0.0` — `sepal length (cm)`, `sepal width (cm)`, `petal length (cm)`, `petal width (cm)`, `target`, `sepal_area`, `petal_area`.
- Wine в `1.1.0` — `alcohol`, `malic_acid`, `ash`, `alcalinity_of_ash`, `magnesium`, `total_phenols`, `flavanoids`, `nonflavanoid_phenols`, `proanthocyanins`, `color_intensity`, `hue`, `od280/od315_of_diluted_wines`, `proline`, `target`.

SHA-256 `wine.csv` из ClearML `1.1.0` совпал с SHA-256 `wine.csv`, восстановленного через DVC в чистом клоне. Этот хэш записан как `WINE_SHA256`.

### Сравнение DVC и ClearML Dataset

| Критерий | DVC | ClearML Dataset |
|---|---|---|
| Идентификатор версии | Тег `data-v1` указывает на Git-коммит с конкретным `data.dvc` | Версия `1.1.0` получена по точному `WINE_ID` |
| Метаданные | История `data.dvc` сохранена в Git | Версии, родители и состав получены через ClearML SDK |
| Файлы | Объекты отправлены в локальный remote `storage` | CSV загружены в файловое хранилище ClearML |
| Дочерняя версия | Ветка `feature/wine` зафиксировала новое состояние через `dvc add data` | Версия `1.1.0` унаследовала Iris через `parent_datasets=[BASE_ID]` и добавила Wine |
| Переключение | После `git switch main` команда `dvc checkout` восстановила исходный Iris и убрала Wine | `Dataset.get(dataset_id=...)` выбрал нужную версию среди трёх |
| Восстановление на чистой машине | `dvc pull` в новом клоне получил оба CSV из remote | Все три версии скачаны по ID в пустые директории |
| Ветвление | Wine и признаки Iris добавлены в двух Git-ветках от базы | `1.1.0` и `2.0.0` имеют общего родителя `BASE_ID` |
| Слияние | DVC merge driver объединил изменения в итоговом `data.dvc` | В выполненном сценарии обе дочерние версии остались отдельными объектами. SDK позволяет указать несколько родителей |
| Связь с Git | Состояние данных выбирается вместе с Git-ревизией `data.dvc` | ClearML выдаёт собственные ID, которые записаны в отчёте |
| Доступность через UI | Состояние проверено командами DVC и чтением CSV | После создания SDK выдал ссылки на страницы Dataset в ClearML |

### Ответы на контрольные вопросы

1. **Что определяет версию данных в DVC?** Git-коммит выбирает конкретный `data.dvc`. Хэш каталога внутри него определяет отслеживаемое содержимое `data/`.
2. **Почему одного Git-коммита недостаточно без remote?** В Git есть метафайл с хэшем, а чистому клону нужны сами объекты каталога и CSV. Их восстановил `dvc pull` из `storage`.
3. **Чем Dataset version отличается от Dataset ID?** Version — номер для человека, например `1.1.0`. Dataset ID — уникальный идентификатор конкретной версии, который использован для скачивания.
4. **Что делает `finalize()`?** Фиксирует состав текущей версии. Для следующей версии вызывается `Dataset.create()`, который выдаёт новый ID.
5. **Как доказать, что `2.0.0` создана от базы?** У `IRIS_FEATURES_ID` в графе единственный родитель `BASE_ID`. `WINE_ID` среди предков отсутствует, а в составе скачанной версии только `iris.csv`.
6. **Что произойдёт без `dvc checkout` после `git switch`?** Git переключит `data.dvc`, а в рабочей папке могут остаться CSV предыдущей версии. `dvc checkout` приводит файлы в соответствие с выбранным метафайлом.
7. **Когда удобнее каждый инструмент?** DVC удобен для переключения и слияния версий данных вместе с кодом. ClearML Dataset удобен, когда скрипту обучения нужно получить конкретную версию по ID и связать её с результатами эксперимента.


## Эксперименты

### Окружение и данные

Использованы Python 3.12.7, MLflow 3.18.1, ClearML 2.4.1 и scikit-learn 1.10.0. Демонстрационный `experiments.ipynb` завершился сообщением `Notebook checks passed.`

Самостоятельная работа выполнена на `wine.csv` из финализированной версии ClearML Dataset `1.1.0`. Перед обучением SHA-256 скачанного файла совпал со значением из практики № 3.

- Dataset ID — `0f056aee305d418082bb8b49e903b64f`
- SHA-256 — `724d80b05e39c7a72fe7631de59583c764049137f9d7089b01b5460e212c75c0`
- MLflow Tracking URI — `sqlite:///mlflow.db`
- Experiment — `miit-mlops-practice-4-lukyanov`, ID `1`

Использован стратифицированный split с долями 60/20/20 и `random_state=42`. После округления получено 106 строк для train, 36 для validation и 36 для test. Все конфигурации использовали одни и те же train и validation.

### Сравнение запусков

Для Logistic Regression использован `Pipeline` со `StandardScaler`. Во всех трёх запусках `solver=lbfgs` и `max_iter=1000`. У всех шести конфигураций `random_state=42`. Таблица получена через `mlflow.search_runs` и отсортирована по validation `f1_weighted`.

| Run ID | Семейство | Основные параметры | Validation F1 weighted | Время обучения, с |
|---|---|---|---:|---:|
| `4d503316feb44443b759bcf6db132046` | Random Forest | `max_depth=8`, `n_estimators=200` | 0.972369 | 0.1522 |
| `43c19c086ff54ab496c99b5deb053285` | Random Forest | `max_depth=2`, `n_estimators=50` | 0.944833 | 0.0378 |
| `dba64993275b4b6980c390e308a55816` | Random Forest | `max_depth=4`, `n_estimators=100` | 0.944833 | 0.0662 |
| `36529169a2134793b0c606d203b2ff97` | Logistic Regression | `C=1.0` | 0.943525 | 0.0054 |
| `a2059c3b486245559e7828f638836e77` | Logistic Regression | `C=0.1` | 0.943525 | 0.0056 |
| `b9aeddfa19504cc5a7edd2ba302b73b7` | Logistic Regression | `C=0.01` | 0.915785 | 0.0121 |

### Выбор и проверка модели

Выбран Random Forest с `max_depth=8` и `n_estimators=200`. Он получил наивысший validation F1 weighted — `0.972369`. После выбора победителя один раз рассчитаны test-метрики и записаны в тот же run с префиксом `test_`.

Модель загружена по URI `runs:/4d503316feb44443b759bcf6db132046/model`. Она приняла test с исходными именами 13 признаков. Предсказания исходной и загруженной моделей совпали. Проверены signature и полнота логирования. Результат сохранён в [`verification.json`](verification.json) и прикреплён к run.

| Test-метрика | Значение |
|---|---:|
| `test_accuracy` | 0.944444 |
| `test_precision_weighted` | 0.949106 |
| `test_recall_weighted` | 0.944444 |
| `test_f1_weighted` | 0.943525 |

### Публикация в ClearML

- Проект — `MIIT/MLOps/practice_4/lukyanov`
- Task — `wine-best-model`, ID `fcbfc5ad5e0d4510ad488cce16e1e1f2`
- OutputModel — `wine-random-forest`, ID `50dc5306ed8e457e9c33c3a2e25bc0f6`, статус `Published`

В Task сохранены параметры победителя, validation- и test-метрики, идентификаторы MLflow и ClearML, SHA-256 данных, таблица сравнения, файл модели и результат проверки.

### Запуск в чистом окружении

Требуется Python 3.12. Перед запуском SDK ClearML должен быть подключён к workspace с указанным Dataset ID.

```powershell
poetry install
poetry run python run_experiments.py --tracking-uri sqlite:///mlflow.db --dataset-id 0f056aee305d418082bb8b49e903b64f --sha256 724d80b05e39c7a72fe7631de59583c764049137f9d7089b01b5460e212c75c0
```