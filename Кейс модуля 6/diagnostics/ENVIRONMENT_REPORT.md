# Отчёт по окружению и нативным моделям

## Итог

Первоначальная ошибка implicit `0xc06d007f` устранена: она возникала при прямом запуске Python без активации Conda, когда загрузчик Windows не находил `mkl_rt.3.dll` в `%CONDA_PREFIX%\Library\bin`. Основное окружение переведено с MKL на conda-forge OpenBLAS pthreads. После изменения контрольный запуск без активации больше не падает; `run_app.bat` всё равно явно активирует целевое окружение.

Независимый сбой LightFM WARP остаётся. Обе версии Python, разные BLAS, исходные и пересобранные LightFM 1.17 приводят к нативной access violation `0xc0000005` во время `fit_warp` из `_run_epoch`. ALS работает. Второй этап разработки не начинался.

## Целевое окружение

- Имя: `movie-recommender`
- Python: 3.11.18, 64-bit AMD64
- Interpreter: `C:\Users\Elizar\.conda\envs\movie-recommender\python.exe`
- Conda: `C:\ProgramData\miniforge3`; все обязательные пакеты основного env имеют записи `conda-forge`, `pip check` сообщает `No broken requirements found`.
- NumPy 1.26.4; SciPy 1.17.1; scikit-learn 1.9.1; implicit 0.7.3; LightFM 1.17; threadpoolctl 3.8.0.
- pandas 3.0.6; Streamlit 1.67.0; Plotly 7.2.0; psutil 7.2.2; pytest 9.2.0; joblib 1.6.0.
- BLAS: OpenBLAS 0.3.34 pthreads; `threadpoolctl` показывает один BLAS поток.
- В окружении доступны `vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll` и зависимые runtime DLL.
- Все нужные библиотеки импортируются. LightFM сообщает штатное для Windows отсутствие OpenMP поддержки и использует один поток.

Перед первой модификацией сохранены снимки `environment-before-repair.yml`, `conda-explicit-before-repair.txt` и `pip-freeze-before-repair.txt`.

## Причина DLL ошибки и изменение BLAS

В исходном MKL окружении subprocess без Conda activation воспроизводил WinError `0xc06d007f` при запросе `threadpoolctl.threadpool_info()`: ошибка возникала в контроллере MKL при вызове `mkl_rt.3.dll`. С теми же файлами Python и библиотек после корректной активации Conda `mkl_rt.3.dll` успешно загружался из проектного окружения. Это подтверждает проблему DLL search path, а не ошибку импорта или отсутствующую VC Runtime.

При проверке загруженных DLL до ремонта были одновременно видны Intel OpenMP (`libiomp5md.dll` из MKL), LLVM OpenMP (`libomp.dll`) и Microsoft OpenMP (`vcomp140.dll`). Основной env переведён на OpenBLAS pthreads: пакет `mkl` удалён, solver убрал связанные конфликтующие компоненты. После замены `threadpoolctl` обнаруживает OpenBLAS с одним потоком; активный процесс показывает `vcomp140.dll`, а Intel/LLVM OpenMP DLL больше не загружены. `environment.yml` закрепляет `libblas=*=*openblas`.

Повторная диагностика подтверждает ALS с OpenBLAS, но WARP падал так же. Поэтому BLAS/OpenMP стек не является причиной ошибки WARP.

## Пробное обучение implicit ALS

Дочерний процесс получил CSR матрицу 5×7 с 12 наблюдаемыми взаимодействиями; CPU, `num_threads=1`, 4 factors, 3 iterations.

- Код завершения: 0.
- Факторы пользователей: (5, 4); фильмов: (7, 4).
- Для внутреннего user index 0 фактически получены item IDs `[5, 2, 6]`, оценки ALS `[0.1018887, 0.0032692, 0.0]`.
- Уже присутствовавшие взаимодействия отфильтрованы.

Это реальные результаты учебной диагностической матрицы, не рекомендации MovieLens.

## Пробное обучение LightFM

Дочерний процесс создал взаимодействия 20×100 с 160 положительными событиями, item feature matrix 100×105 и LightFM с WARP, 4 components, `num_threads=1`. Модель и входные матрицы построены успешно; падение происходит при вызове нативного WARP fit в `lightfm.py::_run_epoch`.

- Exit code: `3221225477` (`0xC0000005`, Windows access violation).
- Повторено с features и без features, `max_sampled=10` и `1`.
- LightFM `loss="logistic"` контроль завершает обучение и prediction: top toy item IDs `[0, 61, 39]`, scores `[0.5363543, 0.5360097, 0.5110574]`.
- Эти logistic значения — только контроль native predict и не подменяют результаты WARP.

Сбой проверен:

1. В основном Python 3.11.18 env с исходной conda-forge LightFM 1.17 сборкой на MKL.
2. В основном Python 3.11.18 env после перехода на OpenBLAS.
3. В изолированном Python 3.10.22 env на OpenBLAS.
4. В новых исходных LightFM 1.17 Cython 3.1.1 + MSVC x64 19.44.35230 сборках для Python 3.10 и 3.11, также с отключёнными compiler optimization flags.

Все WARP варианты завершились с тем же `0xc0000005`; logistic и ALS контроли проходят. Поэтому более точную причину, чем сбой внутри native WARP execution path на данном Windows runtime, доказать не удалось. Upstream issue reports содержат схожие сбои не-logistic loss; Cython rebuild вариант был проверен локально, но не решил проблему: [#706](https://github.com/lyst/lightfm/issues/706), [#709](https://github.com/lyst/lightfm/issues/709), [PR #710](https://github.com/lyst/lightfm/pull/710).

## Visual C++ build tools

По разрешению пользователя установлен официальный Visual Studio Build Tools 2022 C++ workload. Установщик Microsoft 17.14.45 и его SHA-256 прошли проверку winget. Установка теперь имеет `vswhere isComplete=True`; доступны MSVC x64 19.44.35230 и Windows SDK 10.0.26100. Это позволило провести сборку Cython-обновлённого LightFM source. Установка Cython в основном Conda env была только временной и затем удалена; conda-forge пакет LightFM 1.17 в рабочем env не заменялся.

## Приложение и тесты

- `run_app.bat` активирует `movie-recommender` перед запуском Streamlit.
- Headless запуск через `run_app.bat --server.headless true --server.port 8765` успешно поднял приложение на localhost; процесс затем остановлен.
- `python -m pip check`: без сломанных требований.
- `python -m pytest -q tests`: 9 passed.
- Глобальный Python 3.15 и окружение проекта по большим данным не изменялись.

## Артефакты

- `runtime-report.json` — subprocess результаты целевого Python 3.11 env после переключения на OpenBLAS.
- `compat-runtime-report.json`, `compat-runtime-console.txt` — Python 3.10 conda-forge env.
- `cython3-main-runtime-report.json` и `cython3-no-cflags-runtime-report.json` — пересобранный LightFM в Python 3.11 и Python 3.10.
- `diagnose_native_models.py` — воспроизводимый изолированный smoke test; exit codes и stderr сохраняются в JSON.
- `environment-before-repair.yml`, `conda-explicit-before-repair.txt`, `pip-freeze-before-repair.txt` — исходная конфигурация до изменений.
