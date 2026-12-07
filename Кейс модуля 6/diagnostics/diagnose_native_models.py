"""Run implicit and LightFM native smoke tests in child Python processes.

Run only after activating movie-recommender with Conda. The parent captures
each child's stdout/stderr and return code so a native Windows failure cannot
terminate the caller or Streamlit process.
"""

from __future__ import annotations

import argparse
import faulthandler
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


EXPECTED_PREFIX = Path(
    os.environ.get("MOVIE_RECOMMENDER_PREFIX", r"C:\Users\Elizar\.conda\envs\movie-recommender")
).resolve()
REPORT_PATH = Path(__file__).with_name("runtime-report.json")


def worker(kind: str) -> int:
    faulthandler.enable()
    def stage(name: str) -> None:
        print(f"STAGE: {name}", flush=True)

    try:
        stage("environment")
        print(f"python={Path(sys.executable).resolve()}", flush=True)
        print(f"prefix={Path(sys.prefix).resolve()}", flush=True)
        print(f"CONDA_PREFIX={os.environ.get('CONDA_PREFIX')}", flush=True)
        print(f"CONDA_DEFAULT_ENV={os.environ.get('CONDA_DEFAULT_ENV')}", flush=True)
        print(f"CONDA_SHLVL={os.environ.get('CONDA_SHLVL')}", flush=True)
        if Path(sys.prefix).resolve() != EXPECTED_PREFIX:
            raise RuntimeError(f"Ожидался Conda prefix {EXPECTED_PREFIX}, получен {sys.prefix}")
        if kind != "threadpool" and Path(os.environ.get("CONDA_PREFIX", "")).resolve() != EXPECTED_PREFIX:
            raise RuntimeError("Процесс не запущен с активированным movie-recommender")

        stage("imports")
        import numpy as np
        import scipy
        from scipy.sparse import csr_matrix
        import threadpoolctl

        package_versions = {
            name: metadata.version(dist)
            for name, dist in {
                "numpy": "numpy", "scipy": "scipy", "scikit-learn": "scikit-learn",
                "implicit": "implicit", "lightfm": "lightfm", "threadpoolctl": "threadpoolctl",
            }.items()
        }
        print("versions=" + json.dumps(package_versions, sort_keys=True), flush=True)
        pools = threadpoolctl.threadpool_info()
        print("threadpools=" + json.dumps(pools, sort_keys=True), flush=True)
        for pool in pools:
            if pool.get("user_api") == "blas" and pool.get("num_threads", 1) != 1:
                raise RuntimeError(f"BLAS использует больше одного потока: {pool}")

        rows = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4], dtype=np.int32)
        cols = np.array([0, 1, 4, 1, 2, 2, 3, 3, 4, 5, 0, 5], dtype=np.int32)
        values = np.ones(len(rows), dtype=np.float32)
        interactions = csr_matrix((values, (rows, cols)), shape=(5, 7), dtype=np.float32)
        print(f"matrix_shape={interactions.shape} nnz={interactions.nnz}", flush=True)

        if kind == "implicit":
            stage("model_creation")
            from implicit.cpu.als import AlternatingLeastSquares

            model = AlternatingLeastSquares(
                factors=4, regularization=0.1, iterations=3, num_threads=1, random_state=17
            )
            print(f"model={type(model).__module__}.{type(model).__name__}; device=CPU; num_threads=1", flush=True)
            stage("fit")
            model.fit(interactions, show_progress=False)
            print(f"user_factors_shape={model.user_factors.shape}; item_factors_shape={model.item_factors.shape}", flush=True)
            stage("recommend")
            item_ids, scores = model.recommend(
                0, interactions[0], N=3, filter_already_liked_items=True
            )
            if not len(item_ids) or any(int(item) in set(interactions[0].indices) for item in item_ids):
                raise RuntimeError("ALS вернул пустой список или уже известный пользователю объект")
            print(f"recommended_item_ids={item_ids.tolist()}; scores={scores.tolist()}", flush=True)
        elif kind in {"lightfm", "lightfm-no-features", "lightfm-logistic", "lightfm-warp-ms1"}:
            stage("features_and_model_creation")
            from lightfm import LightFM
            from lightfm.data import Dataset

            # Чуть крупнее toy ALS матрицы: WARP должен иметь достаточно
            # кандидатов для negative sampling, но всего 20×100 объектов.
            rng = np.random.default_rng(17)
            n_users, n_items = 20, 100
            pairs = [
                (user_id, int(item_id))
                for user_id in range(n_users)
                for item_id in rng.choice(n_items, size=8, replace=False)
            ]
            dataset = Dataset()
            genre_names = [f"genre_{index}" for index in range(5)]
            dataset.fit(
                users=range(n_users),
                items=range(n_items),
                item_features=genre_names,
            )
            interactions, _ = dataset.build_interactions(pairs)
            feature_rows = [
                (item_id, [genre_names[item_id % 5], genre_names[(item_id + 2) % 5]])
                for item_id in range(n_items)
            ]
            item_features = dataset.build_item_features(feature_rows, normalize=False)
            print(f"warp_matrix_shape={interactions.shape}; nnz={interactions.nnz}; feature_shape={item_features.shape}", flush=True)
            loss = "logistic" if kind == "lightfm-logistic" else "warp"
            max_sampled = 1 if kind == "lightfm-warp-ms1" else 10
            model = LightFM(no_components=4, loss=loss, random_state=17, max_sampled=max_sampled)
            print(f"model={type(model).__module__}.{type(model).__name__}; loss={loss}; num_threads=1", flush=True)
            stage("fit")
            model.fit(
                interactions.tocoo(),
                item_features=item_features if kind == "lightfm" else None,
                epochs=3,
                num_threads=1,
                verbose=False,
            )
            print(f"embedding_shape={model.item_embeddings.shape}", flush=True)
            stage("predict")
            scores = model.predict(
                0, np.arange(interactions.shape[1]),
                item_features=item_features if kind == "lightfm" else None,
                num_threads=1,
            )
            if scores.shape != (interactions.shape[1],) or not np.isfinite(scores).all():
                raise RuntimeError("LightFM вернул неверную форму или нечисловые прогнозы")
            ranked = np.argsort(-scores, kind="stable")[:3]
            print(f"prediction_count={len(scores)}; top_item_ids={ranked.tolist()}; top_scores={scores[ranked].tolist()}", flush=True)
        elif kind == "threadpool":
            # Контрольный режим используется только родительским запуском без
            # conda activate, чтобы сравнить DLL resolution до/после активации.
            stage("threadpool_control")
            print("threadpools=" + json.dumps(threadpoolctl.threadpool_info(), sort_keys=True), flush=True)
        else:
            raise ValueError(f"Неизвестный worker: {kind}")

        stage("success")
        return 0
    except BaseException as error:
        print(f"PYTHON_EXCEPTION: {type(error).__name__}: {error}", flush=True)
        traceback.print_exc()
        return 2


def run_child(kind: str, env: dict[str, str]) -> dict:
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", kind]
    completed = subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return {
        "command": command,
        "return_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["threadpool", "implicit", "lightfm", "lightfm-no-features", "lightfm-logistic", "lightfm-warp-ms1"])
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)

    prefix = Path(sys.prefix).resolve()
    if prefix != EXPECTED_PREFIX or Path(os.environ.get("CONDA_PREFIX", "")).resolve() != EXPECTED_PREFIX:
        print("ОШИБКА: сначала активируйте Conda-окружение movie-recommender.", file=sys.stderr)
        return 3

    # Те же файлы Python и пакетов, но без Conda DLL search path — контроль,
    # позволяющий подтвердить/опровергнуть влияние активации.
    inactive_env = os.environ.copy()
    for key in list(inactive_env):
        if key.startswith("CONDA_"):
            inactive_env.pop(key, None)
    prefix_text = str(EXPECTED_PREFIX).lower()
    inactive_env["PATH"] = os.pathsep.join(
        part for part in inactive_env.get("PATH", "").split(os.pathsep)
        if prefix_text not in part.lower()
    )
    report = {
        "python": str(Path(sys.executable).resolve()),
        "prefix": str(prefix),
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "python_bits": 64 if sys.maxsize > 2**32 else 32,
        "thread_environment": {key: os.environ.get(key) for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "versions": {},
        "probes": {},
    }
    for package in ("numpy", "scipy", "scikit-learn", "implicit", "lightfm", "threadpoolctl"):
        report["versions"][package] = metadata.version(package)

    report["probes"]["without_conda_activation"] = run_child("threadpool", inactive_env)
    for kind in ("implicit", "lightfm"):
        report["probes"][kind] = run_child(kind, os.environ.copy())
    report["probes"]["lightfm_warp_no_features"] = run_child("lightfm-no-features", os.environ.copy())
    report["probes"]["lightfm_logistic_control"] = run_child("lightfm-logistic", os.environ.copy())
    report["probes"]["lightfm_warp_max_sampled_1"] = run_child("lightfm-warp-ms1", os.environ.copy())

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, result in report["probes"].items():
        print(f"=== {name} (exit={result['return_code']}) ===")
        print(result["stdout"], end="")
        if result["stderr"]:
            print("STDERR:")
            print(result["stderr"], end="")
    print(f"REPORT: {REPORT_PATH}")
    return 0 if all(report["probes"][name]["return_code"] == 0 for name in ("implicit", "lightfm", "lightfm_warp_no_features", "lightfm_logistic_control", "lightfm_warp_max_sampled_1")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
