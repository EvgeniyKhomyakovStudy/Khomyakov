from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from movie_recommender.analysis import dataset_summary, most_popular_movies, popular_genres, top_rated_movies
from movie_recommender.benchmark import (
    DEFAULT_LIGHTFM_CONFIG,
    save_experiment_results,
    train_and_compare,
)
from movie_recommender.collaborative import ImplicitALSRecommender, LightFMLogisticRecommender
from movie_recommender.content import ContentRecommender
from movie_recommender.data import load_movielens
from movie_recommender.evaluation import evaluate_simulated_cold_users
from movie_recommender.persistence import (
    json_safe,
    load_model_artifact,
    save_model_artifacts,
)
from movie_recommender.popularity import PopularityRecommender
from movie_recommender.resources import measure_call
from movie_recommender.splits import load_or_create_split, ratings_fingerprint


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "ml-latest-small"
SPLIT_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
MANUAL_MODEL_DIR = MODEL_DIR / "manual"
MODEL_NAMES = ["Popularity Baseline", "Content-Based Filtering", "implicit ALS", "LightFM Logistic"]
MODEL_LABELS = {
    "Popularity Baseline": "Популярность — базовый алгоритм",
    "Content-Based Filtering": "Контентная фильтрация",
    "implicit ALS": "Коллаборативная фильтрация — ALS",
    "LightFM Logistic": "Гибридная фильтрация — LightFM Logistic",
}
MODEL_PRINCIPLES = {
    "Popularity Baseline": "Ранжирует фильмы по числу положительных оценок в train.",
    "Content-Based Filtering": "Сравнивает профиль жанров по TF-IDF и косинусному сходству.",
    "implicit ALS": "Ранжирует фильмы по скрытым факторам, обученным на положительных сигналах.",
    "LightFM Logistic": "Объединяет sparse положительные/отрицательные сигналы, скрытые факторы, identity-признаки и жанры.",
}

st.set_page_config(page_title="Киносовет — MovieLens", page_icon="🎬", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1440px;}
      .movie-title {font-weight: 650; font-size: 1.05rem; line-height: 1.35; min-height: 2.8rem;}
      div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 14px;}
      [data-testid="stMetric"] {border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("🎬 Киносовет")
st.caption("Оценки — наблюдаемые действия пользователей, а не полная история просмотров. Все вычисления выполняются локально.")


@st.cache_resource(show_spinner="Загружаю каталог и хронологическое разбиение…")
def load_resources():
    data = load_movielens(DATA_DIR)
    split = load_or_create_split(data.ratings, SPLIT_DIR)
    train = split.loc[split["split"].eq("train")].copy()
    validation = split.loc[split["split"].eq("validation")].copy()
    test = split.loc[split["split"].eq("test")].copy()
    fingerprint = ratings_fingerprint(data.ratings)
    try:
        content, _ = load_model_artifact("Content-Based Filtering", MODEL_DIR,
                                         expected_dataset_fingerprint=fingerprint)
    except (FileNotFoundError, ValueError, json.JSONDecodeError):
        content = None
    try:
        popularity, _ = load_model_artifact("Popularity Baseline", MODEL_DIR,
                                            expected_dataset_fingerprint=fingerprint)
    except (FileNotFoundError, ValueError, json.JSONDecodeError):
        popularity = None
    return data, split, train, validation, test, content, popularity


@st.cache_resource(show_spinner="Загружаю сохранённые collaborative-модели…")
def load_collaborative_models(fingerprint: str):
    als, _ = load_model_artifact("implicit ALS", MODEL_DIR, expected_dataset_fingerprint=fingerprint)
    lightfm, _ = load_model_artifact("LightFM Logistic", MODEL_DIR,
                                    expected_dataset_fingerprint=fingerprint)
    return {"implicit ALS": als, "LightFM Logistic": lightfm}


def get_recommender(model_name: str, data, content, popularity):
    overrides = st.session_state.setdefault("model_overrides", {})
    if model_name in overrides:
        return overrides[model_name]
    if model_name == "Content-Based Filtering":
        if content is None:
            raise FileNotFoundError("Контентная модель ещё не обучена. Откройте управление моделями и запустите обучение.")
        return content
    if model_name == "Popularity Baseline":
        if popularity is None:
            raise FileNotFoundError("Базовая модель популярности ещё не обучена. Откройте управление моделями и запустите обучение.")
        return popularity
    return load_collaborative_models(ratings_fingerprint(data.ratings))[model_name]


def movie_rating_stats(ratings: pd.DataFrame) -> pd.DataFrame:
    """Агрегаты видимых рейтингов; не подменяют test-метрики эксперимента."""
    return ratings.groupby("movieId")["rating"].agg(
        mean_rating="mean", rating_count="count"
    ).reset_index()


def enrich_movies(frame: pd.DataFrame, rating_stats: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    result = frame.drop(columns=["mean_rating", "rating_count"], errors="ignore").merge(
        rating_stats, on="movieId", how="left", validate="many_to_one"
    )
    result["year"] = result["year"].astype("Int64")
    return result


def csv_download(frame: pd.DataFrame, filename: str, label: str, key: str) -> None:
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), filename,
                       "text/csv", key=key, use_container_width=False)


def render_movie_cards(
    frame: pd.DataFrame,
    rating_stats: pd.DataFrame,
    *,
    model_name: str | None = None,
    columns_per_row: int = 3,
    download_key: str | None = None,
    score_label: str = "Оценка модели",
) -> pd.DataFrame:
    if frame.empty:
        st.info("Подходящих фильмов пока нет.")
        return frame
    enriched = enrich_movies(frame, rating_stats)
    display = enriched.rename(columns={
        "rank": "Позиция", "title": "Название", "year": "Год", "genres": "Жанры",
        "mean_rating": "Средняя оценка", "rating_count": "Количество оценок",
        "relevance": "Релевантность модели", "explanation": "Причина рекомендации",
    })
    if download_key:
        csv_download(display, "rekomendatsii.csv", "⬇️ Скачать рекомендации CSV", download_key)
    columns = st.columns(columns_per_row)
    for position, row in enumerate(enriched.itertuples(index=False)):
        col = columns[position % columns_per_row]
        year = "Год неизвестен" if pd.isna(row.year) else str(int(row.year))
        genres = str(row.genres).replace("|", " · ")
        with col.container(border=True):
            st.markdown(f'<div class="movie-title">{escape(str(row.title))}</div>', unsafe_allow_html=True)
            st.caption(f"{year}  ·  {genres or 'Жанры не указаны'}")
            metric_cols = st.columns(2)
            metric_cols[0].metric("Оценка зрителей", "—" if pd.isna(row.mean_rating) else f"{row.mean_rating:.2f} / 5")
            metric_cols[1].metric("Оценок", 0 if pd.isna(row.rating_count) else int(row.rating_count))
            info_cols = st.columns(2)
            info_cols[0].metric("Место", int(row.rank))
            info_cols[1].metric(score_label, f"{float(row.relevance):.4f}")
            if model_name == "Content-Based Filtering" or model_name == "cold-start":
                explanation = getattr(row, "explanation", "")
                if explanation:
                    st.caption(str(explanation))
            elif model_name:
                st.caption(MODEL_PRINCIPLES[model_name])
    return display


def run_full_comparison(data, train, validation, test) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    models, metrics, tuning, training_resources = train_and_compare(
        data.movies, train, validation, test, data.user_to_index, data.movie_to_index,
        k=10, evaluation_ks=(5, 10, 20),
    )
    cold_metrics = evaluate_simulated_cold_users(
        models["Content-Based Filtering"], validation, test, ks=(5, 10, 20), onboarding_limit=3,
    )
    sample_user_id = int(train["userId"].value_counts().idxmax())
    rated = set(train.loc[train["userId"].eq(sample_user_id), "movieId"].astype(int))
    examples = {}
    for name, recommender in models.items():
        recs = recommender.recommend_for_user(sample_user_id, n=5)
        if rated.intersection(recs.get("movieId", pd.Series(dtype=int)).astype(int)):
            raise RuntimeError(f"Модель {name} вернула фильм из истории пользователя.")
        examples[name] = [
            {"movieId": int(r.movieId), "title": str(r.title), "year": None if pd.isna(r.year) else int(r.year),
             "genres": str(r.genres), "rank": int(r.rank), "relevance": float(r.relevance)}
            for r in recs.itertuples(index=False)
        ]
    metadata = {
        "dataset": "MovieLens Latest Small",
        "dataset_fingerprint": ratings_fingerprint(data.ratings),
        "method": "per-user chronological 70/15/15; LightFM tuning on validation, final warm metrics on test",
        "train_rows": int(len(train)), "validation_rows": int(len(validation)), "test_rows": int(len(test)),
        "split_parameters": json.loads((SPLIT_DIR / "split_boundaries.json").read_text(encoding="utf-8")),
        "positive_test_threshold": 4.0, "evaluation_ks": [5, 10, 20],
        "lightfm_initial_config": DEFAULT_LIGHTFM_CONFIG,
        "lightfm_selected_config": models["LightFM Logistic"].parameters,
        "implicit_als_config": models["implicit ALS"].parameters,
        "interaction_representation": {
            "LightFM Logistic": "rating >=4 => +1, <=2.5 => -1, 3/3.5 omitted; item identity + genres",
            "implicit ALS": "rating >=4 only; rating value as positive confidence, no explicit negatives",
        },
        "test_metrics_by_model": metrics.to_dict(orient="records"),
        "cold_start_protocol": "up to three earliest validation ratings, without user identity, evaluated on test positives",
        "cold_start_test_metrics": cold_metrics,
        "sample_user_id": sample_user_id, "sample_recommendations": examples,
        "training_resources": training_resources,
    }
    sizes, _ = save_model_artifacts(models, MODEL_DIR, metadata, data.user_to_index, data.movie_to_index)
    metrics["model_artifact_size_bytes"] = metrics["model"].map(sizes).fillna(0).astype("int64")
    result_paths = save_experiment_results(SPLIT_DIR, metrics, tuning, metadata)
    pd.DataFrame([cold_metrics]).to_csv(SPLIT_DIR / "cold_start_test.csv", index=False)
    for name, model in models.items():
        st.session_state.setdefault("model_overrides", {})[name] = model
    load_collaborative_models.clear()
    return metrics, tuning, metadata, {"paths": result_paths, "cold": cold_metrics}


def train_selected_model(model_name: str, config: dict[str, Any], data, train, validation, test):
    fingerprint = ratings_fingerprint(data.ratings)
    factories = {
        "Popularity Baseline": lambda: PopularityRecommender(
            data.movies, positive_threshold=config.get("positive_threshold", 4.0)
        ).fit(train),
        "Content-Based Filtering": lambda: ContentRecommender(data.movies).fit(train),
        "implicit ALS": lambda: ImplicitALSRecommender(
            data.movies, data.user_to_index, data.movie_to_index,
            factors=config["factors"], regularization=config["regularization"],
            iterations=config["iterations"], confidence_weight=config["confidence_weight"],
            num_threads=1, random_state=config["random_state"],
        ).fit(train),
        "LightFM Logistic": lambda: LightFMLogisticRecommender(
            data.movies, data.user_to_index, data.movie_to_index,
            no_components=config["no_components"], learning_rate=config["learning_rate"],
            item_alpha=config["item_alpha"], user_alpha=config["user_alpha"],
            epochs=config["epochs"], num_threads=1, random_state=config["random_state"],
        ).fit(train),
    }
    model, resources = measure_call(factories[model_name])
    parameters = getattr(model, "parameters", config)
    model.training_info = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_time_seconds": resources["duration_seconds"],
        "peak_rss_mb": resources["peak_rss_mb"],
        "parameters": json_safe(parameters),
    }
    split_meta_path = SPLIT_DIR / "split_boundaries.json"
    artifact_metadata = {
        "dataset": "MovieLens Latest Small", "dataset_fingerprint": fingerprint,
        "split_parameters": json.loads(split_meta_path.read_text(encoding="utf-8")),
        "model": model_name, "parameters": json_safe(parameters), "training_info": model.training_info,
    }
    sizes, manifest_path = save_model_artifacts(
        {model_name: model}, MANUAL_MODEL_DIR, artifact_metadata, data.user_to_index, data.movie_to_index,
    )
    settings_path = SPLIT_DIR / "training_settings.json"
    settings_path.write_text(json.dumps(json_safe(artifact_metadata), indent=2, ensure_ascii=False), encoding="utf-8")
    st.session_state.setdefault("model_overrides", {})[model_name] = model
    load_collaborative_models.clear()
    return model, resources, sizes[model_name], manifest_path, settings_path


def show_comparison(data, train, validation, test, rating_stats):
    st.subheader("Сравнение моделей")
    st.write("Модели используют один хронологический split, warm candidate pool и положительную test релевантность ≥ 4.0. Сигналы обучения отличаются и указаны в описании эксперимента.")
    result_path = SPLIT_DIR / "model_comparison_test.csv"
    metadata_path = SPLIT_DIR / "model_comparison_metadata.json"
    tuning_path = SPLIT_DIR / "lightfm_validation_tuning.csv"
    cold_path = SPLIT_DIR / "cold_start_test.csv"
    if result_path.exists() and metadata_path.exists():
        metrics = pd.read_csv(result_path)
        metrics_view = metrics.copy()
        metrics_view["model"] = metrics_view["model"].map(MODEL_LABELS).fillna(metrics_view["model"])
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        st.caption(f"Сохранённый результат · split fingerprint {str(metadata.get('dataset_fingerprint', ''))[:12]} · {metadata.get('train_rows', 0):,} train оценок")
        metric_cols = [f"{metric}@{k}" for metric in ("precision", "recall", "ndcg", "catalog_coverage") for k in (5, 10, 20)]
        st.dataframe(metrics_view[["model", *[name for name in metric_cols if name in metrics_view]]].rename(columns={"model": "Модель"}), hide_index=True, width="stretch")
        left, right = st.columns(2)
        metric_choice = left.selectbox("Метрика для графика", ["Precision", "Recall", "NDCG", "Catalog Coverage"], key="compare_metric")
        k_choice = right.selectbox("K", [5, 10, 20], index=1, key="compare_k")
        metric_prefix = {"Precision": "precision", "Recall": "recall", "NDCG": "ndcg", "Catalog Coverage": "catalog_coverage"}[metric_choice]
        metric_column = f"{metric_prefix}@{k_choice}"
        if metric_column in metrics:
            st.plotly_chart(px.bar(metrics_view, x="model", y=metric_column, color="model", title=f"{metric_choice}@{k_choice}").update_layout(showlegend=False),
                            theme="streamlit", width="stretch")
        resource_cols = ["training_time_seconds", "recommendation_time_seconds"]
        if set(resource_cols).issubset(metrics.columns):
            resource_frame = metrics_view.melt("model", value_vars=resource_cols, var_name="Ресурс времени", value_name="Секунды")
            resource_frame["Ресурс времени"] = resource_frame["Ресурс времени"].map({
                "training_time_seconds": "Обучение", "recommendation_time_seconds": "Рекомендации на test когорте",
            })
            st.plotly_chart(px.bar(resource_frame, x="model", y="Секунды", color="Ресурс времени", barmode="group",
                                   title="Время работы моделей"), theme="streamlit", width="stretch")
        memory_cols = ["training_peak_rss_mb", "recommendation_peak_rss_mb"]
        if set(memory_cols).issubset(metrics.columns):
            memory_frame = metrics_view.melt("model", value_vars=memory_cols, var_name="Этап", value_name="RSS, МБ")
            memory_frame["Этап"] = memory_frame["Этап"].map({
                "training_peak_rss_mb": "Обучение", "recommendation_peak_rss_mb": "Рекомендации",
            })
            st.plotly_chart(px.bar(memory_frame, x="model", y="RSS, МБ", color="Этап", barmode="group",
                                   title="Пиковая память процесса (sampled RSS)"), theme="streamlit", width="stretch")
        cold_metrics = pd.read_csv(cold_path) if cold_path.exists() else None
        if cold_metrics is not None:
            st.markdown("#### Холодный старт — отдельная оценка")
            st.caption("До трёх ранних validation оценок используются как onboarding без user identity; метрики не включены в warm-user сравнение.")
            st.dataframe(cold_metrics, hide_index=True, width="stretch")
        with st.expander("Методика, параметры и объяснение метрик"):
            st.markdown("**Precision@K** — доля релевантных фильмов среди первых K позиций. **Recall@K** — доля найденных релевантных объектов пользователя. **NDCG@K** учитывает позицию релевантных рекомендаций. **Catalog Coverage@K** — доля всего каталога, хотя кандидатный пул этого сравнения ограничен фильмами из train.")
            st.write(f"Оценено пользователей: {int(metrics['evaluated_users'].iloc[0])}; исключено без положительных test: {int(metrics['excluded_no_positive_test_users'].iloc[0])}; без warm положительных событий: {int(metrics['excluded_no_warm_positive_test_users'].iloc[0])}.")
            st.json({key: metadata.get(key) for key in (
                "method", "train_rows", "validation_rows", "test_rows", "lightfm_selected_config",
                "implicit_als_config", "interaction_representation", "cold_start_protocol",
            )})
        csv_download(metrics, "sravnenie_modeley.csv", "⬇️ Скачать таблицу сравнения CSV", "comparison_csv")
        if tuning_path.exists():
            st.markdown("#### Настройка LightFM на validation")
            st.dataframe(pd.read_csv(tuning_path), hide_index=True, width="stretch")
        report = {"metadata": metadata, "metrics": metrics.to_dict(orient="records"),
                  "cold_start": cold_metrics.to_dict(orient="records") if cold_metrics is not None else None}
        st.download_button("⬇️ Скачать сводный JSON-отчёт", json.dumps(json_safe(report), ensure_ascii=False, indent=2),
                           "otchet_rekomendacii.json", "application/json", key="report_json")
        settings_payload = metadata.get("lightfm_selected_config", {})
        st.download_button("⬇️ Скачать настройки LightFM JSON", json.dumps(settings_payload, ensure_ascii=False, indent=2),
                           "settings_lightfm.json", "application/json", key="lightfm_settings_json")
    else:
        st.info("Сохранённого сравнения пока нет. Нажмите кнопку ниже, чтобы запустить обучение и оценку.")

    if st.button("▶ Обучить все модели и повторить сравнение", key="compare_models"):
        try:
            with st.status("Выполняю обучение и сравнение…", expanded=True) as status:
                st.write("Обучаю модели на train, настраиваю LightFM по validation, затем оцениваю на test.")
                metrics, tuning, metadata, outputs = run_full_comparison(data, train, validation, test)
                status.update(label="Эксперимент завершён и сохранён", state="complete", expanded=False)
            st.success("Сравнение и модели сохранены. Обновите просмотр метрик повторным запуском страницы или нажмите кнопку ещё раз.")
            st.rerun()
        except Exception as error:
            st.error(f"Не удалось завершить эксперимент: {error}")


def model_management_panel(data, train, validation, test):
    st.markdown("#### Управление обучением моделей")
    manifest_path = MODEL_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manual_manifest_path = MANUAL_MODEL_DIR / "manifest.json"
    manual_manifest = json.loads(manual_manifest_path.read_text(encoding="utf-8")) if manual_manifest_path.exists() else {}
    statuses = st.columns(4)
    for column, name in zip(statuses, MODEL_NAMES):
        entry = manifest.get("model_files", {}).get(name)
        manual_entry = manual_manifest.get("model_files", {}).get(name)
        state = "Ручная версия" if manual_entry else "Сохранена" if entry else "Не обучена"
        column.metric(MODEL_LABELS[name], state)
    selected = st.selectbox("Модель для управления", MODEL_NAMES, format_func=MODEL_LABELS.get, key="managed_model")
    parameters = manual_manifest.get("model_configs", {}).get(selected) or manifest.get("model_configs", {}).get(selected, {})
    training_info = manifest.get("training_info", {}).get(selected, {})
    if parameters:
        st.caption("Последняя сохранённая конфигурация")
        st.json(parameters)
    if training_info.get("training_time_seconds") is not None:
        st.caption(f"Последнее обучение: {training_info.get('training_time_seconds', 0):.3f} с")

    with st.form("train_selected_form", border=True):
        config: dict[str, Any] = {}
        if selected == "implicit ALS":
            config["factors"] = st.select_slider("Скрытые факторы ALS", [16, 32, 64], value=32)
            config["iterations"] = st.select_slider("Итерации ALS", [5, 10, 20, 30], value=20)
            config["regularization"] = st.number_input("Регуляризация ALS", min_value=0.001, max_value=1.0, value=0.05, step=0.01)
            config["confidence_weight"] = st.number_input("Вес положительных взаимодействий", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
            config["random_state"] = st.number_input("Seed", min_value=0, max_value=100000, value=42)
        elif selected == "LightFM Logistic":
            config["no_components"] = st.select_slider("Размер скрытых факторов", [16, 32, 64], value=32)
            config["epochs"] = st.select_slider("Эпохи LightFM", [10, 20, 30], value=20)
            config["learning_rate"] = st.select_slider("Скорость обучения", [0.025, 0.05, 0.1], value=0.05)
            config["item_alpha"] = st.number_input("Регуляризация признаков фильмов", min_value=0.0, max_value=0.1, value=0.0, step=0.001, format="%.3f")
            config["user_alpha"] = st.number_input("Регуляризация пользователей", min_value=0.0, max_value=0.1, value=0.0, step=0.001, format="%.3f")
            config["random_state"] = st.number_input("Seed", min_value=0, max_value=100000, value=42)
            st.caption("LightFM использует проверенный loss=logistic и один поток; WARP на этом компьютере завершается нативной ошибкой.")
        elif selected == "Popularity Baseline":
            config["positive_threshold"] = st.select_slider("Порог положительной оценки", [4.0, 4.5, 5.0], value=4.0)
        else:
            st.caption("Content-Based использует TF-IDF жанров; признаковая матрица рассчитывается из MovieLens.")
        submitted = st.form_submit_button("Обучить и сохранить выбранную модель", type="primary")
    if submitted:
        try:
            with st.status(f"Обучаю {selected}…", expanded=True) as status:
                st.write("Используется train из сохранённого хронологического разбиения. Автоматического запуска при обновлении страницы нет.")
                model, resources, size, manifest_path, settings_path = train_selected_model(
                    selected, config, data, train, validation, test,
                )
                status.update(label=f"{selected} обучена и сохранена", state="complete", expanded=False)
            st.success(f"Обучение заняло {resources['duration_seconds']:.3f} с; файл {size:,} байт.")
            st.caption(f"Manifest: {manifest_path.name}; настройки сохранены в {settings_path.name}.")
            st.rerun()
        except Exception as error:
            st.error(f"Ошибка обучения {selected}: {error}")
    if st.button("Загрузить сохранённую модель", key="load_selected_model"):
        try:
            artifact_root = MANUAL_MODEL_DIR if selected in manual_manifest.get("model_files", {}) else MODEL_DIR
            model, metadata = load_model_artifact(selected, artifact_root,
                                                  expected_dataset_fingerprint=ratings_fingerprint(data.ratings))
            st.session_state.setdefault("model_overrides", {})[selected] = model
            st.success(f"Загружена {selected}; повторное обучение не выполнялось.")
        except Exception as error:
            st.error(f"Не удалось загрузить модель: {error}")
    current_parameters = manifest.get("model_configs", {}).get(selected, {})
    if current_parameters:
        st.download_button(
            "⬇️ Скачать конфигурацию модели JSON",
            json.dumps(current_parameters, ensure_ascii=False, indent=2),
            "parametry_modeli.json", "application/json", key="managed_model_settings_json",
        )


try:
    data, split, train, validation, test, content, popularity = load_resources()
except Exception as error:
    st.error(f"Не удалось загрузить MovieLens: {error}")
    st.stop()

rating_stats = movie_rating_stats(data.ratings)
stats = dataset_summary(data.movies, data.ratings, data.interaction_matrix)
movie_by_id = data.movies.set_index("movieId", drop=False)
movie_titles = {int(row.movieId): str(row.title) for row in data.movies.itertuples(index=False)}

tabs = st.tabs(["🎯 Рекомендации", "🔎 Похожие фильмы", "👤 Профиль пользователя", "📊 Анализ данных", "⚖️ Сравнение моделей"])


with tabs[0]:
    st.subheader("Подбор фильмов")
    controls = st.columns([1.2, 1.4, 0.7, 1.5])
    user_ids = sorted(map(int, train["userId"].unique()))
    user_id = controls[0].selectbox("Пользователь", user_ids, key="rec_user")
    selected_model = controls[1].selectbox("Алгоритм", MODEL_NAMES, format_func=MODEL_LABELS.get, key="rec_model")
    top_k = controls[2].selectbox("Количество", [5, 10, 20], index=1, key="rec_count")
    genre_options = sorted({genre for genres in data.movies["genre_list"] for genre in genres})
    selected_genres = controls[3].multiselect("Оставить жанры", genre_options, key="rec_genres")
    st.caption(MODEL_PRINCIPLES[selected_model] + " Уже оценённые фильмы пользователя исключаются.")
    if st.button("Показать рекомендации", type="primary", key="recommend_existing"):
        try:
            recommender = get_recommender(selected_model, data, content, popularity)
            candidates = None
            if selected_genres:
                candidates = set(data.movies.loc[
                    data.movies["genre_list"].map(lambda values: bool(set(values).intersection(selected_genres))),
                    "movieId",
                ].astype(int))
            results = recommender.recommend_for_user(int(user_id), n=int(top_k), candidate_movie_ids=candidates)
            st.session_state["recommendation_result"] = {
                "user_id": int(user_id), "model": selected_model, "genres": selected_genres, "frame": results,
            }
        except Exception as error:
            st.error(f"Не удалось построить рекомендации. Проверьте, что модель обучена или сохранена. Подробности: {error}")
    result_state = st.session_state.get("recommendation_result")
    if result_state and result_state["user_id"] == int(user_id) and result_state["model"] == selected_model and result_state["genres"] == selected_genres:
        results = result_state["frame"]
        if results.empty:
            st.warning("По заданным жанрам и истории подходящих фильмов не найдено.")
        else:
            render_movie_cards(results, rating_stats, model_name=selected_model, download_key="recommendations_csv")
            if selected_model in ("implicit ALS", "LightFM Logistic"):
                st.caption(MODEL_PRINCIPLES[selected_model] + " Число модели — значение ранжирования, не вероятность.")


with tabs[1]:
    st.subheader("Найдите фильм, чтобы увидеть похожие")
    search_text = st.text_input("Поиск по названию", placeholder="Например, Toy Story")
    movie_options = data.movies.sort_values("title")
    if search_text.strip():
        movie_options = movie_options[movie_options["title"].str.contains(search_text.strip(), case=False, regex=False)]
    if len(movie_options) > 500:
        movie_options = movie_options.head(500)
        st.caption("Показаны первые 500 совпадений; уточните запрос для более точного поиска.")
    if movie_options.empty:
        st.warning("Фильм с таким названием не найден в MovieLens.")
    else:
        movie_ids = movie_options["movieId"].astype(int).tolist()
        selected_movie = st.selectbox("Фильм каталога", movie_ids, format_func=movie_titles.get, key="similar_movie")
        similar_method = st.radio("Способ поиска", ["Контент — жанры", "ALS — скрытые факторы"], horizontal=True)
        if st.button("Найти похожие", key="similar_search", type="primary"):
            try:
                recommender = content if similar_method == "Контент — жанры" else get_recommender("implicit ALS", data, content, popularity)
                result = recommender.recommend_similar(int(selected_movie), n=10)
                st.session_state["similar_result"] = (int(selected_movie), similar_method, result)
            except Exception as error:
                st.error(f"Не удалось загрузить ALS или рассчитать сходство: {error}")
        similar_state = st.session_state.get("similar_result")
        if similar_state and similar_state[0] == int(selected_movie) and similar_state[1] == similar_method:
            result = similar_state[2]
            if result.empty:
                st.info("Похожие фильмы этим методом не найдены.")
            else:
                title = movie_titles[int(selected_movie)]
                st.caption(f"Исходный фильм: **{title}**. Он не включается в список похожих.")
                render_movie_cards(
                    result, rating_stats,
                    model_name="Content-Based Filtering" if similar_method == "Контент — жанры" else "implicit ALS",
                    score_label="Сходство",
                )
                if similar_method == "Контент — жанры":
                    st.caption("Причина указывает совпадающие жанры. Косинусное сходство не является вероятностью интереса.")
                else:
                    st.caption("Показывается косинусное сходство скрытых item-факторов ALS; это не вероятность.")


with tabs[2]:
    st.subheader("Профиль пользователя")
    profile_type = st.radio("Режим профиля", ["Пользователь MovieLens", "Новый пользователь"], horizontal=True, key="profile_type")
    if profile_type == "Пользователь MovieLens":
        selected_user = st.selectbox("Идентификатор пользователя", user_ids, key="profile_user")
        history = data.ratings.loc[data.ratings["userId"].eq(selected_user)].copy()
        st.caption("Статистика профиля построена по доступным очищенным ratings.csv; модельные рекомендации используют только обучающую часть.")
        profile_cols = st.columns(4)
        profile_cols[0].metric("Оценённых фильмов", f"{len(history):,}")
        profile_cols[1].metric("Средняя оценка", f"{history['rating'].mean():.2f} / 5")
        positive = history.loc[history["rating"].ge(4.0)]
        positive_ids = set(positive["movieId"].astype(int))
        fav = data.movies.loc[data.movies["movieId"].isin(positive_ids)].explode("genre_list")["genre_list"].value_counts().head(5)
        profile_cols[2].metric("Любимые жанры", ", ".join(fav.index.astype(str).tolist()) if len(fav) else "—")
        profile_cols[3].metric("Положительных оценок", f"{len(positive):,}")
        left, right = st.columns(2)
        with left:
            st.markdown("##### Высоко оценённые фильмы")
            top = history.nlargest(10, "rating").merge(data.movies[["movieId", "title", "year", "genres"]], on="movieId", how="left")
            st.dataframe(top[["title", "year", "genres", "rating"]].rename(columns={"title": "Название", "year": "Год", "genres": "Жанры", "rating": "Оценка"}), hide_index=True, width="stretch")
        with right:
            st.markdown("##### Последние оценки")
            recent = history.sort_values("timestamp", ascending=False).head(10).merge(data.movies[["movieId", "title", "year"]], on="movieId", how="left")
            st.dataframe(recent[["title", "year", "rating", "rated_at"]].rename(columns={"title": "Название", "year": "Год", "rating": "Оценка", "rated_at": "Дата"}), hide_index=True, width="stretch")
        distribution = history["rating"].value_counts().sort_index().rename_axis("Оценка").reset_index(name="Количество")
        st.plotly_chart(px.bar(distribution, x="Оценка", y="Количество", title="Распределение оценок пользователя"), theme="streamlit", width="stretch")
        rec_controls = st.columns([1.5, 0.8, 1.1])
        profile_model = rec_controls[0].selectbox("Персональный алгоритм", MODEL_NAMES, format_func=MODEL_LABELS.get, key="profile_rec_model")
        profile_k = rec_controls[1].selectbox("Top-K", [5, 10, 20], index=1, key="profile_rec_k")
        if rec_controls[2].button("Обновить рекомендации", key="profile_recommend"):
            try:
                result = get_recommender(profile_model, data, content, popularity).recommend_for_user(int(selected_user), n=int(profile_k))
                st.session_state["profile_recommendations"] = (int(selected_user), profile_model, int(profile_k), result)
            except Exception as error:
                st.error(f"Не удалось сформировать рекомендации: {error}")
        profile_result = st.session_state.get("profile_recommendations")
        if profile_result and profile_result[:3] == (int(selected_user), profile_model, int(profile_k)):
            st.markdown("##### Персональные рекомендации")
            render_movie_cards(profile_result[3], rating_stats, model_name=profile_model, download_key="profile_recommendations_csv")
    else:
        st.markdown("##### Профиль хранится только в текущем сеансе Streamlit")
        st.caption("Новый пользователь не передаётся в ALS/LightFM. До ввода предпочтений работает популярный fallback; после ввода используется Content-Based.")
        genre_options = sorted({genre for genres in data.movies["genre_list"] for genre in genres})
        genres = st.multiselect("Любимые жанры", genre_options, key="profile_new_genres")
        title_to_id = {f"{row.title} [movieId {int(row.movieId)}]": int(row.movieId) for row in data.movies.itertuples(index=False)}
        selected_titles = st.multiselect("Выберите несколько фильмов для оценки", list(title_to_id), key="profile_new_movies")
        new_ratings = {
            title_to_id[title]: float(st.slider(f"Ваша оценка: {title.split(' [movieId')[0]}", 0.5, 5.0, 5.0, 0.5,
                                                key=f"profile_new_rating_{title_to_id[title]}"))
            for title in selected_titles
        }
        st.session_state["new_user_preferences"] = {"genres": list(genres), "ratings": new_ratings}
        new_k = st.selectbox("Количество рекомендаций", [5, 10, 20], index=1, key="profile_new_k")
        if not genres and not new_ratings and popularity is not None:
            fallback = popularity.recommend_for_user(-1, n=int(new_k))
            st.markdown("##### Популярные фильмы для начала")
            render_movie_cards(fallback, rating_stats, model_name="Popularity Baseline")
        elif not genres and not new_ratings:
            st.info("Popularity-модель ещё не обучена. Откройте вкладку сравнения и запустите обучение выбранной модели.")
        if st.button("Сформировать рекомендации по профилю", key="profile_new_recommend", type="primary"):
            result = content.recommend_from_preferences(genres, new_ratings, n=int(new_k)) if content is not None else pd.DataFrame()
            if content is None:
                st.error("Контентная модель ещё не обучена. Запустите её обучение во вкладке сравнения.")
            st.session_state["new_user_recommendations"] = (list(genres), dict(new_ratings), int(new_k), result)
        new_state = st.session_state.get("new_user_recommendations")
        if new_state and new_state[:3] == (list(genres), dict(new_ratings), int(new_k)):
            st.markdown("##### Рекомендации для временного профиля")
            if new_state[3].empty:
                st.info("Оценки и жанры пока не задают подходящего профиля. Выберите жанр или оцените фильм.")
            else:
                render_movie_cards(new_state[3], rating_stats, model_name="cold-start", download_key="cold_recommendations_csv")


with tabs[3]:
    st.subheader("Анализ данных MovieLens")
    metric_cols = st.columns(5)
    summary_labels = [("Пользователи", "users"), ("Фильмы", "movies"), ("Оценки", "ratings"),
                      ("Средняя оценка", "mean_rating"), ("Разреженность", "sparsity")]
    for col, (label, key) in zip(metric_cols, summary_labels):
        value = stats[key]
        text = f"{value:.1%}" if key == "sparsity" else f"{value:.2f}" if key == "mean_rating" else f"{value:,}"
        col.metric(label, text)
    st.caption("Наблюдаемые оценки не дают полной картины просмотров; отсутствующие пары не считаются отрицательными.")
    left, right = st.columns(2)
    rating_distribution = stats["rating_distribution"].rename_axis("Оценка").reset_index(name="Количество")
    left.plotly_chart(px.bar(rating_distribution, x="Оценка", y="Количество", title="Распределение рейтингов"), theme="streamlit", width="stretch")
    genres = popular_genres(data.movies).head(20).rename_axis("Жанр").reset_index(name="Фильмов")
    right.plotly_chart(px.bar(genres, x="Фильмов", y="Жанр", orientation="h", title="Популярность жанров"), theme="streamlit", width="stretch")
    ratings_per_user = stats["ratings_per_user"].rename_axis("Пользователь").reset_index()
    st.plotly_chart(px.histogram(ratings_per_user, x="rating_count", nbins=40, title="Распределение числа оценок на пользователя",
                                 labels={"rating_count": "Оценок", "count": "Пользователей"}), theme="streamlit", width="stretch")
    a, b = st.columns(2)
    a.markdown("##### Самые популярные по числу оценок")
    popular = most_popular_movies(data.ratings, data.movies, 10)
    a.dataframe(popular[["title", "year", "genres", "rating_count", "mean_rating"]].rename(columns={"title": "Название", "year": "Год", "genres": "Жанры", "rating_count": "Оценок", "mean_rating": "Средняя оценка"}), hide_index=True, width="stretch")
    minimum = b.slider("Минимум оценок для рейтинга лучших фильмов", 10, 100, 50, 5, key="analysis_min_ratings")
    best = top_rated_movies(data.ratings, data.movies, int(minimum)).head(10)
    b.markdown("##### Наиболее высокооценённые фильмы")
    b.dataframe(best[["title", "year", "genres", "rating_count", "mean_rating"]].rename(columns={"title": "Название", "year": "Год", "genres": "Жанры", "rating_count": "Оценок", "mean_rating": "Средняя оценка"}), hide_index=True, width="stretch")


with tabs[4]:
    show_comparison(data, train, validation, test, rating_stats)
    st.divider()
    model_management_panel(data, train, validation, test)
