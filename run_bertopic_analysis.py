from __future__ import annotations

import importlib.util
import pickle
import re
import sys
import traceback
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


DATA_FILE_EXTENSIONS = {".csv", ".xlsx", ".xls", ".parquet"}
PREFERRED_TEXT_COLUMNS = [
    "reason_clean_basic",
    "text_clean",
    "clean_text",
    "text",
    "content",
    "reason",
    "reason_raw",
]
OUTPUT_CSV_FILENAMES = {
    "topic_info.csv",
    "document_topic_info.csv",
    "outlier_records.csv",
    "topic_representative_samples.csv",
    "topic_keywords.csv",
    "adaptive_full_processed_output.csv",
    "adaptive_model_input_for_bertopic.csv",
}
OUTPUT_DATA_FILENAMES = OUTPUT_CSV_FILENAMES | {
    "bertopic_analysis.xlsx",
    "preprocessing_summary.xlsx",
}
LOW_INFO_PHRASES = [
    "满足需求",
    "按要求采购",
    "综合考虑",
    "综合考虑后采购",
    "按流程执行",
    "正常采购",
    "按规定采购",
    "业务需要",
    "按需采购",
]

PUNCT_TO_SPACE_RE = re.compile(r"[，,。；;：:、（）()【】［］\[\]]+")
QUOTE_RE = re.compile(r"[\"“”‘’'`]+")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class CandidateInspection:
    file_path: Path
    file_type: str
    row_count: int
    column_count: int
    columns: list[str]
    text_candidates: list[dict[str, Any]]
    load_error: str = ""
    score: float = -1.0


@dataclass
class InputSelection:
    inspection: CandidateInspection
    text_column: str
    score: float
    rationale: str


def check_dependency(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def safe_read_table(file_path: Path) -> pd.DataFrame:
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        errors: list[str] = []
        for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
            try:
                return pd.read_csv(file_path, encoding=encoding)
            except UnicodeDecodeError as exc:
                errors.append(f"{encoding}: {exc}")
            except pd.errors.EmptyDataError:
                return pd.DataFrame()
            except Exception as exc:
                errors.append(f"{encoding}: {type(exc).__name__}: {exc}")
        raise ValueError(f"CSV 读取失败: {' | '.join(errors)}")

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)

    if suffix == ".parquet":
        return pd.read_parquet(file_path)

    raise ValueError(f"不支持的文件类型: {file_path.suffix}")


def scan_candidate_files(directory: Path) -> list[Path]:
    files = []
    for file_path in sorted(directory.iterdir()):
        if (
            file_path.is_file()
            and file_path.suffix.lower() in DATA_FILE_EXTENSIONS
            and file_path.name not in OUTPUT_DATA_FILENAMES
        ):
            files.append(file_path)
    return files


def is_missing_text(value: object) -> bool:
    if value is None or pd.isna(value):
        return True
    text = str(value).replace("\n", " ").replace("\r", " ").replace("\t", " ")
    return text.strip() == ""


def clean_text_basic(text: object) -> str:
    if is_missing_text(text):
        return ""
    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = cleaned.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    cleaned = QUOTE_RE.sub("", cleaned)
    cleaned = PUNCT_TO_SPACE_RE.sub(" ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


LOW_INFO_PHRASES_CLEANED = {clean_text_basic(item) for item in LOW_INFO_PHRASES}


def mark_low_info(text: str) -> int:
    return int(text in LOW_INFO_PHRASES_CLEANED)


def text_series_stats(series: pd.Series) -> dict[str, Any]:
    raw_non_null = int(series.notna().sum())
    cleaned = series.apply(clean_text_basic)
    non_empty_mask = cleaned.ne("")

    if int(non_empty_mask.sum()) == 0:
        return {
            "non_empty": 0,
            "non_empty_rate": 0.0,
            "mean_len": 0.0,
            "p10": 0,
            "p50": 0,
            "p90": 0,
            "short_lvl1": 0,
            "short_lvl2": 0,
            "duplicate_ratio": 0.0,
            "raw_non_null": raw_non_null,
        }

    valid = cleaned[non_empty_mask]
    char_len = valid.str.replace(" ", "", regex=False).str.len()
    unique_count = int(valid.nunique())
    duplicate_ratio = 1 - unique_count / len(valid)
    return {
        "non_empty": int(len(valid)),
        "non_empty_rate": round(len(valid) / len(series), 4) if len(series) else 0.0,
        "mean_len": round(float(char_len.mean()), 2),
        "p10": int(char_len.quantile(0.1)),
        "p50": int(char_len.quantile(0.5)),
        "p90": int(char_len.quantile(0.9)),
        "short_lvl1": int((char_len <= 2).sum()),
        "short_lvl2": int(((char_len >= 3) & (char_len <= 4)).sum()),
        "duplicate_ratio": round(float(duplicate_ratio), 4),
        "raw_non_null": raw_non_null,
    }


def inspect_candidate_file(file_path: Path) -> CandidateInspection:
    try:
        df = safe_read_table(file_path)
    except Exception as exc:
        return CandidateInspection(
            file_path=file_path,
            file_type=file_path.suffix.lower(),
            row_count=0,
            column_count=0,
            columns=[],
            text_candidates=[],
            load_error=f"{type(exc).__name__}: {exc}",
            score=-1.0,
        )

    text_candidates: list[dict[str, Any]] = []
    for column in df.columns:
        series = df[column]
        column_name = str(column)
        if series.dtype == "object" or any(
            hint in column_name.lower() for hint in ("reason", "text", "content")
        ):
            stats = text_series_stats(series)
            score = 0.0
            lower_name = column_name.lower()
            if column_name in PREFERRED_TEXT_COLUMNS:
                score += 6.0
            elif any(hint in lower_name for hint in ("reason", "text", "content")):
                score += 4.0
            score += stats["non_empty_rate"] * 4
            score += min(stats["mean_len"] / 12, 4)
            score -= stats["duplicate_ratio"]
            text_candidates.append(
                {
                    "column": column_name,
                    "score": round(score, 4),
                    "non_empty_rate": stats["non_empty_rate"],
                    "mean_len": stats["mean_len"],
                    "p10": stats["p10"],
                    "p50": stats["p50"],
                    "p90": stats["p90"],
                    "short_lvl1": stats["short_lvl1"],
                    "short_lvl2": stats["short_lvl2"],
                    "duplicate_ratio": stats["duplicate_ratio"],
                }
            )

    file_score = max((item["score"] for item in text_candidates), default=-1.0)
    if "freq" in df.columns:
        file_score += 1.2
    if "char_len" in df.columns:
        file_score += 1.0
    for flag_col in ("is_too_short_lvl1", "is_too_short_lvl2", "is_low_info", "drop_flag"):
        if flag_col in df.columns:
            file_score += 0.4
    if file_path.name == "model_input_for_bertopic.csv":
        file_score += 2.0
    if file_path.name == "adaptive_model_input_for_bertopic.csv":
        file_score += 2.5
    if file_path.name in OUTPUT_CSV_FILENAMES:
        file_score += 0.2

    return CandidateInspection(
        file_path=file_path,
        file_type=file_path.suffix.lower(),
        row_count=len(df),
        column_count=len(df.columns),
        columns=[str(column) for column in df.columns],
        text_candidates=sorted(text_candidates, key=lambda item: item["score"], reverse=True),
        score=round(file_score, 4),
    )


def choose_best_input_source(inspections: list[CandidateInspection]) -> InputSelection:
    valid = [item for item in inspections if not item.load_error and item.text_candidates]
    if not valid:
        raise RuntimeError("未找到可用的数据文件或文本列，无法继续 BERTopic 分析。")

    valid.sort(key=lambda item: item.score, reverse=True)
    best = valid[0]
    best_column = best.text_candidates[0]["column"]

    rationale_parts = [
        f"文本列 `{best_column}` 非空率高",
        "文件结构更接近建模输入",
    ]
    if "freq" in best.columns:
        rationale_parts.append("包含 freq 辅助列")
    if "char_len" in best.columns:
        rationale_parts.append("包含 char_len 辅助列")
    if "is_low_info" in best.columns:
        rationale_parts.append("包含低信息标记列")
    if "drop_flag" in best.columns or best.file_path.name.endswith("model_input_for_bertopic.csv"):
        rationale_parts.append("已具备或接近可直接建模状态")

    return InputSelection(
        inspection=best,
        text_column=best_column,
        score=best.score,
        rationale="；".join(rationale_parts),
    )


def assess_modeling_readiness(df: pd.DataFrame, text_column: str) -> dict[str, Any]:
    cleaned = df[text_column].apply(clean_text_basic)
    non_empty_mask = cleaned.ne("")
    valid_text = cleaned[non_empty_mask]

    if valid_text.empty:
        return {
            "conclusion": "当前数据不适合直接建模，需要重新生成清洗策略",
            "issues": ["文本列清洗后为空，无法形成文档语料"],
            "metrics": {
                "doc_count": 0,
                "empty_ratio": 1.0,
            },
        }

    char_len = (
        df["char_len"]
        if "char_len" in df.columns
        else cleaned.str.replace(" ", "", regex=False).str.len()
    )
    freq = df["freq"] if "freq" in df.columns else pd.Series([1] * len(df), index=df.index)
    low_info = df["is_low_info"] if "is_low_info" in df.columns else cleaned.apply(mark_low_info)

    metrics = {
        "doc_count": int(non_empty_mask.sum()),
        "empty_ratio": round(float((~non_empty_mask).mean()), 4),
        "char_len_mean": round(float(char_len[non_empty_mask].mean()), 2),
        "char_len_p10": int(char_len[non_empty_mask].quantile(0.1)),
        "char_len_p50": int(char_len[non_empty_mask].quantile(0.5)),
        "char_len_p90": int(char_len[non_empty_mask].quantile(0.9)),
        "short_lvl1_count": int((char_len[non_empty_mask] <= 2).sum()),
        "short_lvl2_count": int(((char_len[non_empty_mask] >= 3) & (char_len[non_empty_mask] <= 4)).sum()),
        "short_ratio": round(float((char_len[non_empty_mask] <= 4).mean()), 4),
        "low_info_count": int(low_info[non_empty_mask].sum()),
        "low_info_ratio": round(float(low_info[non_empty_mask].mean()), 4),
        "total_freq_mass": int(freq.sum()),
        "top10_freq_mass": int(freq.sort_values(ascending=False).head(10).sum()),
        "max_freq": int(freq.max()),
    }
    metrics["top10_freq_ratio"] = round(
        metrics["top10_freq_mass"] / metrics["total_freq_mass"], 4
    ) if metrics["total_freq_mass"] else 0.0

    issues: list[str] = []
    if metrics["doc_count"] < 300:
        issues.append("有效文档数偏少，主题稳定性可能不足")
    if metrics["empty_ratio"] > 0.1:
        issues.append("清洗后空值比例偏高")
    if metrics["short_ratio"] > 0.35:
        issues.append("短文本占比偏高")
    if metrics["low_info_ratio"] > 0.25:
        issues.append("低信息文本占比偏高")
    if metrics["top10_freq_ratio"] > 0.35:
        issues.append("高频重复文本对语料的主导效应偏强")
    if metrics["char_len_p50"] <= 4:
        issues.append("文本长度过短，不利于自然主题发现")

    if not issues:
        conclusion = "可直接建模"
    elif metrics["doc_count"] >= 300 and metrics["empty_ratio"] <= 0.1 and metrics["char_len_p50"] > 4:
        conclusion = "基本可建模，但建议补充轻度清洗"
    else:
        conclusion = "当前数据不适合直接建模，需要重新生成清洗策略"

    return {"conclusion": conclusion, "issues": issues, "metrics": metrics}


def build_full_table_from_texts(text_series: pd.Series, raw_series: pd.Series | None = None) -> pd.DataFrame:
    reason_raw = raw_series.copy() if raw_series is not None else text_series.copy()
    full_df = pd.DataFrame({"reason_raw": reason_raw})
    full_df.insert(0, "id", range(1, len(full_df) + 1))

    raw_empty_mask = full_df["reason_raw"].apply(is_missing_text)
    full_df["reason_clean_basic"] = full_df["reason_raw"].apply(clean_text_basic)
    clean_empty_mask = full_df["reason_clean_basic"].eq("")
    full_df["char_len"] = full_df["reason_clean_basic"].str.replace(" ", "", regex=False).str.len()
    full_df["is_empty"] = (raw_empty_mask | clean_empty_mask).astype(int)
    full_df["is_too_short_lvl1"] = full_df["char_len"].le(2).astype(int)
    full_df["is_too_short_lvl2"] = full_df["char_len"].between(3, 4).astype(int)
    full_df["is_low_info"] = full_df["reason_clean_basic"].apply(mark_low_info)

    duplicate_freq = full_df["reason_clean_basic"].value_counts(dropna=False)
    full_df["exact_duplicate_freq"] = full_df["reason_clean_basic"].map(duplicate_freq).fillna(0).astype(int)
    full_df["is_exact_duplicate"] = full_df["exact_duplicate_freq"].gt(1).astype(int)
    full_df["drop_flag"] = 0
    full_df["drop_reason"] = ""
    full_df.loc[raw_empty_mask, ["drop_flag", "drop_reason"]] = [1, "empty_raw"]
    full_df.loc[(~raw_empty_mask) & clean_empty_mask, ["drop_flag", "drop_reason"]] = [1, "empty_after_clean"]
    return full_df


def build_or_rebuild_model_input(
    selected_df: pd.DataFrame, text_column: str, selection: InputSelection
) -> tuple[pd.DataFrame, bool, dict[str, Any], pd.DataFrame | None]:
    readiness = assess_modeling_readiness(selected_df, text_column)

    is_existing_model_input = (
        selection.inspection.file_path.name.endswith("model_input_for_bertopic.csv")
        and text_column in selected_df.columns
        and "freq" in selected_df.columns
    )

    if readiness["conclusion"] == "可直接建模" and is_existing_model_input:
        model_input_df = selected_df.copy()
        model_input_df[text_column] = model_input_df[text_column].apply(clean_text_basic)
        model_input_df = model_input_df.loc[model_input_df[text_column].ne("")].reset_index(drop=True)
        return model_input_df, False, readiness, None

    raw_series = selected_df[text_column]
    raw_source = selected_df["reason_raw"] if "reason_raw" in selected_df.columns else raw_series
    full_df = build_full_table_from_texts(raw_series, raw_source)

    model_input_df = (
        full_df.loc[
            full_df["drop_flag"].eq(0),
            [
                "reason_clean_basic",
                "exact_duplicate_freq",
                "char_len",
                "is_too_short_lvl1",
                "is_too_short_lvl2",
                "is_low_info",
            ],
        ]
        .drop_duplicates(subset=["reason_clean_basic"], keep="first")
        .rename(columns={"exact_duplicate_freq": "freq"})
        .reset_index(drop=True)
    )
    return model_input_df, True, readiness, full_df


def build_adaptive_preprocessing_strategy(
    selection: InputSelection,
    readiness: dict[str, Any],
    model_input_df: pd.DataFrame,
    full_df: pd.DataFrame,
) -> str:
    lines = [
        "# Adaptive Preprocessing Strategy",
        "",
        f"- 原始选择文件: `{selection.inspection.file_path.name}`",
        f"- 原始选择文本列: `{selection.text_column}`",
        f"- 建模适配性结论: {readiness['conclusion']}",
        "",
        "## 发现的数据问题",
    ]
    if readiness["issues"]:
        lines.extend([f"- {issue}" for issue in readiness["issues"]])
    else:
        lines.append("- 原文件不是标准建模输入格式，因此补建了统一字段。")

    lines.extend(
        [
            "",
            "## 动态清洗策略",
            "- 仅执行技术性清洗：空值识别、NFKC、换行/制表符替换、多空格压缩、标点轻清洗。",
            "- 不执行业务术语归一，不进行近重复合并，不做人为主题映射。",
            "- 重新计算 `char_len`、`is_too_short_lvl1`、`is_too_short_lvl2`、`is_low_info`。",
            "- 以 `reason_clean_basic` 为键统计 `exact_duplicate_freq`，并仅做完全重复去重。",
            "- 使用 `drop_flag == 0` 的记录构建 `adaptive_model_input_for_bertopic.csv`。",
            "",
            "## 动态补算字段",
            "- `reason_clean_basic`",
            "- `char_len`",
            "- `is_empty`",
            "- `is_too_short_lvl1`",
            "- `is_too_short_lvl2`",
            "- `is_low_info`",
            "- `is_exact_duplicate`",
            "- `exact_duplicate_freq`",
            "- `drop_flag`",
            "- `drop_reason`",
            "",
            f"- adaptive_full_processed 行数: {len(full_df)}",
            f"- adaptive_model_input 行数: {len(model_input_df)}",
        ]
    )
    return "\n".join(lines) + "\n"


def export_adaptive_cleaned_files(
    output_dir: Path,
    strategy_text: str,
    full_df: pd.DataFrame,
    model_input_df: pd.DataFrame,
) -> None:
    full_df.to_csv(output_dir / "adaptive_full_processed_output.csv", index=False, encoding="utf-8-sig")
    model_input_df.to_csv(output_dir / "adaptive_model_input_for_bertopic.csv", index=False, encoding="utf-8-sig")
    (output_dir / "adaptive_preprocessing_strategy.md").write_text(strategy_text, encoding="utf-8")
    script_text = """from __future__ import annotations

import sys


def main() -> None:
    raise SystemExit("请使用 run_bertopic_analysis.py 统一执行；该文件仅用于留档说明。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)
"""
    (output_dir / "adaptive_preprocess_for_bertopic.py").write_text(script_text, encoding="utf-8")


def build_topic_model(config: dict[str, Any]) -> Any:
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    import hdbscan
    import jieba
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    embedding_model = SentenceTransformer(config["embedding_model_name"])
    umap_model = UMAP(
        n_neighbors=config["umap_n_neighbors"],
        n_components=config["umap_n_components"],
        min_dist=config["umap_min_dist"],
        metric=config["umap_metric"],
        random_state=config["random_state"],
    )
    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=config["hdbscan_min_cluster_size"],
        min_samples=config["hdbscan_min_samples"],
        metric=config["hdbscan_metric"],
        cluster_selection_method=config["hdbscan_cluster_selection_method"],
        prediction_data=True,
    )
    vectorizer_model = CountVectorizer(
        tokenizer=jieba.lcut,
        token_pattern=None,
        ngram_range=config["ngram_range"],
        min_df=config["min_df"],
    )
    ctfidf_model = ClassTfidfTransformer(reduce_frequent_words=True)
    return BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ctfidf_model,
        calculate_probabilities=True,
        verbose=True,
    )


def fit_topic_model(topic_model: Any, docs: list[str]) -> tuple[list[int], Any]:
    return topic_model.fit_transform(docs)


def export_topic_info(output_dir: Path, topic_model: Any) -> pd.DataFrame:
    topic_info_df = topic_model.get_topic_info()
    topic_info_df.to_csv(output_dir / "topic_info.csv", index=False, encoding="utf-8-sig")
    return topic_info_df


def export_document_info(
    output_dir: Path,
    topic_model: Any,
    docs: list[str],
    metadata_df: pd.DataFrame,
) -> pd.DataFrame:
    document_info_df = topic_model.get_document_info(docs)
    result_df = metadata_df.reset_index(drop=True).copy()
    text_col = metadata_df.columns[0]
    result_df[text_col] = docs

    for column in ("Topic", "Name", "Top_n_words", "Probability", "Representative_document"):
        if column in document_info_df.columns:
            result_df[column] = document_info_df[column]

    ordered = [text_col, "Topic"]
    if "Probability" in result_df.columns:
        ordered.append("Probability")
    for extra in ("freq", "char_len", "is_too_short_lvl1", "is_too_short_lvl2", "is_low_info"):
        if extra in result_df.columns:
            ordered.append(extra)
    for extra in ("Name", "Top_n_words", "Representative_document"):
        if extra in result_df.columns:
            ordered.append(extra)

    export_df = result_df[ordered].copy()
    export_df.to_csv(output_dir / "document_topic_info.csv", index=False, encoding="utf-8-sig")
    return export_df


def export_outliers(output_dir: Path, document_topic_df: pd.DataFrame) -> pd.DataFrame:
    outlier_df = document_topic_df.loc[document_topic_df["Topic"].eq(-1)].copy()
    outlier_df.to_csv(output_dir / "outlier_records.csv", index=False, encoding="utf-8-sig")
    return outlier_df


def export_representative_samples(output_dir: Path, document_topic_df: pd.DataFrame) -> pd.DataFrame:
    non_outlier_df = document_topic_df.loc[document_topic_df["Topic"].ne(-1)].copy()
    if non_outlier_df.empty:
        sample_df = non_outlier_df
    else:
        sort_cols = ["Topic"]
        ascending = [True]
        if "Probability" in non_outlier_df.columns:
            sort_cols.append("Probability")
            ascending.append(False)
        sample_df = (
            non_outlier_df.sort_values(sort_cols, ascending=ascending)
            .groupby("Topic", as_index=False, group_keys=False)
            .head(10)
        )
    sample_df.to_csv(output_dir / "topic_representative_samples.csv", index=False, encoding="utf-8-sig")
    return sample_df


def export_topic_keywords(output_dir: Path, topic_model: Any) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for topic_id in topic_model.get_topics().keys():
        if topic_id == -1:
            continue
        for rank, item in enumerate(topic_model.get_topic(topic_id) or [], start=1):
            term, weight = item[0], item[1]
            rows.append({"Topic": topic_id, "Rank": rank, "Keyword": term, "Weight": weight})
    keyword_df = pd.DataFrame(rows)
    keyword_df.to_csv(output_dir / "topic_keywords.csv", index=False, encoding="utf-8-sig")
    return keyword_df


def export_visualizations(output_dir: Path, topic_model: Any) -> list[str]:
    generated: list[str] = []
    jobs = [
        ("topics_barchart.html", topic_model.visualize_barchart),
        ("topics_map.html", topic_model.visualize_topics),
        ("topics_heatmap.html", topic_model.visualize_heatmap),
    ]
    for file_name, builder in jobs:
        try:
            builder().write_html(str(output_dir / file_name))
            generated.append(file_name)
        except Exception as exc:
            print(f"警告: 可视化导出失败 {file_name}: {exc}")
    return generated


def save_topic_model(output_dir: Path, topic_model: Any, embedding_model_name: str) -> str | None:
    model_path = output_dir / "topic_model.pkl"
    fallback_dir = output_dir / "topic_model_artifacts"
    try:
        if model_path.exists():
            model_path.unlink()
        topic_model.save(str(model_path), serialization="pickle")
        return model_path.name
    except Exception as exc:
        if model_path.exists():
            model_path.unlink()
        print(f"警告: 主题模型 pickle 保存失败: {exc}")
        try:
            if fallback_dir.exists():
                for child in fallback_dir.rglob("*"):
                    if child.is_file():
                        child.unlink()
                for child in sorted(fallback_dir.rglob("*"), reverse=True):
                    if child.is_dir():
                        child.rmdir()
                fallback_dir.rmdir()
            topic_model.save(
                str(fallback_dir),
                serialization="safetensors",
                save_ctfidf=True,
                save_embedding_model=embedding_model_name,
            )
            return fallback_dir.name
        except Exception as fallback_exc:
            print(f"警告: 主题模型轻量保存也失败: {fallback_exc}")
            return None


def export_excel_bundle(
    output_dir: Path,
    topic_info_df: pd.DataFrame,
    document_topic_df: pd.DataFrame,
    outlier_df: pd.DataFrame,
    representative_df: pd.DataFrame,
    keyword_df: pd.DataFrame,
) -> str | None:
    if not check_dependency("openpyxl"):
        print("警告: 未检测到 openpyxl，跳过 Excel 导出。")
        return None
    excel_name = "bertopic_analysis.xlsx"
    try:
        with pd.ExcelWriter(output_dir / excel_name, engine="openpyxl") as writer:
            topic_info_df.to_excel(writer, sheet_name="topic_info", index=False)
            document_topic_df.to_excel(writer, sheet_name="document_topic_info", index=False)
            outlier_df.to_excel(writer, sheet_name="outliers", index=False)
            representative_df.to_excel(writer, sheet_name="representative_samples", index=False)
            keyword_df.to_excel(writer, sheet_name="topic_keywords", index=False)
        return excel_name
    except Exception as exc:
        print(f"警告: Excel 导出失败: {exc}")
        return None


def update_topics_interface() -> str:
    return "保留接口，当前脚本未默认执行。若主题关键词中文表征不够稳定，建议后续使用 update_topics 优化关键词表示。"


def reduce_outliers_interface() -> str:
    return "保留接口，当前脚本未默认执行。若 Topic == -1 占比偏高，可尝试 reduce_outliers。"


def reduce_topics_interface() -> str:
    return "保留接口，当前脚本未默认执行。若主题过碎，可尝试 reduce_topics 压缩主题数。"


def export_summary(
    output_dir: Path,
    inspections: list[CandidateInspection],
    selection: InputSelection,
    readiness: dict[str, Any],
    final_input_file: str,
    final_text_col: str,
    docs_count: int,
    adaptive_triggered: bool,
    topic_info_df: pd.DataFrame | None,
    outlier_df: pd.DataFrame | None,
    model_blocker: str | None,
) -> None:
    lines = ["# BERTopic Analysis Summary", "", "## Candidate Files"]
    for inspection in inspections:
        if inspection.load_error:
            lines.append(
                f"- `{inspection.file_path.name}` ({inspection.file_type}): 读取失败，{inspection.load_error}"
            )
            continue

        lines.append(
            f"- `{inspection.file_path.name}` ({inspection.file_type}): {inspection.row_count} 行, {inspection.column_count} 列, 列名={inspection.columns}"
        )
        if inspection.text_candidates:
            best_text = inspection.text_candidates[0]
            lines.append(
                f"  最优文本列 `{best_text['column']}`，非空率={best_text['non_empty_rate']:.2%}，长度P50={best_text['p50']}，长度P90={best_text['p90']}，重复率={best_text['duplicate_ratio']:.2%}"
            )
        else:
            lines.append("  未识别到合适文本列。")

    lines.extend(
        [
            "",
            "## Final Input Selection",
            f"- 最终选择的输入文件: `{final_input_file}`",
            f"- 最终选择的文本列: `{final_text_col}`",
            f"- 选择原因: {selection.rationale}",
            "",
            "## Modeling Readiness",
            f"- 结论: {readiness['conclusion']}",
            f"- 输入文档总数: {docs_count}",
            f"- 是否触发二次清洗: {'是' if adaptive_triggered else '否'}",
            f"- 清洗后空值占比: {readiness['metrics'].get('empty_ratio', 0):.2%}",
            f"- 长度均值: {readiness['metrics'].get('char_len_mean', 0)}",
            f"- 长度P10/P50/P90: {readiness['metrics'].get('char_len_p10', 0)}/{readiness['metrics'].get('char_len_p50', 0)}/{readiness['metrics'].get('char_len_p90', 0)}",
            f"- 短文本占比(<=4字符): {readiness['metrics'].get('short_ratio', 0):.2%}",
            f"- 低信息文本占比: {readiness['metrics'].get('low_info_ratio', 0):.2%}",
            f"- Top10频次质量占比: {readiness['metrics'].get('top10_freq_ratio', 0):.2%}",
        ]
    )
    if readiness["issues"]:
        lines.append("- 主要问题:")
        lines.extend([f"  - {issue}" for issue in readiness["issues"]])

    lines.extend(["", "## Topic Results"])
    if model_blocker:
        lines.extend(
            [
                f"- BERTopic 未执行成功: {model_blocker}",
                "- 主题数量（不含 -1）: 未生成",
                "- 噪声数量与占比: 未生成",
                "- 前10大主题规模: 未生成",
                "- 对当前 BERTopic 结果的判断: 本次仅完成建模前评估，未产出主题结果。",
                "- 下一步建议(update_topics): 先补齐本地依赖后重跑，再决定是否 update_topics。",
                "- 下一步建议(reduce_outliers): 先补齐本地依赖后重跑，再决定是否 reduce_outliers。",
                "- 下一步建议(reduce_topics): 先补齐本地依赖后重跑，再决定是否 reduce_topics。",
            ]
        )
    else:
        topic_count = int(topic_info_df.loc[topic_info_df["Topic"] != -1, "Topic"].nunique()) if topic_info_df is not None else 0
        outlier_count = len(outlier_df) if outlier_df is not None else 0
        outlier_ratio = outlier_count / docs_count if docs_count else 0
        lines.append(f"- 主题数量（不含 -1）: {topic_count}")
        lines.append(f"- 噪声数量与占比: {outlier_count} / {outlier_ratio:.2%}")
        if topic_info_df is not None and not topic_info_df.empty:
            lines.append("- 前10大主题规模:")
            for _, row in topic_info_df.loc[topic_info_df["Topic"] != -1].head(10).iterrows():
                label = row["Name"] if "Name" in row else row.get("Representation", "")
                lines.append(f"  - Topic {row['Topic']}: Count={row['Count']}, {label}")
        if outlier_ratio > 0.25:
            result_judgment = "噪声偏多，建议后续尝试 reduce_outliers。"
        elif topic_count >= max(30, docs_count // 40):
            result_judgment = "主题偏碎，建议后续尝试 reduce_topics 或调大 HDBSCAN 聚类粒度。"
        else:
            result_judgment = "主题粒度基本可接受，可先查看代表样本与关键词后再决定是否调参。"
        lines.append(f"- 对当前 BERTopic 结果的判断: {result_judgment}")
        lines.append(f"- 下一步建议(update_topics): {update_topics_interface()}")
        lines.append(f"- 下一步建议(reduce_outliers): {reduce_outliers_interface()}")
        lines.append(f"- 下一步建议(reduce_topics): {reduce_topics_interface()}")

    (output_dir / "analysis_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_run_summary(
    inspections: list[CandidateInspection],
    final_input_file: str,
    final_text_col: str,
    adaptive_triggered: bool,
    docs_count: int,
    topic_info_df: pd.DataFrame | None,
    outlier_df: pd.DataFrame | None,
    output_files: list[str],
    model_blocker: str | None,
) -> None:
    print("\n=== BERTopic Run Summary ===")
    print("扫描到的候选数据文件列表:")
    for inspection in inspections:
        print(f"- {inspection.file_path.name}")
    print(f"最终选择的输入文件名: {final_input_file}")
    print(f"最终选择的文本列名: {final_text_col}")
    print(f"是否触发二次清洗: {'是' if adaptive_triggered else '否'}")
    print(f"最终输入文档数量: {docs_count}")

    if model_blocker:
        print("主题数量（不含 -1）: 未生成")
        print("噪声数量: 未生成")
        print("噪声占比: 未生成")
        print("最大主题文档数: 未生成")
        print(f"阻塞原因: {model_blocker}")
    else:
        topic_count = int(topic_info_df.loc[topic_info_df["Topic"] != -1, "Topic"].nunique()) if topic_info_df is not None else 0
        outlier_count = len(outlier_df) if outlier_df is not None else 0
        outlier_ratio = outlier_count / docs_count if docs_count else 0
        max_topic_size = 0
        if topic_info_df is not None and not topic_info_df.empty:
            non_outliers = topic_info_df.loc[topic_info_df["Topic"] != -1, "Count"]
            max_topic_size = int(non_outliers.max()) if not non_outliers.empty else 0
        print(f"主题数量（不含 -1）: {topic_count}")
        print(f"噪声数量: {outlier_count}")
        print(f"噪声占比: {outlier_ratio:.2%}")
        print(f"最大主题文档数: {max_topic_size}")

    print("输出文件:")
    for file_name in output_files:
        print(f"- {file_name}")


def main() -> None:
    output_dir = Path.cwd()
    candidate_files = scan_candidate_files(output_dir)
    if not candidate_files:
        raise FileNotFoundError("当前目录未找到可用的数据文件（csv/xlsx/xls/parquet）。")

    inspections = [inspect_candidate_file(file_path) for file_path in candidate_files]
    selection = choose_best_input_source(inspections)
    selected_df = safe_read_table(selection.inspection.file_path)
    model_input_df, adaptive_triggered, readiness, adaptive_full_df = build_or_rebuild_model_input(
        selected_df, selection.text_column, selection
    )

    final_input_file = selection.inspection.file_path.name
    final_text_col = selection.text_column
    output_files = ["run_bertopic_analysis.py"]

    if adaptive_triggered and adaptive_full_df is not None:
        strategy_text = build_adaptive_preprocessing_strategy(selection, readiness, model_input_df, adaptive_full_df)
        export_adaptive_cleaned_files(output_dir, strategy_text, adaptive_full_df, model_input_df)
        final_input_file = "adaptive_model_input_for_bertopic.csv"
        final_text_col = "reason_clean_basic"
        output_files.extend(
            [
                "adaptive_preprocess_for_bertopic.py",
                "adaptive_full_processed_output.csv",
                "adaptive_model_input_for_bertopic.csv",
                "adaptive_preprocessing_strategy.md",
            ]
        )

    docs_df = model_input_df.copy()
    docs_df[final_text_col] = docs_df[final_text_col].apply(clean_text_basic)
    docs_df = docs_df.loc[docs_df[final_text_col].ne("")].reset_index(drop=True)
    docs = docs_df[final_text_col].tolist()

    print(f"最终使用的输入文件名: {final_input_file}")
    print(f"最终使用的文本列名: {final_text_col}")
    print(f"有效文档数: {len(docs)}")

    required_modules = {
        "bertopic": "bertopic",
        "sentence-transformers": "sentence_transformers",
        "umap-learn": "umap",
        "hdbscan": "hdbscan",
        "jieba": "jieba",
        "scikit-learn": "sklearn",
    }
    missing_modules = [
        package_name for package_name, module_name in required_modules.items() if not check_dependency(module_name)
    ]

    topic_info_df: pd.DataFrame | None = None
    document_topic_df: pd.DataFrame | None = None
    outlier_df: pd.DataFrame | None = None
    representative_df: pd.DataFrame | None = None
    keyword_df: pd.DataFrame | None = None
    model_blocker: str | None = None

    if missing_modules:
        model_blocker = "缺少本地依赖，无法在当前离线环境运行 BERTopic: " + ", ".join(missing_modules)
        export_summary(
            output_dir,
            inspections,
            selection,
            readiness,
            final_input_file,
            final_text_col,
            len(docs),
            adaptive_triggered,
            topic_info_df,
            outlier_df,
            model_blocker,
        )
        output_files.append("analysis_summary.md")
        print_run_summary(
            inspections,
            final_input_file,
            final_text_col,
            adaptive_triggered,
            len(docs),
            topic_info_df,
            outlier_df,
            output_files,
            model_blocker,
        )
        raise RuntimeError(model_blocker)

    config = {
        "embedding_model_name": "paraphrase-multilingual-MiniLM-L12-v2",
        "random_state": 42,
        "umap_n_neighbors": 15,
        "umap_n_components": 5,
        "umap_min_dist": 0.0,
        "umap_metric": "cosine",
        "hdbscan_min_cluster_size": 30,
        "hdbscan_min_samples": 5,
        "hdbscan_metric": "euclidean",
        "hdbscan_cluster_selection_method": "eom",
        "ngram_range": (1, 2),
        "min_df": 2,
    }

    topic_model = build_topic_model(config)
    fit_topic_model(topic_model, docs)

    metadata_columns = [final_text_col]
    for column in ("freq", "char_len", "is_too_short_lvl1", "is_too_short_lvl2", "is_low_info"):
        if column in docs_df.columns:
            metadata_columns.append(column)
    metadata_df = docs_df[metadata_columns].copy()

    topic_info_df = export_topic_info(output_dir, topic_model)
    document_topic_df = export_document_info(output_dir, topic_model, docs, metadata_df)
    outlier_df = export_outliers(output_dir, document_topic_df)
    representative_df = export_representative_samples(output_dir, document_topic_df)
    keyword_df = export_topic_keywords(output_dir, topic_model)
    output_files.extend(
        [
            "topic_info.csv",
            "document_topic_info.csv",
            "outlier_records.csv",
            "topic_representative_samples.csv",
            "topic_keywords.csv",
        ]
    )

    excel_name = export_excel_bundle(output_dir, topic_info_df, document_topic_df, outlier_df, representative_df, keyword_df)
    if excel_name:
        output_files.append(excel_name)

    saved_model_name = save_topic_model(output_dir, topic_model, config["embedding_model_name"])
    if saved_model_name:
        output_files.append(saved_model_name)

    output_files.extend(export_visualizations(output_dir, topic_model))

    export_summary(
        output_dir,
        inspections,
        selection,
        readiness,
        final_input_file,
        final_text_col,
        len(docs),
        adaptive_triggered,
        topic_info_df,
        outlier_df,
        model_blocker,
    )
    output_files.append("analysis_summary.md")

    print_run_summary(
        inspections,
        final_input_file,
        final_text_col,
        adaptive_triggered,
        len(docs),
        topic_info_df,
        outlier_df,
        output_files,
        model_blocker,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
