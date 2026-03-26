from __future__ import annotations

import importlib.util
import re
import sys
import unicodedata
from pathlib import Path

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "缺少依赖 pandas，请先安装后再运行：pip install pandas openpyxl"
    ) from exc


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

OUTPUT_CSV_FILENAMES = {
    "full_processed_output.csv",
    "model_input_for_bertopic.csv",
    "short_text_records.csv",
    "low_info_records.csv",
    "dropped_records.csv",
}

PUNCT_TO_SPACE_RE = re.compile(r"[，,。；;：:、（）()【】［］\[\]]+")
QUOTE_RE = re.compile(r"[\"“”‘’'`]+")
WHITESPACE_RE = re.compile(r"\s+")


def find_single_csv_file(directory: Path) -> Path:
    """Find the only CSV file in the current directory."""
    csv_files = sorted(
        file_path
        for file_path in directory.iterdir()
        if file_path.is_file() and file_path.suffix.lower() == ".csv"
        and file_path.name not in OUTPUT_CSV_FILENAMES
    )

    if not csv_files:
        raise FileNotFoundError(f"当前目录 {directory} 下没有找到 CSV 文件。")

    if len(csv_files) > 1:
        file_names = ", ".join(file_path.name for file_path in csv_files)
        raise RuntimeError(
            f"当前目录 {directory} 下发现多个 CSV 文件，无法自动判断输入文件：{file_names}"
        )

    return csv_files[0]


def load_csv(file_path: Path) -> pd.DataFrame:
    """Load CSV with a few common encodings and ensure it has at least one column."""
    candidate_encodings = ("utf-8-sig", "utf-8", "gb18030", "gbk")
    errors: list[str] = []

    for encoding in candidate_encodings:
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            if df.shape[1] == 0:
                raise ValueError("CSV 文件存在，但没有可读取的列。")
            return df
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"CSV 文件为空，无法读取：{file_path.name}") from exc
        except UnicodeDecodeError as exc:
            errors.append(f"{encoding}: {exc}")
        except Exception as exc:
            errors.append(f"{encoding}: {type(exc).__name__}: {exc}")

    error_text = " | ".join(errors)
    raise ValueError(f"无法读取 CSV 文件 {file_path.name}。尝试的编码及错误：{error_text}")


def is_missing_text(value: object) -> bool:
    """Identify raw empty values before cleaning."""
    if value is None:
        return True
    if pd.isna(value):
        return True

    text = str(value)
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    return text.strip() == ""


def clean_text_basic(text: object) -> str:
    """
    Apply only technical cleaning:
    - empty recognition
    - NFKC normalization
    - replace line breaks / tabs with spaces
    - light punctuation cleanup
    - compress whitespace
    """
    if is_missing_text(text):
        return ""

    cleaned = str(text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = cleaned.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    cleaned = QUOTE_RE.sub("", cleaned)
    cleaned = PUNCT_TO_SPACE_RE.sub(" ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned)
    cleaned = cleaned.strip()
    return cleaned


LOW_INFO_PHRASES_CLEANED = {clean_text_basic(phrase) for phrase in LOW_INFO_PHRASES}


def mark_low_info(text: str) -> int:
    """Mark low-information phrases only; do not delete them."""
    return int(text in LOW_INFO_PHRASES_CLEANED)


def build_full_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Build the full preprocessing table from the first column."""
    first_column_name = raw_df.columns[0]
    full_df = raw_df.iloc[:, [0]].copy()
    full_df = full_df.rename(columns={first_column_name: "reason_raw"})
    full_df.insert(0, "id", range(1, len(full_df) + 1))

    raw_empty_mask = full_df["reason_raw"].apply(is_missing_text)
    full_df["reason_clean_basic"] = full_df["reason_raw"].apply(clean_text_basic)
    clean_empty_mask = full_df["reason_clean_basic"].eq("")

    full_df["char_len"] = (
        full_df["reason_clean_basic"].str.replace(" ", "", regex=False).str.len()
    )
    full_df["is_empty"] = (raw_empty_mask | clean_empty_mask).astype(int)
    full_df["is_too_short_lvl1"] = full_df["char_len"].le(2).astype(int)
    full_df["is_too_short_lvl2"] = full_df["char_len"].between(3, 4).astype(int)
    full_df["is_low_info"] = full_df["reason_clean_basic"].apply(mark_low_info)

    duplicate_freq = full_df["reason_clean_basic"].value_counts(dropna=False)
    full_df["exact_duplicate_freq"] = (
        full_df["reason_clean_basic"].map(duplicate_freq).fillna(0).astype(int)
    )
    full_df["is_exact_duplicate"] = full_df["exact_duplicate_freq"].gt(1).astype(int)

    full_df["drop_flag"] = 0
    full_df["drop_reason"] = ""
    full_df.loc[raw_empty_mask, ["drop_flag", "drop_reason"]] = [1, "empty_raw"]
    full_df.loc[
        (~raw_empty_mask) & clean_empty_mask, ["drop_flag", "drop_reason"]
    ] = [1, "empty_after_clean"]

    ordered_columns = [
        "id",
        "reason_raw",
        "reason_clean_basic",
        "char_len",
        "is_empty",
        "is_too_short_lvl1",
        "is_too_short_lvl2",
        "is_low_info",
        "is_exact_duplicate",
        "exact_duplicate_freq",
        "drop_flag",
        "drop_reason",
    ]
    return full_df[ordered_columns]


def build_model_input(full_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare deduplicated modeling input for later BERTopic use."""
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
    return model_input_df


def export_outputs(
    output_dir: Path, full_df: pd.DataFrame, model_input_df: pd.DataFrame
) -> None:
    """Export CSV outputs and try exporting an Excel workbook."""
    short_text_df = full_df.loc[
        full_df["is_too_short_lvl1"].eq(1) | full_df["is_too_short_lvl2"].eq(1)
    ].copy()
    low_info_df = full_df.loc[full_df["is_low_info"].eq(1)].copy()
    dropped_df = full_df.loc[full_df["drop_flag"].eq(1)].copy()

    output_mapping = {
        "full_processed_output.csv": full_df,
        "model_input_for_bertopic.csv": model_input_df,
        "short_text_records.csv": short_text_df,
        "low_info_records.csv": low_info_df,
        "dropped_records.csv": dropped_df,
    }

    for file_name, df in output_mapping.items():
        df.to_csv(output_dir / file_name, index=False, encoding="utf-8-sig")

    excel_path = output_dir / "preprocessing_summary.xlsx"
    if importlib.util.find_spec("openpyxl") is None:
        print("警告: 未检测到 openpyxl，已跳过 Excel 汇总文件导出。")
        return

    try:
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            full_df.to_excel(writer, sheet_name="full_processed", index=False)
            model_input_df.to_excel(writer, sheet_name="model_input", index=False)
            short_text_df.to_excel(writer, sheet_name="short_text", index=False)
            low_info_df.to_excel(writer, sheet_name="low_info", index=False)
            dropped_df.to_excel(writer, sheet_name="dropped", index=False)
    except Exception as exc:
        print(f"警告: Excel 汇总文件导出失败，已继续完成 CSV 导出。原因: {exc}")


def print_summary(full_df: pd.DataFrame, model_input_df: pd.DataFrame, input_file: Path) -> None:
    """Print a concise summary for terminal output."""
    original_total = len(full_df)
    dropped_count = int(full_df["drop_flag"].sum())
    retained_count = int((full_df["drop_flag"] == 0).sum())
    short_lvl1_count = int(full_df["is_too_short_lvl1"].sum())
    short_lvl2_count = int(full_df["is_too_short_lvl2"].sum())
    low_info_count = int(full_df["is_low_info"].sum())

    non_empty_unique = (
        full_df.loc[full_df["reason_clean_basic"].ne(""), ["reason_clean_basic", "exact_duplicate_freq"]]
        .drop_duplicates(subset=["reason_clean_basic"])
    )
    duplicate_unique_count = int(non_empty_unique["exact_duplicate_freq"].gt(1).sum())

    print("\n=== Preprocessing Summary ===")
    print(f"原始总行数: {original_total}")
    print(f"空值/清洗后为空条数: {dropped_count}")
    print(f"有效保留条数: {retained_count}")
    print(f"完全重复文本的唯一数量: {duplicate_unique_count}")
    print(f"去重后建模输入条数: {len(model_input_df)}")
    print(f"极短文本数量（char_len <= 2）: {short_lvl1_count}")
    print(f"偏短文本数量（3 <= char_len <= 4）: {short_lvl2_count}")
    print(f"低信息文本数量: {low_info_count}")
    print(f"drop_flag == 1 的数量: {dropped_count}")
    print(f"自动识别到的输入 CSV 文件名: {input_file.name}")


def main() -> None:
    workdir = Path.cwd()
    input_file = find_single_csv_file(workdir)
    raw_df = load_csv(input_file)
    full_df = build_full_table(raw_df)
    model_input_df = build_model_input(full_df)
    export_outputs(workdir, full_df, model_input_df)
    print_summary(full_df, model_input_df, input_file)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)
