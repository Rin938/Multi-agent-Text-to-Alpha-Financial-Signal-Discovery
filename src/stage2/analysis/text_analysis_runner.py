# src/stage2/analysis/text_analysis_runner.py

from __future__ import annotations

import argparse
import json
import traceback
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .context_node import DocumentContextNode, DocumentContext
from .document_feature_write_node import DocumentFeatureWriteNode
from .text_analysis_agent import TextAnalysisAgent


# ============================================================
# Helpers
# ============================================================

DEFAULT_MODEL_NAME = "gpt-4.1-mini"
DEFAULT_OUTPUT_PATH = "data/stage2/document_features.parquet"
DEFAULT_DEBUG_DIR = "data/stage2/debug_text_analysis"


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_to_serializable(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): safe_to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [safe_to_serializable(x) for x in obj]
    if isinstance(obj, tuple):
        return [safe_to_serializable(x) for x in obj]
    if is_dataclass(obj):
        return safe_to_serializable(asdict(obj))
    return str(obj)


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(safe_to_serializable(obj), f, ensure_ascii=False, indent=2)


def load_document_master(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"document_master not found: {path}")
    return pd.read_parquet(path)


def filter_document_master(
    df: pd.DataFrame,
    *,
    doc_group: Optional[str] = None,
    doc_type: Optional[str] = None,
    stock_id: Optional[str] = None,
    announcement_id: Optional[str] = None,
    only_success_status: bool = False,
    exclude_low_text: bool = False,
) -> pd.DataFrame:
    out = df.copy()

    if doc_group is not None:
        out = out[out["doc_group"] == doc_group]

    if doc_type is not None:
        out = out[out["doc_type"] == doc_type]

    if stock_id is not None:
        out = out[out["stock_id"] == stock_id]

    if announcement_id is not None:
        out = out[out["announcement_id"] == announcement_id]

    if only_success_status and "status" in out.columns:
        out = out[out["status"] == "SUCCESS"]

    if exclude_low_text and "is_low_text" in out.columns:
        out = out[out["is_low_text"] != 1]

    return out.reset_index(drop=True)


def sample_document_master(
    df: pd.DataFrame,
    *,
    n: Optional[int] = None,
    random_state: int = 42,
    sample_mode: str = "head",
) -> pd.DataFrame:
    if n is None or n >= len(df):
        return df.reset_index(drop=True)

    if sample_mode == "head":
        return df.head(n).reset_index(drop=True)

    if sample_mode == "random":
        return df.sample(n=n, random_state=random_state).reset_index(drop=True)

    raise ValueError("sample_mode must be one of {'head', 'random'}")


def summarize_run(feature_df: pd.DataFrame) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "n_rows": int(len(feature_df)),
        "parse_status_counts": {},
        "doc_group_counts": {},
        "doc_type_counts_top20": {},
        "avg_processed_text_len": None,
        "avg_materiality_score": None,
        "avg_confidence": None,
        "parse_failed_rows": 0,
    }

    if len(feature_df) == 0:
        return summary

    if "parse_status" in feature_df.columns:
        summary["parse_status_counts"] = (
            feature_df["parse_status"].value_counts(dropna=False).to_dict()
        )
        summary["parse_failed_rows"] = int((feature_df["parse_status"] == "failed").sum())

    if "doc_group" in feature_df.columns:
        summary["doc_group_counts"] = feature_df["doc_group"].value_counts(dropna=False).to_dict()

    if "doc_type" in feature_df.columns:
        summary["doc_type_counts_top20"] = (
            feature_df["doc_type"].value_counts(dropna=False).head(20).to_dict()
        )

    if "processed_text_len" in feature_df.columns and len(feature_df) > 0:
        summary["avg_processed_text_len"] = float(feature_df["processed_text_len"].fillna(0).mean())

    if "materiality_score" in feature_df.columns and len(feature_df) > 0:
        summary["avg_materiality_score"] = float(feature_df["materiality_score"].fillna(0).mean())

    if "confidence" in feature_df.columns and len(feature_df) > 0:
        summary["avg_confidence"] = float(feature_df["confidence"].fillna(0).mean())

    return summary


# ============================================================
# Core runner
# ============================================================

def run_text_analysis_batch(
    *,
    document_master_path: str | Path,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    debug_dir: str | Path = DEFAULT_DEBUG_DIR,
    model_name: str = DEFAULT_MODEL_NAME,
    prompt_version: Optional[str] = None,
    n: Optional[int] = None,
    sample_mode: str = "head",
    random_state: int = 42,
    doc_group: Optional[str] = None,
    doc_type: Optional[str] = None,
    stock_id: Optional[str] = None,
    announcement_id: Optional[str] = None,
    only_success_status: bool = False,
    exclude_low_text: bool = False,
    write_mode: str = "overwrite",
    save_debug_json: bool = True,
    stop_on_error: bool = False,
    print_every: int = 1,
) -> Dict[str, Any]:
    """
    Main batch runner for Stage2 document-level analysis.

    Pipeline:
        document_master.parquet
            -> DocumentContextNode
            -> TextAnalysisAgent
            -> DocumentFeatureWriteNode
            -> document_features.parquet
    """
    debug_dir = ensure_dir(debug_dir)
    df = load_document_master(document_master_path)

    df = filter_document_master(
        df,
        doc_group=doc_group,
        doc_type=doc_type,
        stock_id=stock_id,
        announcement_id=announcement_id,
        only_success_status=only_success_status,
        exclude_low_text=exclude_low_text,
    )

    df = sample_document_master(
        df,
        n=n,
        random_state=random_state,
        sample_mode=sample_mode,
    )

    context_node = DocumentContextNode()
    agent = TextAnalysisAgent(model_name=model_name)
    writer = DocumentFeatureWriteNode(output_path=output_path)

    rows: List[Dict[str, Any]] = []
    debug_records: List[Dict[str, Any]] = []

    total = len(df)
    print(f"[Runner] selected_rows={total}")

    for i, (_, row) in enumerate(df.iterrows(), start=1):
        announcement_id = str(row["announcement_id"])
        row_doc_group = str(row["doc_group"])
        row_doc_type = str(row["doc_type"])
        row_title = str(row["title"])

        if print_every > 0 and (i == 1 or i % print_every == 0 or i == total):
            print(
                f"[Runner] {i}/{total} "
                f"announcement_id={announcement_id} "
                f"doc_group={row_doc_group} "
                f"doc_type={row_doc_type}"
            )

        try:
            context = context_node.build_context(row)

            run_result = agent.analyze(context)

            feature_row = writer.build_row_from_agent_result(
                run_result,
                model_name=model_name,
                prompt_version=prompt_version,
            )
            rows.append(feature_row)

            debug_record = {
                "announcement_id": announcement_id,
                "status": "success",
                "doc_group": row_doc_group,
                "doc_type": row_doc_type,
                "title": row_title,
                "source_text_len": context.source_text_len,
                "processed_text_len": context.processed_text_len,
                "selected_sections": context.selected_sections,
                "extraction_notes": context.extraction_notes,
                "prompt_name": context.prompt_name,
                "parse_status": feature_row.get("parse_status"),
                "materiality_score": feature_row.get("materiality_score"),
                "confidence": feature_row.get("confidence"),
                "summary": feature_row.get("summary"),
            }
            debug_records.append(debug_record)

            if save_debug_json:
                save_json(
                    {
                        "document_context": context.to_dict(),
                        "analysis_output": run_result.call_result.analysis.model_dump(),
                        "document_feature_row": feature_row,
                    },
                    debug_dir / f"{announcement_id}.json",
                )

        except Exception as e:
            err_text = f"{type(e).__name__}: {e}"
            tb_text = traceback.format_exc()

            # best effort: try to preserve a failed row
            try:
                context = context_node.build_context(row)
                feature_row = writer.build_failed_row(
                    context=context,
                    model_name=model_name,
                    prompt_version=prompt_version,
                    parse_error=err_text,
                )
                rows.append(feature_row)

                debug_record = {
                    "announcement_id": announcement_id,
                    "status": "failed",
                    "doc_group": row_doc_group,
                    "doc_type": row_doc_type,
                    "title": row_title,
                    "error": err_text,
                }
                debug_records.append(debug_record)

                if save_debug_json:
                    save_json(
                        {
                            "row": row.to_dict(),
                            "document_context": context.to_dict(),
                            "error": err_text,
                            "traceback": tb_text,
                            "document_feature_row": feature_row,
                        },
                        debug_dir / f"{announcement_id}_FAILED.json",
                    )

            except Exception as inner_e:
                inner_err = f"{type(inner_e).__name__}: {inner_e}"
                debug_record = {
                    "announcement_id": announcement_id,
                    "status": "hard_failed",
                    "doc_group": row_doc_group,
                    "doc_type": row_doc_type,
                    "title": row_title,
                    "error": err_text,
                    "secondary_error": inner_err,
                }
                debug_records.append(debug_record)

                if save_debug_json:
                    save_json(
                        {
                            "row": row.to_dict(),
                            "error": err_text,
                            "secondary_error": inner_err,
                            "traceback": tb_text,
                        },
                        debug_dir / f"{announcement_id}_HARD_FAILED.json",
                    )

            if stop_on_error:
                raise

    feature_df = writer.write_rows(
        rows,
        mode=write_mode,
        deduplicate_on=["announcement_id"],
    )

    debug_df = pd.DataFrame(debug_records)
    debug_csv_path = debug_dir / "run_debug_summary.csv"
    debug_df.to_csv(debug_csv_path, index=False, encoding="utf-8-sig")

    summary = summarize_run(feature_df)

    run_meta = {
        "document_master_path": str(document_master_path),
        "output_path": str(output_path),
        "debug_dir": str(debug_dir),
        "model_name": model_name,
        "prompt_version": prompt_version,
        "selected_rows": total,
        "doc_group_filter": doc_group,
        "doc_type_filter": doc_type,
        "stock_id_filter": stock_id,
        "announcement_id_filter": announcement_id,
        "only_success_status": only_success_status,
        "exclude_low_text": exclude_low_text,
        "sample_mode": sample_mode,
        "n": n,
        "random_state": random_state,
        "write_mode": write_mode,
        "save_debug_json": save_debug_json,
        "stop_on_error": stop_on_error,
        "summary": summary,
    }

    save_json(run_meta, debug_dir / "run_meta.json")

    print("[Runner] done.")
    print(json.dumps(run_meta["summary"], ensure_ascii=False, indent=2))

    return {
        "feature_df": feature_df,
        "debug_df": debug_df,
        "run_meta": run_meta,
    }


# ============================================================
# CLI
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Stage2 document-level text analysis.")

    parser.add_argument(
        "--document-master-path",
        type=str,
        default="data/stage2/document_master.parquet",
        help="Path to document_master.parquet",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to output document_features.parquet",
    )
    parser.add_argument(
        "--debug-dir",
        type=str,
        default=DEFAULT_DEBUG_DIR,
        help="Directory to save per-document debug artifacts",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="OpenAI model name",
    )
    parser.add_argument(
        "--prompt-version",
        type=str,
        default=None,
        help="Prompt version tag written into output rows",
    )

    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="Number of rows to run",
    )
    parser.add_argument(
        "--sample-mode",
        type=str,
        default="head",
        choices=["head", "random"],
        help="Sampling mode",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed when sample-mode=random",
    )

    parser.add_argument(
        "--doc-group",
        type=str,
        default=None,
        choices=["report", "event", "governance"],
        help="Filter by doc_group",
    )
    parser.add_argument(
        "--doc-type",
        type=str,
        default=None,
        help="Filter by doc_type",
    )
    parser.add_argument(
        "--stock-id",
        type=str,
        default=None,
        help="Filter by stock_id, e.g. 688002.SH",
    )
    parser.add_argument(
        "--announcement-id",
        type=str,
        default=None,
        help="Filter by announcement_id",
    )

    parser.add_argument(
        "--only-success-status",
        action="store_true",
        help="Only run rows with status == SUCCESS in document_master",
    )
    parser.add_argument(
        "--exclude-low-text",
        action="store_true",
        help="Exclude rows with is_low_text == 1 if available",
    )

    parser.add_argument(
        "--write-mode",
        type=str,
        default="overwrite",
        choices=["append", "overwrite"],
        help="Parquet writing mode",
    )
    parser.add_argument(
        "--save-debug-json",
        action="store_true",
        help="Save per-document debug JSON files",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop the batch immediately on first error",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=1,
        help="Progress print frequency",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    run_text_analysis_batch(
        document_master_path=args.document_master_path,
        output_path=args.output_path,
        debug_dir=args.debug_dir,
        model_name=args.model_name,
        prompt_version=args.prompt_version,
        n=args.n,
        sample_mode=args.sample_mode,
        random_state=args.random_state,
        doc_group=args.doc_group,
        doc_type=args.doc_type,
        stock_id=args.stock_id,
        announcement_id=args.announcement_id,
        only_success_status=args.only_success_status,
        exclude_low_text=args.exclude_low_text,
        write_mode=args.write_mode,
        save_debug_json=args.save_debug_json,
        stop_on_error=args.stop_on_error,
        print_every=args.print_every,
    )


if __name__ == "__main__":
    main()

# import pandas as pd

# df = pd.read_parquet("data/stage2/document_features.parquet")

# cols = [
#     "announcement_id",
#     "title",
#     "event_type",
#     "primary_topic",
#     "materiality_score",
#     "confidence",
#     "earnings_signal",
#     "growth_signal",
#     "profitability_signal",
#     "risk_signal",
#     "financing_signal",
#     "innovation_signal",
#     "shareholder_alignment_signal",
#     "governance_quality_signal",
#     "emerging_signal_1_name",
#     "emerging_signal_1_value",
#     "summary",
# ]

# print(df[cols].to_string(index=False))

# import pandas as pd

# df = pd.read_parquet("data/stage2/document_features_governance.parquet")
# cols = [
#     "announcement_id", "title", "event_type", "primary_topic",
#     "materiality_score", "confidence",
#     "earnings_signal", "growth_signal", "profitability_signal",
#     "risk_signal", "financing_signal", "innovation_signal",
#     "shareholder_alignment_signal", "governance_quality_signal",
#     "emerging_signal_1_name", "emerging_signal_1_value",
#     "summary"
# ]
# print(df[cols].to_string(index=False))