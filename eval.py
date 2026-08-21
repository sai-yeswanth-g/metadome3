import os
import glob
import argparse
from typing import List, Dict, Any, Tuple
from pydantic import BaseModel, Field, ConfigDict

# Import necessary components from main.py
from main import StructuredLLMClient, CadSufficiencyPipeline, FinalSufficiencyScore


class ReasonMatchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    is_match: bool = Field(
        ...,
        description="True if generated reasoning matches ground truth reasoning semantically",
    )
    explanation: str = Field(
        ..., description="Short explanation of why it matches or fails to match"
    )


def parse_ground_truth(gt_path: str) -> Tuple[str, List[str]]:
    """
    Parses <base_name>.txt file.
    Line 1: YES or NO
    Subsequent lines: Ground truth reasoning
    """
    with open(gt_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    if not lines:
        raise ValueError(f"Ground truth file is empty: {gt_path}")

    gt_sufficiency = lines[0].upper()
    if gt_sufficiency not in ["YES", "NO"]:
        raise ValueError(f"First line of GT must be YES or NO, got: {gt_sufficiency}")

    gt_reasons = lines[1:] if len(lines) > 1 else []
    return gt_sufficiency, gt_reasons


def match_reasons_llm(
    llm_client: StructuredLLMClient,
    predicted_reason: str,
    ground_truth_reasons: List[str],
) -> bool:
    """
    Uses LM Studio local LLM to verify if predicted reasoning aligns 
    with the ground truth reasons.
    """
    gt_text = (
        "\n".join(f"- {r}" for r in ground_truth_reasons)
        if ground_truth_reasons
        else "None provided."
    )

    prompt = (
        f"You are an expert evaluator assessing CAD sufficiency analysis.\n\n"
        f"GROUND TRUTH REASONS:\n{gt_text}\n\n"
        f"PREDICTED REASON:\n- {predicted_reason}\n\n"
        f"Does the PREDICTED REASON capture the essential points or semantic meaning described "
        f"in the GROUND TRUTH REASONS? Answer with `is_match: true` if they semantically agree, "
        f"or `is_match: false` if key discrepancies or contradictions exist."
    )

    system_prompt = (
        "You are a strict, objective reasoning auditor for engineering drawing quality evaluation."
    )

    try:
        match_res = llm_client.call_structured(
            prompt=prompt,
            schema=ReasonMatchResult,
            system_prompt=system_prompt,
        )
        return match_res.is_match
    except Exception as e:
        print(f"Error during Local LLM reason evaluation: {e}")
        return False


def calculate_metrics(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
    """Calculates precision, recall, f1, and accuracy."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def print_metrics_table(title: str, metrics: Dict[str, float]):
    """Formatted terminal output for metrics."""
    print(f"\n==========================================")
    print(f" {title.upper()} PERFORMANCE")
    print("==========================================")
    print(f" Precision : {metrics['precision'] * 100:6.2f}%")
    print(f" Recall    : {metrics['recall'] * 100:6.2f}%")
    print(f" F1-Score  : {metrics['f1'] * 100:6.2f}%")
    print(f" Accuracy  : {metrics['accuracy'] * 100:6.2f}%")
    print("==========================================")


def run_evaluation(data_dir: str, llm_client: StructuredLLMClient):
    # Find all supported image files
    supported_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    all_image_paths = []
    for ext in supported_exts:
        all_image_paths.extend(glob.glob(os.path.join(data_dir, ext)))
        all_image_paths.extend(glob.glob(os.path.join(data_dir, ext.upper())))

    # Filter strictly for images that have a corresponding .txt annotation file
    valid_pairs = []
    for img_path in sorted(list(set(all_image_paths))):
        base_path, _ = os.path.splitext(img_path)
        gt_path = f"{base_path}.txt"
        if os.path.exists(gt_path):
            valid_pairs.append((img_path, gt_path))

    if not valid_pairs:
        print(f"No valid image + .txt annotation pairs found in: {data_dir}")
        return

    pipeline = CadSufficiencyPipeline(llm_client=llm_client)

    # Confusion matrix counters for Sufficiency (YES = Positive)
    suff_tp = suff_fp = suff_fn = suff_tn = 0

    # Confusion matrix counters for Reasoning Match (Match = Positive)
    reason_tp = reason_fp = reason_fn = reason_tn = 0

    print(
        f"\nFound {len(valid_pairs)} annotated images in '{data_dir}'. Starting Evaluation...\n"
    )

    for idx, (img_path, gt_path) in enumerate(valid_pairs, 1):
        try:
            gt_sufficiency, gt_reasons = parse_ground_truth(gt_path)
        except Exception as e:
            print(
                f"[{idx}/{len(valid_pairs)}] Skipping {os.path.basename(img_path)}: Error parsing GT -> {e}"
            )
            continue

        print(f"[{idx}/{len(valid_pairs)}] Running Inference: {os.path.basename(img_path)}")
        pred_result: FinalSufficiencyScore = pipeline.run(img_path)

        # 1. Evaluate Sufficiency Decision
        pred_suff = pred_result.is_sufficient.upper()

        if pred_suff == "YES" and gt_sufficiency == "YES":
            suff_tp += 1
        elif pred_suff == "YES" and gt_sufficiency == "NO":
            suff_fp += 1
        elif pred_suff == "NO" and gt_sufficiency == "YES":
            suff_fn += 1
        elif pred_suff == "NO" and gt_sufficiency == "NO":
            suff_tn += 1

        # 2. Evaluate Reasoning Match using Local LM Studio LLM
        reason_matched = match_reasons_llm(
            llm_client=llm_client,
            predicted_reason=pred_result.reasoning,
            ground_truth_reasons=gt_reasons,
        )

        if reason_matched:
            if pred_suff == gt_sufficiency:
                reason_tp += 1
            else:
                reason_fp += 1
        else:
            if pred_suff == gt_sufficiency:
                reason_fn += 1
            else:
                reason_tn += 1

        print(f"  └─ GT Sufficiency: {gt_sufficiency} | Pred Sufficiency: {pred_suff}")
        print(
            f"  └─ Local LLM Reason Match: {'MATCH' if reason_matched else 'NO MATCH'}\n"
        )

    # Compute & Print Metrics
    suff_metrics = calculate_metrics(suff_tp, suff_fp, suff_fn, suff_tn)
    reason_metrics = calculate_metrics(reason_tp, reason_fp, reason_fn, reason_tn)

    print_metrics_table("1. Sufficiency Decision (YES/NO)", suff_metrics)
    print_metrics_table("2. Reasoning Match (LM Studio Local LLM)", reason_metrics)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate CAD Sufficiency Pipeline on annotated images"
    )
    parser.add_argument(
        "folder", help="Path to directory containing images and .txt ground truth files"
    )
    args = parser.parse_args()

    base_url = os.getenv("MODEL_BASE_URL", "http://localhost:1234/v1")
    api_key = os.getenv("MODEL_API_KEY", "lm-studio")
    model_name = os.getenv("MODEL_NAME", "local-model")

    llm_client = StructuredLLMClient(
        base_url=base_url, model_name=model_name, api_key=api_key
    )

    run_evaluation(data_dir=args.folder, llm_client=llm_client)


if __name__ == "__main__":
    main()