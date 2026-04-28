"""
Evaluate pre-RL and post-RL calculator-agent models on the README eval dataset.

Default dataset:
  benchmark/basic_calculations_eval.csv

Metrics:
  - accuracy_rate: final numeric answer matches the CSV answer
  - tool_use_rate: model emitted at least one <calculator>...</calculator> call

Default model groups:
  - Qwen2.5 0.5B before RL
  - Qwen2.5 0.5B after RL
  - Qwen2.5 3B before RL
  - Qwen2.5 3B after RL

Usage:
  uv run python benchmark/evaluate_pre_post.py

Quick smoke test:
  uv run python benchmark/evaluate_pre_post.py --limit 10
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from environment.tools.calculator import Expression, calculate


EVAL_DATASET_PATH = Path(__file__).resolve().parent / "basic_calculations_eval.csv"
SYSTEM_PROMPT_PATH = REPO_ROOT / "src" / "inference" / "calculator_system_message.md"
LOG_DIR = Path(__file__).resolve().parent / "logs" / "eval_pre_post"

MODEL_GROUPS = [
    {
        "label": "qwen2.5_0.5b_pre_rl",
        "size": "0.5B",
        "stage": "pre_rl",
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
    },
    {
        "label": "qwen2.5_0.5b_post_rl",
        "size": "0.5B",
        "stage": "post_rl",
        "model_id": "Dan-AiTuning/calculator_agent_qwen2.5_0.5b",
    },
    {
        "label": "qwen2.5_3b_pre_rl",
        "size": "3B",
        "stage": "pre_rl",
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
    },
    {
        "label": "qwen2.5_3b_post_rl",
        "size": "3B",
        "stage": "post_rl",
        "model_id": "Dan-AiTuning/calculator_agent_qwen2.5_3b",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate pre/post RL calculator-agent accuracy and tool-use rate."
    )
    parser.add_argument(
        "--dataset",
        default=str(EVAL_DATASET_PATH),
        help="Eval CSV path. Expected columns: prompt/question and answer.",
    )
    parser.add_argument(
        "--system-prompt",
        default=str(SYSTEM_PROMPT_PATH),
        help="Calculator-agent system prompt path.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=[group["label"] for group in MODEL_GROUPS],
        help="Optional subset of model labels to evaluate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N examples for quick testing.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=5,
        help="Maximum assistant turns per question.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum generated tokens per assistant turn.",
    )
    parser.add_argument(
        "--answer-tolerance",
        type=float,
        default=0.1,
        help="Absolute tolerance for numeric answer comparison.",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
        help="Torch dtype for model loading.",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="device_map passed to from_pretrained.",
    )
    return parser.parse_args()


def resolve_dtype(dtype_name: str):
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32
    return "auto"


def load_eval_cases(dataset_path: Path, limit: int | None) -> list[dict]:
    with dataset_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    cases = []
    for index, row in enumerate(rows, start=1):
        question = (row.get("prompt") or row.get("question") or "").strip()
        if not question:
            raise ValueError(
                f"Missing prompt/question column value at row {index}: {row}"
            )

        answer_text = row.get("answer")
        if answer_text is None:
            raise ValueError("Eval CSV must contain an answer column.")

        cases.append(
            {
                "id": index,
                "question": question,
                "expression": row.get("expression", ""),
                "answer": float(answer_text),
            }
        )

    if limit is not None:
        cases = cases[:limit]
    return cases


def build_prompt_from_messages(tokenizer, messages: list[dict]) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    # Fallback for non-chat base models if the model list is changed later.
    chunks = []
    for message in messages:
        role = message["role"].upper()
        chunks.append(f"[{role}]\n{message['content']}")
    chunks.append("[ASSISTANT]\n")
    return "\n\n".join(chunks)


def generate_reply(model, tokenizer, messages: list[dict], max_new_tokens: int) -> str:
    prompt = build_prompt_from_messages(tokenizer, messages)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def extract_calculator_yaml(content: str) -> str | None:
    match = re.search(r"<calculator>(.*?)</calculator>", content, re.DOTALL)
    if not match:
        return None

    yaml_content = match.group(1).strip()
    code_match = re.search(r"```(?:yaml)?\s*([\s\S]*?)\s*```", yaml_content)
    if code_match:
        yaml_content = code_match.group(1).strip()
    return yaml_content


def run_calculator_yaml(yaml_content: str) -> tuple[str, bool]:
    try:
        parsed = yaml.safe_load(yaml_content)
        expression = Expression.from_dict(parsed)
        result = calculate(expression)
        return f"<output>{result}</output>", True
    except Exception as exc:
        return f"Error: {exc}", False


def extract_final_answer(content: str) -> float | None:
    numbers = re.findall(r"-?[\d,]*\.?\d+(?:[eE][-+]?\d+)?", content)
    if not numbers:
        return None
    try:
        return float(numbers[-1].replace(",", ""))
    except ValueError:
        return None


def is_correct(predicted: float | None, expected: float, tolerance: float) -> bool:
    if predicted is None:
        return False
    return math.isclose(predicted, expected, rel_tol=0.0, abs_tol=tolerance)


def run_rollout(
    model,
    tokenizer,
    system_prompt: str,
    case: dict,
    max_steps: int,
    max_new_tokens: int,
    answer_tolerance: float,
) -> dict:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": case["question"]},
    ]
    tool_calls = []
    calculator_errors = []
    final_answer = None
    final_response = ""

    for step in range(1, max_steps + 1):
        reply = generate_reply(
            model=model,
            tokenizer=tokenizer,
            messages=messages,
            max_new_tokens=max_new_tokens,
        )
        messages.append({"role": "assistant", "content": reply})

        calculator_yaml = extract_calculator_yaml(reply)
        if calculator_yaml is not None:
            env_msg, success = run_calculator_yaml(calculator_yaml)
            tool_calls.append(
                {
                    "step": step,
                    "yaml": calculator_yaml,
                    "success": success,
                    "environment_message": env_msg,
                }
            )
            if not success:
                calculator_errors.append(env_msg)
            messages.append({"role": "user", "content": env_msg})
            continue

        final_response = reply
        final_answer = extract_final_answer(reply)
        break

    return {
        "id": case["id"],
        "question": case["question"],
        "expression": case["expression"],
        "expected": case["answer"],
        "predicted": final_answer,
        "is_correct": is_correct(final_answer, case["answer"], answer_tolerance),
        "used_tool": len(tool_calls) > 0,
        "tool_call_count": len(tool_calls),
        "calculator_error_count": len(calculator_errors),
        "tool_calls": tool_calls,
        "final_response": final_response,
    }


def safe_label(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")


def write_model_log(group: dict, results: list[dict], summary: dict) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"{safe_label(group['label'])}.log"
    failed_results = [result for result in results if not result["is_correct"]]

    with path.open("w", encoding="utf-8") as f:
        f.write(f"Label: {group['label']}\n")
        f.write(f"Model: {group['model_id']}\n")
        f.write(f"Size: {group['size']}\n")
        f.write(f"Stage: {group['stage']}\n")
        f.write(json.dumps(summary, ensure_ascii=False, indent=2))
        f.write("\n\n")

        if not failed_results:
            f.write("No failed cases.\n")
            return path

        f.write("FAILED CASES\n")
        f.write("=" * 80 + "\n\n")
        for result in failed_results:
            f.write(f"[ID {result['id']}]\n")
            f.write(f"Question: {result['question']}\n")
            f.write(f"Expression: {result['expression']}\n")
            f.write(f"Expected: {result['expected']}\n")
            f.write(f"Predicted: {result['predicted']}\n")
            f.write(f"Used tool: {result['used_tool']}\n")
            f.write(f"Tool calls: {result['tool_call_count']}\n")
            f.write("Calculator YAML:\n")
            if result["tool_calls"]:
                for call in result["tool_calls"]:
                    f.write(f"\n--- step {call['step']} success={call['success']} ---\n")
                    f.write(call["yaml"])
                    f.write("\n")
                    f.write(f"Environment: {call['environment_message']}\n")
            else:
                f.write("[no calculator call]\n")
            f.write("Final response:\n")
            f.write(result["final_response"] or "[no final response]")
            f.write("\n\n" + "-" * 80 + "\n\n")

    return path


def write_summary_csv(summaries: list[dict]) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / "summary.csv"
    columns = [
        "label",
        "model_id",
        "size",
        "stage",
        "total",
        "correct",
        "accuracy_rate",
        "tool_used",
        "tool_use_rate",
        "avg_tool_calls",
        "calculator_errors",
        "log_path",
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summaries)

    return path


def summarize_results(group: dict, results: list[dict]) -> dict:
    total = len(results)
    correct = sum(result["is_correct"] for result in results)
    tool_used = sum(result["used_tool"] for result in results)
    tool_calls = sum(result["tool_call_count"] for result in results)
    calculator_errors = sum(result["calculator_error_count"] for result in results)

    return {
        "label": group["label"],
        "model_id": group["model_id"],
        "size": group["size"],
        "stage": group["stage"],
        "total": total,
        "correct": correct,
        "accuracy_rate": correct / total if total else 0.0,
        "tool_used": tool_used,
        "tool_use_rate": tool_used / total if total else 0.0,
        "avg_tool_calls": tool_calls / total if total else 0.0,
        "calculator_errors": calculator_errors,
    }


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset).expanduser()
    system_prompt_path = Path(args.system_prompt).expanduser()

    if not dataset_path.exists():
        raise FileNotFoundError(f"Eval dataset not found: {dataset_path}")
    if not system_prompt_path.exists():
        raise FileNotFoundError(f"System prompt not found: {system_prompt_path}")

    cases = load_eval_cases(dataset_path, args.limit)
    system_prompt = system_prompt_path.read_text(encoding="utf-8")
    selected_labels = set(args.models or [group["label"] for group in MODEL_GROUPS])
    selected_groups = [
        group for group in MODEL_GROUPS if group["label"] in selected_labels
    ]

    summaries = []
    for group in selected_groups:
        print(f"\nLoading {group['label']}: {group['model_id']}")
        tokenizer = AutoTokenizer.from_pretrained(
            group["model_id"], trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            group["model_id"],
            torch_dtype=resolve_dtype(args.dtype),
            device_map=args.device_map,
            trust_remote_code=True,
        )
        model.eval()

        results = []
        for case in tqdm(cases, desc=f"Evaluating {group['label']}"):
            results.append(
                run_rollout(
                    model=model,
                    tokenizer=tokenizer,
                    system_prompt=system_prompt,
                    case=case,
                    max_steps=args.max_steps,
                    max_new_tokens=args.max_new_tokens,
                    answer_tolerance=args.answer_tolerance,
                )
            )

        summary = summarize_results(group, results)
        log_path = write_model_log(group, results, summary)
        summary["log_path"] = str(log_path)
        summaries.append(summary)

        print(f"\n{'=' * 80}")
        print(f"Label : {summary['label']}")
        print(f"Model : {summary['model_id']}")
        print(f"Stage : {summary['stage']}")
        print(f"  accuracy_rate : {summary['accuracy_rate']:.1%} ({summary['correct']}/{summary['total']})")
        print(f"  tool_use_rate : {summary['tool_use_rate']:.1%} ({summary['tool_used']}/{summary['total']})")
        print(f"  avg_tool_calls: {summary['avg_tool_calls']:.2f}")
        print(f"  calc_errors   : {summary['calculator_errors']}")
        print(f"  log_path      : {log_path}")
        print(f"{'=' * 80}")

        del model
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_path = write_summary_csv(summaries)
    print(f"\nSummary CSV: {summary_path}")


if __name__ == "__main__":
    main()
