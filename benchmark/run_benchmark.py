"""
Baseline benchmark for calculator agent models.

Metrics:
  - correctness_rate : final answer matches ground truth
  - tool_use_rate    : model attempted to call the calculator

Usage:
  uv run python benchmark/run_benchmark.py
"""

import csv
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

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TEST_CASES_PATH = Path(__file__).resolve().parent / "test_cases.csv"
SYSTEM_PROMPT_PATH = REPO_ROOT / "src" / "inference" / "calculator_system_message.md"
LOGS_DIR = Path(__file__).resolve().parent / "logs"

MODELS = [
    #"Dan-AiTuning/calculator_agent_qwen2.5_0.5b",
    "Dan-AiTuning/calculator_agent_qwen2.5_3b",
]
MAX_STEPS = 5
ANSWER_TOLERANCE = 0.1

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_test_cases() -> list[dict]:
    with open(TEST_CASES_PATH, newline="", encoding="utf-8") as f:
        return [
            {
                "id": int(row["id"]),
                "category": row["category"],
                "question": row["question"].strip(),
                "answer": float(row["answer"]),
            }
            for row in csv.DictReader(f)
        ]


def generate_reply(model, tokenizer, messages) -> str:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def extract_calculator_yaml(content: str) -> str | None:
    match = re.search(r"<calculator>(.*?)</calculator>", content, re.DOTALL)
    if not match:
        return None

    action_content = match.group(1)
    yaml_content = action_content.strip()
    code_match = re.search(r"```(?:yaml)?\s*([\s\S]*?)\s*```", yaml_content)
    if code_match:
        yaml_content = code_match.group(1).strip()

    return yaml_content


def try_run_calculator(content: str) -> str | None:
    """Execute calculator tool call. Returns the environment message."""
    yaml_content = extract_calculator_yaml(content)
    if yaml_content is None:
        return None

    try:
        parsed = yaml.safe_load(yaml_content)
        expression = Expression.from_dict(parsed)
        result = calculate(expression)
        return f"<output>{result}</output>"
    except Exception as exc:
        return f"Error: {exc}"


def extract_final_answer(content: str) -> float | None:
    numbers = re.findall(r"-?[\d,]*\.?\d+(?:[eE][-+]?\d+)?", content)
    if not numbers:
        return None
    try:
        return float(numbers[-1].replace(",", ""))
    except ValueError:
        return None


def is_correct(predicted: float | None, expected: float) -> bool:
    if predicted is None:
        return False
    return math.isclose(predicted, expected, rel_tol=0.0, abs_tol=ANSWER_TOLERANCE)


def model_name_to_log_path(model_name: str) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name).strip("._")
    return LOGS_DIR / f"{safe_name or 'model'}.log"


def write_failure_log(model_name: str, results: list[dict]) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = model_name_to_log_path(model_name)
    failed_results = [result for result in results if not result["is_correct"]]

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Failed cases: {len(failed_results)} / {len(results)}\n\n")

        if not failed_results:
            f.write("No failed cases.\n")
            return log_path

        for result in failed_results:
            f.write(f"[ID {result['id']}] {result['category']}\n")
            f.write(f"Question: {result['question']}\n")
            f.write(f"Expected: {result['expected']}\n")
            f.write(f"Predicted: {result['predicted']}\n")
            f.write("Calculator YAML:\n")
            f.write(f"{result['calculator_yaml'] or '[no calculator call]'}\n")
            f.write("\n" + "-" * 80 + "\n\n")

    return log_path


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------


def run_rollout(model, tokenizer, system_prompt: str, case: dict) -> dict:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": case["question"]},
    ]
    used_tool = False
    final_answer = None
    calculator_calls = []

    for _ in range(MAX_STEPS):
        reply = generate_reply(model, tokenizer, messages)
        messages.append({"role": "assistant", "content": reply})

        calculator_yaml = extract_calculator_yaml(reply)
        if calculator_yaml is not None:
            calculator_calls.append(calculator_yaml)

        env_msg = try_run_calculator(reply)
        if env_msg is not None:
            used_tool = True
            messages.append({"role": "user", "content": env_msg})
            continue

        final_answer = extract_final_answer(reply)
        break

    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "expected": case["answer"],
        "predicted": final_answer,
        "is_correct": is_correct(final_answer, case["answer"]),
        "used_tool": used_tool,
        "calculator_yaml": "\n\n---\n\n".join(calculator_calls),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    test_cases = load_test_cases()
    system_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")

    for model_name in MODELS:
        print(f"\nLoading: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto", trust_remote_code=True
        )
        model.eval()

        results = []
        for case in tqdm(test_cases):
            results.append(run_rollout(model, tokenizer, system_prompt, case))

        n = len(results)
        correctness_count = sum(r["is_correct"] for r in results)
        tool_use_count = sum(r["used_tool"] for r in results)
        correctness_rate = correctness_count / n
        tool_use_rate = tool_use_count / n
        log_path = write_failure_log(model_name, results)

        print(f"\n{'=' * 60}")
        print(f"Model : {model_name}")
        print(f"  correctness_rate : {correctness_rate:.1%}  ({correctness_count}/{n})")
        print(f"  tool_use_rate    : {tool_use_rate:.1%}  ({tool_use_count}/{n})")
        print(f"  failure_log      : {log_path}")
        print(
            f"\n  {'ID':<4} {'Category':<12} {'Correct':<10} "
            f"{'Tool':<8} {'Predicted':>12}  {'Expected':>12}"
        )
        print(f"  {'-' * 60}")
        for result in results:
            print(
                f"  {result['id']:<4} {result['category']:<12} "
                f"{'PASS' if result['is_correct'] else 'FAIL':<10} "
                f"{'YES' if result['used_tool'] else 'NO':<8} "
                f"{str(result['predicted']):>12}  {result['expected']:>12}"
            )
        print(f"{'=' * 60}")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
