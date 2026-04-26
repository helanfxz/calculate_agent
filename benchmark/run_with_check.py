"""
Benchmark with prompt-based pre-execution self-check.

This is the stage-1 reflection test:
  1. The model first generates a <calculator> YAML call.
  2. Before executing the calculator, the same model checks whether that YAML
     fully represents the original question.
  3. The checker must either output <check>ok</check> or a corrected
     <calculator>...</calculator> call.
  4. Only the accepted/corrected YAML is executed.

This script intentionally does not use heuristic checks such as "all numbers
must appear" or "all operations must appear" as hard blockers. Those checks can
misjudge valid expressions, so this script tests whether the model itself can
reflect on the candidate YAML.

Usage:
  uv run python benchmark/run_with_check.py
"""

import csv
import math
import re
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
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
    "Dan-AiTuning/calculator_agent_qwen2.5_0.5b",
    "Dan-AiTuning/calculator_agent_qwen2.5_3b",
]

MAX_STEPS = 6
MAX_SELF_CHECKS_PER_CALL = 1
MAX_STRUCTURE_RETRIES = 1
ANSWER_TOLERANCE = 0.1
ALLOWED_OPERATIONS = {"add", "subtract", "multiply", "divide"}
NUMBER_PATTERN = re.compile(r"(?<![\w.])-?(?:\d+(?:,\d{3})*|\d+)(?:\.\d+)?(?!\w)")

SELF_CHECK_SYSTEM_PROMPT = """
You are a strict checker for calculator tool calls.

The calculator tool accepts exactly these operations:
- add
- subtract
- multiply
- divide

Your task is not to compute the final numeric answer. Your task is to compare
the original question with a candidate calculator YAML call and decide whether
the YAML fully represents the math requested by the question.

Be conservative:
- If the candidate YAML is already reasonable, output <check>ok</check>.
- Only correct the YAML when you are confident it is wrong or incomplete.
- Do not invent numbers or placeholder words such as "value".
- Corrected YAML must use only add, subtract, multiply, and divide.
- Corrected YAML must not contain duplicate keys.

Allowed responses:
1. If the candidate YAML is correct and complete, output exactly:
<check>ok</check>

2. If the candidate YAML is wrong or incomplete, output only the corrected
<calculator>...</calculator> call.

Do not explain your reasoning. Do not output the final numeric answer.
""".strip()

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


def generate_reply(model, tokenizer, messages: list[dict]) -> str:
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

    yaml_content = match.group(1).strip()
    code_match = re.search(r"```(?:yaml)?\s*([\s\S]*?)\s*```", yaml_content)
    if code_match:
        yaml_content = code_match.group(1).strip()

    return yaml_content


class UniqueKeyLoader(yaml.SafeLoader):
    pass


def construct_mapping_without_duplicate_keys(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    construct_mapping_without_duplicate_keys,
)


def parse_yaml_without_duplicate_keys(yaml_content: str):
    return yaml.load(yaml_content, Loader=UniqueKeyLoader)


def validate_expression_structure(node, path: str = "root") -> str | None:
    if not isinstance(node, dict):
        return f"{path} must be a dictionary with operation and operands"

    if "operation" not in node:
        return f"{path} is missing operation"
    if "operands" not in node:
        return f"{path} is missing operands"

    operation = node["operation"]
    operands = node["operands"]

    if operation not in ALLOWED_OPERATIONS:
        return (
            f"{path} has unsupported operation {operation!r}; "
            f"allowed operations are {sorted(ALLOWED_OPERATIONS)}"
        )
    if not isinstance(operands, list):
        return f"{path}.operands must be a list"
    if not operands:
        return f"{path}.operands must not be empty"

    for index, operand in enumerate(operands, start=1):
        operand_path = f"{path}.operands[{index}]"
        if isinstance(operand, dict):
            issue = validate_expression_structure(operand, operand_path)
            if issue:
                return issue
        elif not isinstance(operand, (int, float)) or isinstance(operand, bool):
            return f"{operand_path} must be a number or nested operation"

    return None


def validate_calculator_yaml(yaml_content: str) -> str | None:
    try:
        parsed = parse_yaml_without_duplicate_keys(yaml_content)
    except Exception as exc:
        return f"YAML parsing failed: {exc}"

    return validate_expression_structure(parsed)


def normalize_number(value) -> str | None:
    try:
        decimal_value = Decimal(str(value).replace(",", ""))
    except (InvalidOperation, ValueError):
        return None

    if decimal_value == decimal_value.to_integral_value():
        return str(decimal_value.quantize(Decimal("1")))

    normalized = format(decimal_value.normalize(), "f")
    return normalized.rstrip("0").rstrip(".")


def extract_numbers_from_text(text: str) -> set[str]:
    numbers = set()
    for match in NUMBER_PATTERN.finditer(text):
        normalized = normalize_number(match.group())
        if normalized is not None:
            numbers.add(normalized)
    return numbers


def extract_numbers_from_yaml_node(node) -> Counter:
    numbers = Counter()

    if isinstance(node, (int, float)) and not isinstance(node, bool):
        normalized = normalize_number(node)
        if normalized is not None:
            numbers[normalized] += 1
    elif isinstance(node, dict):
        for value in node.values():
            numbers.update(extract_numbers_from_yaml_node(value))
    elif isinstance(node, list):
        for item in node:
            numbers.update(extract_numbers_from_yaml_node(item))

    return numbers


def extract_numbers_from_yaml(yaml_content: str) -> Counter:
    try:
        parsed = parse_yaml_without_duplicate_keys(yaml_content)
    except Exception:
        return Counter()
    return extract_numbers_from_yaml_node(parsed)


def validate_correction_safety(
    question: str, candidate_yaml: str, corrected_yaml: str
) -> str | None:
    """
    Conservative guard for prompt self-check corrections.

    It does not decide semantic correctness. It only rejects risky corrections
    that drop numbers from the original candidate or invent numbers not present
    in either the candidate or the question.
    """
    question_numbers = extract_numbers_from_text(question)
    candidate_numbers = extract_numbers_from_yaml(candidate_yaml)
    corrected_numbers = extract_numbers_from_yaml(corrected_yaml)

    for number, count in candidate_numbers.items():
        if corrected_numbers[number] < count:
            return (
                "Correction dropped a number from the original calculator YAML: "
                f"{number}"
            )

    allowed_numbers = set(candidate_numbers) | question_numbers
    invented_numbers = sorted(
        number for number in corrected_numbers if number not in allowed_numbers
    )
    if invented_numbers:
        return f"Correction introduced numbers not in the question: {invented_numbers}"

    return None


def has_ok_check(content: str) -> bool:
    return re.search(r"<check>\s*ok\s*</check>", content, re.IGNORECASE) is not None


def wrap_calculator_yaml(yaml_content: str) -> str:
    return f"<calculator>\n{yaml_content.strip()}\n</calculator>"


def build_self_check_prompt(question: str, candidate_yaml: str) -> str:
    return f"""
Original question:
{question}

Candidate calculator YAML:
<calculator>
{candidate_yaml.strip()}
</calculator>

Check whether the candidate YAML fully represents the original question.

If it is correct and complete, output exactly:
<check>ok</check>

If it is wrong or incomplete, output only the corrected <calculator>...</calculator> call.
""".strip()


def run_self_check(model, tokenizer, question: str, candidate_yaml: str) -> dict:
    """
    Ask the model to check its own calculator YAML before execution.

    The checker receives only the original question and candidate YAML. It does
    not receive the ground-truth answer or calculator output.
    """
    selected_yaml = candidate_yaml
    status = "accepted_without_check"
    checker_reply = ""
    validation_issue = None

    for _ in range(MAX_SELF_CHECKS_PER_CALL):
        check_messages = [
            {"role": "system", "content": SELF_CHECK_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_self_check_prompt(question, selected_yaml),
            },
        ]
        checker_reply = generate_reply(model, tokenizer, check_messages)

        corrected_yaml = extract_calculator_yaml(checker_reply)
        if corrected_yaml is not None:
            validation_issue = validate_calculator_yaml(corrected_yaml)
            if validation_issue is None:
                validation_issue = validate_correction_safety(
                    question, candidate_yaml, corrected_yaml
                )

            if validation_issue is None:
                selected_yaml = corrected_yaml
                status = "corrected"
            else:
                # A structurally invalid correction is worse than no correction.
                selected_yaml = candidate_yaml
                status = "rejected_invalid_correction"
            break

        if has_ok_check(checker_reply):
            validation_issue = validate_calculator_yaml(candidate_yaml)
            status = "accepted" if validation_issue is None else "accepted_invalid_candidate"
            break

        # Invalid checker output should not overwrite the original tool call.
        status = "invalid_checker_output"
        break

    return {
        "status": status,
        "candidate_yaml": candidate_yaml,
        "selected_yaml": selected_yaml,
        "checker_reply": checker_reply,
        "validation_issue": validation_issue,
    }


def build_structure_error_prompt(issue: str) -> str:
    return f"""
<error>
Your calculator YAML cannot be executed:
{issue}
</error>

Rewrite the calculator call using only these operations:
- add
- subtract
- multiply
- divide

Output only one corrected <calculator>...</calculator> call.
Do not provide the final numeric answer yet.
""".strip()


def try_run_calculator_yaml(yaml_content: str) -> tuple[str, bool]:
    """Execute calculator YAML. Returns (environment_message, success)."""
    try:
        parsed = parse_yaml_without_duplicate_keys(yaml_content)
        validation_issue = validate_expression_structure(parsed)
        if validation_issue:
            raise ValueError(validation_issue)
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


def is_correct(predicted: float | None, expected: float) -> bool:
    if predicted is None:
        return False
    return math.isclose(predicted, expected, rel_tol=0.0, abs_tol=ANSWER_TOLERANCE)


def model_name_to_log_path(model_name: str) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name).strip("._")
    return LOGS_DIR / f"{safe_name or 'model'}_self_check.log"


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------


def run_rollout_with_check(model, tokenizer, system_prompt: str, case: dict) -> dict:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": case["question"]},
    ]

    final_answer = None
    final_response = ""
    tool_calls = []
    self_checks = []
    used_tool = False
    structure_retry_count = 0

    for step in range(1, MAX_STEPS + 1):
        reply = generate_reply(model, tokenizer, messages)
        calculator_yaml = extract_calculator_yaml(reply)

        if calculator_yaml is None:
            messages.append({"role": "assistant", "content": reply})
            final_response = reply
            final_answer = None
            break

        candidate_validation_issue = validate_calculator_yaml(calculator_yaml)
        if candidate_validation_issue is not None:
            messages.append({"role": "assistant", "content": reply})
            self_checks.append(
                {
                    "status": "blocked_invalid_candidate",
                    "candidate_yaml": calculator_yaml,
                    "selected_yaml": calculator_yaml,
                    "checker_reply": "",
                    "validation_issue": candidate_validation_issue,
                    "step": step,
                }
            )

            if structure_retry_count < MAX_STRUCTURE_RETRIES:
                structure_retry_count += 1
                messages.append(
                    {
                        "role": "user",
                        "content": build_structure_error_prompt(
                            candidate_validation_issue
                        ),
                    }
                )
                continue

            final_response = reply
            final_answer = extract_final_answer(reply)
            break

        check_result = run_self_check(
            model=model,
            tokenizer=tokenizer,
            question=case["question"],
            candidate_yaml=calculator_yaml,
        )
        self_checks.append({**check_result, "step": step})

        selected_yaml = check_result["selected_yaml"]
        selected_reply = (
            wrap_calculator_yaml(selected_yaml)
            if check_result["status"] == "corrected"
            else reply
        )

        messages.append({"role": "assistant", "content": selected_reply})
        env_msg, success = try_run_calculator_yaml(selected_yaml)
        messages.append({"role": "user", "content": env_msg})

        used_tool = True
        tool_calls.append(
            {
                "step": step,
                "candidate_yaml": calculator_yaml,
                "selected_yaml": selected_yaml,
                "self_check_status": check_result["status"],
                "validation_issue": check_result["validation_issue"],
                "calculator_success": success,
                "calculator_output": env_msg,
            }
        )

    corrected_by_self_check = any(
        check["status"] == "corrected" for check in self_checks
    )

    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "expected": case["answer"],
        "predicted": final_answer,
        "is_correct": is_correct(final_answer, case["answer"]),
        "used_tool": used_tool,
        "tool_calls_count": len(tool_calls),
        "self_check_count": len(self_checks),
        "corrected_by_self_check": corrected_by_self_check,
        "self_checks": self_checks,
        "tool_calls": tool_calls,
        "final_response": final_response,
        "total_steps": step,
    }


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def write_detailed_log(model_name: str, results: list[dict]) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = model_name_to_log_path(model_name)

    failed_results = [result for result in results if not result["is_correct"]]
    corrected_results = [
        result for result in results if result.get("corrected_by_self_check", False)
    ]
    corrected_success_results = [
        result
        for result in corrected_results
        if result["is_correct"]
    ]

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"Model: {model_name}\n")
        f.write("Mode: Prompt self-check before calculator execution\n")
        f.write(f"Total cases: {len(results)}\n")
        f.write(f"Failed cases: {len(failed_results)}\n")
        f.write(f"Cases with self-check correction: {len(corrected_results)}\n")
        f.write(
            "Correct cases after self-check correction: "
            f"{len(corrected_success_results)}\n\n"
        )

        if corrected_results:
            f.write("=" * 80 + "\n")
            f.write("SELF-CHECK CORRECTIONS\n")
            f.write("=" * 80 + "\n\n")
            for result in corrected_results:
                write_result_summary(f, result)
                write_self_check_details(f, result)
                f.write("\n" + "-" * 80 + "\n\n")

        if failed_results:
            f.write("=" * 80 + "\n")
            f.write("FAILED CASES\n")
            f.write("=" * 80 + "\n\n")
            for result in failed_results:
                write_result_summary(f, result)
                write_self_check_details(f, result)
                f.write("\n" + "-" * 80 + "\n\n")

        if not failed_results and not corrected_results:
            f.write("All cases passed without self-check corrections.\n")

    return log_path


def write_result_summary(f, result: dict) -> None:
    marker = "PASS" if result["is_correct"] else "FAIL"
    f.write(f"[ID {result['id']}] {result['category']} {marker}\n")
    f.write(f"Question: {result['question']}\n")
    f.write(f"Expected: {result['expected']}\n")
    f.write(f"Predicted: {result['predicted']}\n")
    f.write(f"Tool calls: {result['tool_calls_count']}\n")
    f.write(f"Self-check calls: {result['self_check_count']}\n")
    f.write(f"Total steps: {result['total_steps']}\n")
    if result.get("final_response"):
        f.write("Final response:\n")
        for line in result["final_response"].splitlines():
            f.write(f"  {line}\n")
    f.write("\n")


def write_self_check_details(f, result: dict) -> None:
    if not result["self_checks"]:
        f.write("No self-check triggered.\n")
        return

    f.write("Self-check process:\n")
    for check in result["self_checks"]:
        f.write(f"\n  Step {check['step']}\n")
        f.write(f"  Status: {check['status']}\n")
        if check.get("validation_issue"):
            f.write(f"  Validation issue: {check['validation_issue']}\n")
        f.write("  Candidate YAML:\n")
        for line in check["candidate_yaml"].splitlines():
            f.write(f"    {line}\n")

        f.write("  Checker reply:\n")
        for line in check["checker_reply"].splitlines():
            f.write(f"    {line}\n")

        if check["selected_yaml"] != check["candidate_yaml"]:
            f.write("  Selected YAML:\n")
            for line in check["selected_yaml"].splitlines():
                f.write(f"    {line}\n")

    if result["tool_calls"]:
        f.write("\nExecuted calculator calls:\n")
        for call in result["tool_calls"]:
            f.write(f"\n  Step {call['step']}\n")
            f.write(f"  Self-check status: {call['self_check_status']}\n")
            if call.get("validation_issue"):
                f.write(f"  Validation issue: {call['validation_issue']}\n")
            f.write(f"  Calculator success: {call['calculator_success']}\n")
            f.write("  Executed YAML:\n")
            for line in call["selected_yaml"].splitlines():
                f.write(f"    {line}\n")
            f.write("  Calculator output:\n")
            for line in call["calculator_output"].splitlines():
                f.write(f"    {line}\n")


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
        for case in tqdm(test_cases, desc="Running self-check benchmark"):
            results.append(run_rollout_with_check(model, tokenizer, system_prompt, case))

        n = len(results)
        correctness_count = sum(result["is_correct"] for result in results)
        tool_use_count = sum(result["used_tool"] for result in results)
        self_check_count = sum(result["self_check_count"] for result in results)
        correction_count = sum(
            result["corrected_by_self_check"] for result in results
        )

        correctness_rate = correctness_count / n
        tool_use_rate = tool_use_count / n
        avg_self_checks = self_check_count / n
        log_path = write_detailed_log(model_name, results)

        print(f"\n{'=' * 70}")
        print(f"Model : {model_name}")
        print("Mode  : Prompt self-check before calculator execution")
        print(f"  correctness_rate      : {correctness_rate:.1%}  ({correctness_count}/{n})")
        print(f"  tool_use_rate         : {tool_use_rate:.1%}  ({tool_use_count}/{n})")
        print(f"  avg_self_checks       : {avg_self_checks:.2f}")
        print(f"  self_check_corrections: {correction_count}")
        print(f"  detailed_log          : {log_path}")
        print(f"{'=' * 70}")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
