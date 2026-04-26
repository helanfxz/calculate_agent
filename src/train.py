import argparse
import datetime
import os
import re
import sys
from pathlib import Path
from typing import Literal

import torch
import yaml
from datasets import Dataset, load_dataset
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig
from verifiers import GRPOTrainer as GRPOEnvTrainer
from verifiers import get_model_and_tokenizer

# Updated quick guide:
# - Prefer: uv run python src/train.py --mode train
# - Prefer: uv run python src/train.py --mode test
# - Test mode is interactive by default and loops until you type exit / quit.
# - The same question is sent to each model in DEFAULT_TEST_MODELS in order.

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from environment.calculator_env import CalculatorEnv
from environment.tools.calculator import Expression, calculate


load_dotenv()


DEFAULT_TEST_QUESTION = "What's the sum of 987 times 654, and 987 divided by the total of 321 and 11?"
DEFAULT_NUM_SAMPLES = 8
DEFAULT_MAX_STEPS = 5
DEFAULT_TRAIN_MODEL = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")
DEFAULT_TRAIN_DATASET = REPO_ROOT / "datasets" / "calculator_train.csv"
DEFAULT_SYSTEM_PROMPT = REPO_ROOT / "src" / "inference" / "calculator_system_message.md"
DEFAULT_TEST_MODELS = [
    "Dan-AiTuning/calculator_agent_qwen2.5_0.5b",
    "Dan-AiTuning/calculator_agent_qwen2.5_3b",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified entrypoint for calculator-agent training and testing."
    )
    parser.add_argument(
        "--mode",
        choices=["train", "test"],
        default="train",
        help="Run GRPO training or load model weights for testing.",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_TRAIN_MODEL,
        help="Base model used for training.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="Local model paths or Hugging Face model ids for test mode. If omitted, uses DEFAULT_TEST_MODELS.",
    )
    parser.add_argument(
        "--train-dataset-path",
        default=os.getenv("TRAIN_DSET_PATH"),
        help="Training dataset csv path. Falls back to datasets/calculator_train.csv.",
    )
    parser.add_argument(
        "--system-prompt-path",
        default=os.getenv("SYS_MSG_PATH"),
        help="System prompt path. Falls back to src/inference/calculator_system_message.md.",
    )
    parser.add_argument(
        "--question",
        default=DEFAULT_TEST_QUESTION,
        help="Question used for one-shot test mode or test-after-train.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="Maximum assistant turns for both training env and test-time rollout.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Maximum new tokens generated per assistant turn in test mode.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature in test mode. Use 0 for greedy decoding.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Top-p used when test mode sampling is enabled.",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
        help="Torch dtype used when loading models in test mode.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=DEFAULT_NUM_SAMPLES,
        help="Training-time GRPO generations per prompt.",
    )
    parser.add_argument(
        "--output-root",
        default="outputs",
        help="Directory used to store training runs.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional explicit training run name.",
    )
    parser.add_argument(
        "--print-rollouts",
        dest="print_rollouts",
        action="store_true",
        help="Print every assistant and environment step.",
    )
    parser.add_argument(
        "--no-print-rollouts",
        dest="print_rollouts",
        action="store_false",
        help="Disable step-by-step rollout printing.",
    )
    parser.set_defaults(print_rollouts=None)
    parser.add_argument(
        "--save-final-model",
        dest="save_final_model",
        action="store_true",
        help="Save a final Hugging Face model directory after training.",
    )
    parser.add_argument(
        "--no-save-final-model",
        dest="save_final_model",
        action="store_false",
        help="Skip saving a final model directory after training.",
    )
    parser.set_defaults(save_final_model=True)
    parser.add_argument(
        "--test-after-train",
        action="store_true",
        help="After training, immediately load the saved final model and run one test question.",
    )
    return parser.parse_args()


def resolve_existing_path(raw_path: str | None, fallback_path: Path) -> Path:
    if raw_path:
        candidate = Path(raw_path).expanduser()
        if candidate.exists():
            return candidate
    return fallback_path


def resolve_system_prompt_path(args: argparse.Namespace) -> Path:
    system_prompt_path = resolve_existing_path(args.system_prompt_path, DEFAULT_SYSTEM_PROMPT)
    if not system_prompt_path.exists():
        raise FileNotFoundError(f"System prompt not found: {system_prompt_path}")
    return system_prompt_path


def resolve_training_dataset_path(args: argparse.Namespace) -> Path:
    dataset_path = resolve_existing_path(args.train_dataset_path, DEFAULT_TRAIN_DATASET)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {dataset_path}")
    return dataset_path


def load_system_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_system_prompt_from_args(args: argparse.Namespace) -> str:
    return load_system_prompt(resolve_system_prompt_path(args))


def load_csv_dataset(file_path: Path, split: Literal["train", "eval"]) -> Dataset:
    return load_dataset("csv", data_files=str(file_path))[split]


def build_run_name(model_name: str, num_samples: int) -> str:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    model_short_name = model_name.rstrip("/").split("/")[-1]
    return f"{model_short_name}_calculator_samples{num_samples}_{timestamp}"


def resolve_dtype(dtype_name: str):
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32
    return "auto"


def extract_agent_action(content: str):
    matches = re.findall(r"<([^>]+)>(.*?)</\1>", content, re.DOTALL)
    if not matches:
        return None, None
    return matches[0]


def extract_yaml_from_markdown(content: str) -> str:
    match = re.search(r"```(?:yaml)?\s*([\s\S]*?)\s*```", content)
    if match:
        return match.group(1).strip()
    return content.strip()


def run_calculator_tool(content: str) -> str:
    action_id, action_content = extract_agent_action(content)
    if action_id != "calculator":
        return "Error: No <calculator> tag found in the response."

    try:
        parsed_yaml = yaml.safe_load(extract_yaml_from_markdown(action_content))
        expression = Expression.from_dict(parsed_yaml)
        result = calculate(expression)
        return f"<output>{result}</output>"
    except Exception as exc:
        return f"Error: {exc}"


def generate_reply(
    model,
    tokenizer,
    messages,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    do_sample = temperature > 0.0
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
        "do_sample": do_sample,
    }
    if do_sample:
        generation_kwargs["temperature"] = temperature
        generation_kwargs["top_p"] = top_p

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generation_kwargs)

    new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def should_print_rollouts(args: argparse.Namespace) -> bool:
    if args.print_rollouts is not None:
        return args.print_rollouts
    return args.mode == "test"


def build_training_args(
    run_name: str,
    output_dir: Path,
    calc_env: CalculatorEnv,
    num_samples: int,
) -> GRPOConfig:
    return GRPOConfig(
        output_dir=str(output_dir),
        run_name=run_name,
        learning_rate=1e-6,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        num_train_epochs=1,
        temperature=0.9,
        bf16=True,
        max_grad_norm=0.1,
        num_iterations=2,
        beta=0.002,
        max_prompt_length=1024,
        max_completion_length=500,
        per_device_train_batch_size=num_samples,
        num_generations=num_samples,
        gradient_accumulation_steps=1,
        gradient_checkpointing=True,
        save_strategy="steps",
        save_steps=100,
        save_only_model=True,
        save_total_limit=1,
        use_vllm=True,
        vllm_server_host="0.0.0.0",
        vllm_server_port=8000,
        vllm_gpu_memory_utilization=0.9,
        logging_steps=5,
        log_completions=True,
        report_to="wandb",
        reward_weights=calc_env.get_reward_weights(),
    )


def save_final_model(trainer, tokenizer, output_dir: Path) -> Path:
    final_model_dir = output_dir / "final_model"
    final_model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))
    return final_model_dir


def run_test_rollout(
    model_name: str,
    question: str,
    system_prompt: str,
    args: argparse.Namespace,
    model_index: int | None = None,
    total_models: int | None = None,
) -> None:
    print("=" * 100)
    if model_index is not None and total_models is not None:
        print(f"MODEL [{model_index}/{total_models}]: {model_name}")
    else:
        print(f"MODEL: {model_name}")
    print("=" * 100)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=resolve_dtype(args.dtype),
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]

    print("QUESTION:")
    print(question)

    final_reply = None

    for step in range(1, args.max_steps + 1):
        reply = generate_reply(
            model=model,
            tokenizer=tokenizer,
            messages=messages,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )

        print(f"\n--- Step {step}: assistant output ---")
        print(reply if reply else "[empty reply]")

        messages.append({"role": "assistant", "content": reply})
        action_id, _ = extract_agent_action(reply)

        if action_id == "calculator":
            env_reply = run_calculator_tool(reply)
            print(f"\n--- Step {step}: environment output ---")
            print(env_reply)
            messages.append({"role": "user", "content": env_reply})
            continue

        final_reply = reply
        break

    if final_reply is None:
        print("\nRESULT: stopped because max steps was reached before a final natural-language answer.")
    else:
        print("\nRESULT:")
        print(final_reply)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_test_mode(args: argparse.Namespace, models: list[str] | None = None) -> None:
    resolved_models = models or args.models or DEFAULT_TEST_MODELS
    if not resolved_models:
        raise ValueError("Test mode requires at least one model in --models or DEFAULT_TEST_MODELS.")

    system_prompt = load_system_prompt_from_args(args)
    interactive = models is None

    def ask_question() -> str | None:
        if not interactive:
            return args.question

        print("\nType a question and press Enter. Type 'exit' or 'quit' to stop.")
        user_question = input("Question> ").strip()
        if user_question.lower() in {"exit", "quit"}:
            return None
        if not user_question:
            return ""
        return user_question

    while True:
        question = ask_question()
        if question is None:
            print("Test mode exited.")
            break
        if not question:
            print("Please enter a non-empty question.")
            continue

        for index, model_name in enumerate(resolved_models):
            if index:
                print("\n" + "#" * 100 + "\n")
            run_test_rollout(
                model_name=model_name,
                question=question,
                system_prompt=system_prompt,
                args=args,
                model_index=index + 1,
                total_models=len(resolved_models),
            )

        if not interactive:
            break


def run_train_mode(args: argparse.Namespace) -> None:
    dataset_path = resolve_training_dataset_path(args)
    system_prompt_path = resolve_system_prompt_path(args)
    system_prompt = load_system_prompt_from_args(args)
    train_dataset = load_csv_dataset(dataset_path, split="train")

    run_name = args.run_name or build_run_name(args.model_name, args.num_samples)
    output_dir = Path(args.output_root) / run_name
    print_rollouts = should_print_rollouts(args)

    calc_env = CalculatorEnv(
        dataset=train_dataset,
        system_prompt=system_prompt,
        max_steps=args.max_steps,
        print_rollouts=print_rollouts,
    )
    training_args = build_training_args(
        run_name=run_name,
        output_dir=output_dir,
        calc_env=calc_env,
        num_samples=args.num_samples,
    )

    print(f"[train] model_name={args.model_name}")
    print(f"[train] dataset={dataset_path}")
    print(f"[train] system_prompt={system_prompt_path}")
    print(f"[train] output_dir={output_dir}")
    print(f"[train] print_rollouts={print_rollouts}")

    model, tokenizer = get_model_and_tokenizer(args.model_name)
    trainer = GRPOEnvTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=calc_env.get_reward_funcs(),
        env=calc_env,
        args=training_args,
        train_dataset=calc_env.dataset,
    )

    trainer.train()

    final_model_dir = None
    if args.save_final_model:
        final_model_dir = save_final_model(trainer, tokenizer, output_dir)
        print(f"[train] final_model_saved={final_model_dir}")

    if args.test_after_train:
        if final_model_dir is None:
            raise RuntimeError("Cannot test after train because --no-save-final-model was used.")
        print("\n" + "=" * 100)
        print("[train] loading final saved weights for test")
        print("=" * 100 + "\n")
        run_test_mode(args, models=[str(final_model_dir)])


def main() -> None:
    args = parse_args()
    if args.mode == "train":
        run_train_mode(args)
    else:
        run_test_mode(args)


if __name__ == "__main__":
    main()
