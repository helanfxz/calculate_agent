import re
from typing import Any, Dict, List, Optional, Tuple

import yaml
from rewards.calculator_reward_func import judge_tool_use, verify_correctness
from verifiers import RewardFunc
from verifiers.envs.multiturn_env import MultiTurnEnv

from environment.tools.calculator import Expression, calculate


class CalculatorEnv(MultiTurnEnv):
    def __init__(
        self,
        print_rollouts: bool = False,
        rollout_prefix: str = "[rollout]",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.print_rollouts = print_rollouts
        self.rollout_prefix = rollout_prefix
        self._last_logged_signature: Optional[Tuple[int, str]] = None

    def get_reward_funcs(self, **kwargs: Any) -> List[RewardFunc]:
        return [judge_tool_use, verify_correctness]

    def get_reward_weights(self, **kwargs: Any) -> List[float]:
        return [0.80, 0.20]

    def is_completed(self, messages: List[Dict[str, str]], **kwargs: Any) -> bool:
        content = messages[-1]["content"]
        self._log_assistant_message(messages, content)
        action_id, _ = self._extract_agent_action(content)
        return action_id != "calculator"

    def _build_env_resp_dict(self, content: str) -> Dict[str, str]:
        return {"role": "user", "content": content}

    def env_response(self, messages: List[Dict[str, str]], **kwargs: Any) -> Dict[str, str]:
        content = messages[-1]["content"]
        action_id, action_content = self._extract_agent_action(content)

        if action_id == "calculator":
            try:
                yaml_content = _extract_yaml_from_markdown(action_content)
                parsed_yaml = yaml.safe_load(yaml_content)
                expression = Expression.from_dict(parsed_yaml)
            except Exception as exc:
                self.logger.debug(f"Failed to parse calculator expression: {exc}")
                error_msg = "Error: Unable to parse yaml expression inside <calculator> tag."
                self._log_env_message(error_msg)
                return self._build_env_resp_dict(error_msg)

            try:
                result = calculate(expression)
                result_str = f"<output>{result}</output>"
                self._log_env_message(result_str)
                return self._build_env_resp_dict(result_str)
            except Exception as exc:
                self.logger.debug(f"Failed to calculate expression: {exc}")
                error_msg = f"Error: Unable to calculate the expression. Details: {str(exc)[0:100]}"
                self._log_env_message(error_msg)
                return self._build_env_resp_dict(error_msg)

        error_msg = "Error: No <calculator> tag found in the response."
        self._log_env_message(error_msg)
        return self._build_env_resp_dict(error_msg)

    def _extract_agent_action(self, content: str) -> Tuple[Optional[str], Optional[str]]:
        pattern = r"<([^>]+)>(.*?)</\1>"
        matches = re.findall(pattern, content, re.DOTALL)

        if not matches:
            return None, None

        if len(matches) > 1:
            self.logger.debug(f"Multiple tags. All tags found: {[match[0] for match in matches]}")

        return matches[0]

    def _log_assistant_message(self, messages: List[Dict[str, str]], content: str) -> None:
        if not self.print_rollouts:
            return

        signature = (len(messages), content)
        if signature == self._last_logged_signature:
            return

        self._last_logged_signature = signature
        print(f"{self.rollout_prefix} assistant:")
        print(content if content else "[empty reply]")

    def _log_env_message(self, content: str) -> None:
        if not self.print_rollouts:
            return

        print(f"{self.rollout_prefix} environment:")
        print(content)


def _extract_yaml_from_markdown(content: str) -> str:
    pattern = r"```(?:yaml)?\s*([\s\S]*?)\s*```"
    match = re.search(pattern, content)
    if match:
        return match.group(1).strip()
    return content
