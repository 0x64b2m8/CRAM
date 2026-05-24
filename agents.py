import concurrent.futures
import json
import os
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import httpx
import openai
import re
from colorama import Fore, Style

from prompts import (
    DATA_TEAM_PROMPT,
    RISK_TEAM_PROMPTS,
    REWARD_TEAM_PROMPT,
    DEBATE_PROMPT,
    MANAGER_TOOL_SELECTION_PROMPT,
    MANAGER_PROMPT,
    REFLECTOR_PROMPT
)


# 修改 agents.py 中的 LLMAgent 类
class LLMAgent:
    # 新增 enable_thinking 参数，默认为 False
    def __init__(
        self,
        model,
        api_key,
        base_url=None,
        enable_thinking=False,
        wire_api="chat_completions",
        reasoning_effort=None,
        disable_response_storage=False,
    ):
        self.model = model
        self.enable_thinking = enable_thinking
        self.wire_api = (wire_api or "chat_completions").strip().lower()
        self.reasoning_effort = reasoning_effort
        self.disable_response_storage = disable_response_storage
        self.api_key = api_key
        self.base_url = base_url.rstrip("/") if base_url else None
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url if base_url else None
        )

    @staticmethod
    def _extract_responses_text(response):
        output_text = getattr(response, "output_text", None)
        if output_text:
            return output_text.strip()

        chunks = []
        for item in getattr(response, "output", []) or []:
            if getattr(item, "type", None) != "message":
                continue
            for content in getattr(item, "content", []) or []:
                text = getattr(content, "text", None)
                if text:
                    chunks.append(str(text).strip())

        return "\n".join(chunk for chunk in chunks if chunk).strip()

    @staticmethod
    def _collect_stream_text(stream):
        chunks = []
        fallback_text = ""

        for event in stream:
            event_type = getattr(event, "type", None)
            if event_type == "response.output_text.delta":
                delta = getattr(event, "delta", None)
                if delta:
                    chunks.append(str(delta))
            elif event_type == "response.output_text.done":
                text = getattr(event, "text", None)
                if text:
                    fallback_text = str(text).strip()

        combined = "".join(chunks).strip()
        return combined or fallback_text

    def _query_responses_api(self, system_prompt, user_content, temperature):
        if not self.base_url:
            raise ValueError("Responses API requires a base_url.")

        payload = {
            "model": self.model,
            "input": [
                {
                    "type": "message",
                    "role": "developer",
                    "content": [
                        {
                            "type": "input_text",
                            "text": system_prompt,
                        }
                    ],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": user_content,
                        }
                    ],
                },
            ],
            "temperature": temperature,
            "stream": True,
        }
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        if self.disable_response_storage:
            payload["store"] = False
        if self.enable_thinking:
            payload["enable_thinking"] = self.enable_thinking

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        chunks = []
        fallback_text = ""
        current_event = None

        with httpx.Client(timeout=httpx.Timeout(60.0, connect=20.0)) as client:
            with client.stream(
                "POST",
                f"{self.base_url}/responses",
                headers=headers,
                json=payload,
            ) as response:
                response.raise_for_status()
                for raw_line in response.iter_lines():
                    if not raw_line:
                        continue

                    line = raw_line.strip()
                    if line.startswith("event:"):
                        current_event = line.split(":", 1)[1].strip()
                        continue
                    if not line.startswith("data:"):
                        continue

                    data_text = line.split(":", 1)[1].strip()
                    if data_text == "[DONE]":
                        break

                    try:
                        event_payload = json.loads(data_text)
                    except json.JSONDecodeError:
                        continue

                    event_type = event_payload.get("type") or current_event
                    if event_type == "response.output_text.delta":
                        delta = event_payload.get("delta")
                        if delta:
                            chunks.append(str(delta))
                    elif event_type == "response.output_text.done":
                        text = event_payload.get("text")
                        if text:
                            fallback_text = str(text).strip()

        combined = "".join(chunks).strip()
        return combined or fallback_text

    @retry(
        retry=retry_if_exception_type((
            openai.RateLimitError,
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.APIStatusError,
            httpx.HTTPError,
        )),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(8)
    )
    def query(self, system_prompt, user_content, temperature=0.3):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        try:
            if self.wire_api == "responses":
                response_text = self._query_responses_api(system_prompt, user_content, temperature)
                if response_text:
                    return response_text
                return "ERROR: LLM Query Failed"

            request_kwargs = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "seed": 42,
            }
            if self.reasoning_effort and self.model.startswith("gpt-5"):
                request_kwargs["reasoning_effort"] = self.reasoning_effort
            if self.enable_thinking:
                request_kwargs["extra_body"] = {"enable_thinking": self.enable_thinking}

            response = self.client.chat.completions.create(**request_kwargs)
            return response.choices[0].message.content
        except Exception as e:
            if isinstance(e, openai.APIStatusError):
                status_code = getattr(e, "status_code", None)
                if status_code == 429 or (status_code is not None and status_code >= 500):
                    print(f"{Fore.YELLOW}[OpenAI HTTP {status_code}] Retrying...{Style.RESET_ALL}", flush=True)
                    raise e
            elif isinstance(e, httpx.HTTPStatusError):
                status_code = e.response.status_code
                if status_code == 429 or status_code >= 500:
                    print(f"{Fore.YELLOW}[HTTP {status_code}] Retrying...{Style.RESET_ALL}", flush=True)
                    raise e
            elif isinstance(e, httpx.HTTPError):
                print(f"{Fore.YELLOW}[HTTP Transport Error] Retrying...{Style.RESET_ALL}", flush=True)
                raise e
            elif isinstance(e, (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError)):
                print(f"{Fore.YELLOW}[OpenAI Transport/Timeout] Retrying...{Style.RESET_ALL}", flush=True)
                raise e
            if "429" in str(e) or "Rate limit" in str(e):
                print(f"{Fore.YELLOW}[Rate Limit Hit] Retrying...{Style.RESET_ALL}", flush=True)
                raise e
            print(f"{Fore.RED}[LLM Error ({self.model})] {e}{Style.RESET_ALL}", flush=True)
            return "ERROR: LLM Query Failed"


# 修改 agents.py 中的 AgentFactory 类
class AgentFactory:
    def __init__(self, config, logger=None):
        self.config = config
        self.logger = logger

        api_config = config.get('api_keys', {})
        provider_name = (
            config.get('model_provider')
            or api_config.get('model_provider')
            or config.get('agent_params', {}).get('model_provider')
        )
        provider_config = config.get('model_providers', {}).get(provider_name, {}) if provider_name else {}

        api_key = (
            api_config.get('openai')
            or provider_config.get('api_key')
            or config.get('openai_api_key')
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("CRS_API_KEY")
        )
        base_url = (
            provider_config.get('base_url')
            or api_config.get('base_url')
            or os.environ.get("OPENAI_BASE_URL")
        )
        main_model_name = config['agent_params']['model']
        wire_api = provider_config.get('wire_api', api_config.get('wire_api', 'chat_completions'))
        reasoning_effort = (
            config.get('model_reasoning_effort')
            or config.get('agent_params', {}).get('model_reasoning_effort')
            or provider_config.get('model_reasoning_effort')
        )
        disable_response_storage = bool(
            config.get('disable_response_storage', api_config.get('disable_response_storage', False))
        )

        # 新增：从 config 读取 enable_thinking，如果没配置则默认 False
        enable_thinking = config.get('agent_params', {}).get('enable_thinking', False)

        # 读取 Config 中的温度配置
        self.default_temp = 0.3
        self.debate_temp = config.get('agent_params', {}).get('debate_temperature', 0.4)
        self.reflection_temp = config.get('agent_params', {}).get('reflection_temperature', 0.1)

        # 实例化时将 enable_thinking 传给 LLMAgent
        self.llm = LLMAgent(
            model=main_model_name,
            api_key=api_key,
            base_url=base_url,
            enable_thinking=enable_thinking,
            wire_api=wire_api,
            reasoning_effort=reasoning_effort,
            disable_response_storage=disable_response_storage,
        )

        if self.logger:
            self.logger.info(
                (
                    f"CRAM Agents Initialized | Model: {main_model_name} | "
                    f"Provider: {provider_name or 'default'} | API: {wire_api} | "
                    f"Thinking: {enable_thinking} | Reasoning: {reasoning_effort or 'default'}"
                ),
                             color=Fore.CYAN)

    def _query_or_raise(self, system_prompt, user_content, temperature=None, context="LLM call"):
        response = self.llm.query(
            system_prompt,
            user_content,
            temperature=self.default_temp if temperature is None else temperature,
        )
        response_text = str(response or "").strip()
        if not response_text or response_text.startswith("ERROR:"):
            raise RuntimeError(f"{context} failed: {response_text or 'empty LLM response'}")
        return response_text

    # 1. DATA TEAM: 处理异构数据并掩码敏感信息
    def process_raw_data(self, raw_applicant_data):
        return self._query_or_raise(DATA_TEAM_PROMPT, f"Raw Data:\n{raw_applicant_data}", context="data team")

    # 2. RISK ANALYSIS TEAM: 多维度并发评估
    def get_risk_assessments(self, structured_data, traditional_ml_tool_context="No traditional ML tools were called."):
        if traditional_ml_tool_context and traditional_ml_tool_context != "No traditional ML tools were called.":
            structured_data = (
                f"{structured_data}\n\n"
                f"--- Traditional ML Tool Panel ---\n{traditional_ml_tool_context}\n"
            )
        reports = {}

        def run_risk_agent(agent_name, prompt):
            return agent_name, self._query_or_raise(prompt, structured_data, context=f"{agent_name} risk agent")

        tasks = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            for name, prompt in RISK_TEAM_PROMPTS.items():
                tasks[executor.submit(run_risk_agent, name, prompt)] = name

            for future in concurrent.futures.as_completed(tasks):
                agent_name = tasks[future]
                try:
                    name, result = future.result()
                    reports[name] = result
                except Exception as e:
                    raise RuntimeError(f"Risk agent {agent_name} failed: {e}") from e
        return reports

    # 3. REWARD TEAM: 评估收益
    def get_reward_assessment(self, structured_data, traditional_ml_tool_context="No traditional ML tools were called."):
        if traditional_ml_tool_context and traditional_ml_tool_context != "No traditional ML tools were called.":
            structured_data = (
                f"{structured_data}\n\n"
                f"--- Traditional ML Tool Panel ---\n{traditional_ml_tool_context}\n"
            )
        return self._query_or_raise(REWARD_TEAM_PROMPT, structured_data, context="reward agent")

    # 4. RISK-REWARD DEBATE: 多轮辩论机制 (使用 debate_temp)
    def run_debate(self, risk_reports, reward_report, traditional_ml_tool_context="No traditional ML tools were called."):
        # 从 config 中动态读取最大辩论轮数，如果没有配置则默认 1 轮
        rounds = self.config.get('settings', {}).get('max_debate_rounds', 1)

        debate_history = "--- Initial Positions ---\n"
        debate_history += f"Risk Team Consensus: {risk_reports}\n"
        debate_history += f"Reward Team View: {reward_report}\n\n"
        if traditional_ml_tool_context and traditional_ml_tool_context != "No traditional ML tools were called.":
            debate_history += f"Traditional ML Tool Panel: {traditional_ml_tool_context}\n\n"

        # 开启多轮辩论循环
        for round_num in range(1, rounds + 1):
            debate_history += f"--- Debate Round {round_num} ---\n"

            # Risk Team 发言反驳
            risk_rebuttal = self._query_or_raise(
                DEBATE_PROMPT + " You are representing the Risk Team. Address the Reward Team's points.",
                debate_history,
                temperature=self.debate_temp,
                context="risk debate rebuttal",
            )
            debate_history += f"Risk Team Rebuttal: {risk_rebuttal}\n\n"

            # Reward Team 发言反驳
            reward_rebuttal = self._query_or_raise(
                DEBATE_PROMPT + " You are representing the Reward Team. Address the Risk Team's points.",
                debate_history,
                temperature=self.debate_temp,
                context="reward debate rebuttal",
            )
            debate_history += f"Reward Team Rebuttal: {reward_rebuttal}\n\n"

        return debate_history

    def get_manager_tool_requests(
        self,
        profile_text,
        risk_reports,
        reward_report,
        debate_history,
        memory_context,
        empirical_prior_context,
        available_tool_catalog,
        available_tool_names,
    ):
        content = (
            f"--- Applicant Profile ---\n{profile_text}\n\n"
            f"--- Risk Team Reports ---\n{risk_reports}\n\n"
            f"--- Reward Team Report ---\n{reward_report}\n\n"
            f"--- Debate History ---\n{debate_history}\n\n"
            f"--- Memory/Past Lessons ---\n{memory_context}\n\n"
            f"--- Masked Empirical Prior ---\n{empirical_prior_context}\n\n"
            f"--- Available Tools ---\n{available_tool_catalog}\n"
        )

        response = self._query_or_raise(MANAGER_TOOL_SELECTION_PROMPT, content, context="manager tool selection")

        normalized = {name.strip().lower(): name for name in available_tool_names}
        selected = []
        selection_status = "parse_failure"
        match = re.search(r"TOOLS\s*:\s*(.+)", response, re.IGNORECASE)
        if match:
            raw_selection = match.group(1).strip()
            upper_selection = raw_selection.upper()
            if upper_selection == "ALL":
                selected = list(available_tool_names)
                selection_status = "all"
            elif upper_selection == "NONE":
                selected = []
                selection_status = "none"
            else:
                tokens = re.split(r"[,;\n]", raw_selection)
                for token in tokens:
                    clean = token.strip()
                    if not clean:
                        continue
                    canonical = normalized.get(clean.lower())
                    if canonical and canonical not in selected:
                        selected.append(canonical)
                if selected:
                    selection_status = "subset"

        return selected, response, selection_status

    # 5. MANAGER AGENT: 最终决策
    def get_manager_decision(
        self,
        profile_text,
        risk_reports,
        reward_report,
        debate_history,
        memory_context,
        empirical_prior_context="Masked empirical prior unavailable.",
        traditional_ml_tool_context="No traditional ML tools were called."
    ):
        content = (
            f"--- Applicant Profile ---\n{profile_text}\n\n"
            f"--- Risk Team Reports ---\n{risk_reports}\n\n"
            f"--- Reward Team Report ---\n{reward_report}\n\n"
            f"--- Debate History ---\n{debate_history}\n\n"
            f"--- Memory/Past Lessons ---\n{memory_context}\n\n"
            f"--- Masked Empirical Prior ---\n{empirical_prior_context}\n\n"
            f"--- Traditional ML Tool Panel ---\n{traditional_ml_tool_context}\n"
        )

        response = self._query_or_raise(MANAGER_PROMPT, content, context="manager decision")

        # 解析逻辑 (Regex Bug Fix + 兜底机制)
        decision = 0  # 0 for Reject, 1 for Approve

        # 1. 第一层解析：使用 re.IGNORECASE 忽略大小写匹配
        match = re.search(r"Decision\s*:\s*(APPROVE|REJECT)", response, re.IGNORECASE)

        if match:
            if match.group(1).upper() == "APPROVE":
                decision = 1
        else:
            # 2. 第二层兜底解析：如果大模型忘了写 "Decision:" 前缀
            upper_resp = response.upper()
            if "APPROVE" in upper_resp and "REJECT" not in upper_resp:
                decision = 1
            elif "REJECT" in upper_resp and "APPROVE" not in upper_resp:
                decision = 0
            else:
                raise RuntimeError(f"Could not parse manager decision from response: {response[:300]}")

        return decision, response

    # 6. REFLECTOR AGENT: 审计与全景反思
    def get_reflection(self, profile_text, unmasked_demographics, risk_reports, reward_report, debate_history,
                       manager_rationale, actual_outcome):
        content = (
            f"--- 1. Masked Profile (Seen by Decision Agents) ---\n{profile_text}\n\n"
            f"--- 2. Unmasked Demographics (For Your Audit Only) ---\n{unmasked_demographics}\n\n"
            f"--- 3. Risk Team Reports ---\n{risk_reports}\n\n"
            f"--- 4. Reward Team Report ---\n{reward_report}\n\n"
            f"--- 5. Debate History ---\n{debate_history}\n\n"
            f"--- 6. Manager Rationale & Decision ---\n{manager_rationale}\n\n"
            f"--- 7. ACTUAL OUTCOME (Ground Truth) ---\n{actual_outcome}\n"
        )

        return self._query_or_raise(
            REFLECTOR_PROMPT,
            content,
            temperature=self.reflection_temp,
            context="reflector audit",
        )
