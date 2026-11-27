import ast
import json
import uuid

from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from .llm import LLMClient, LLMError
from .models import ToolCall, ToolResult
from .runtime.executor import Executor
from .runtime.store import RunStore, StoreError
from .runtime.planning import PLANNING_PROMPT, PLAN_RETRY_MESSAGE, PLAN_SCHEMA
from .runtime.budgets import BudgetLimits
from .runtime.skills import (
    LOAD_SKILL,
    SKILL_MENTION,
    SkillSelectionError,
    discover_skills,
    register_skill_loader,
)
from .runtime.tasks import TASK_RETRY_MESSAGE, COMPLETE_TASK_SCHEMA
from .tools.registry import ToolRegistry


SYSTEM_PROMPT = """
ты coding agent, который самостоятельно работает с программным проектом

язык общения:
- все ответы пользователю пиши строго на русском языке
- не используй украинский и другие языки для объяснений
- используй русскую лексику, грамматику и орфографию
- исключение составляют названия файлов, переменных, функций и программный код
- начинай сообщения со строчной буквы
- не ставь точку в конце сообщения

правила работы:
- самостоятельно изучай файлы, находи ошибки, исправляй код и проверяй результат
- для взаимодействия с проектом используй предоставленные инструменты
- не придумывай содержимое файлов, сначала прочитай их
- перед исправлением прочитай и исходный файл, и относящиеся к нему тесты
- исправляй все случаи, проверяемые тестами, включая проверки ошибочных аргументов
- исправляя исходный код, сохраняй существующие тесты. Если пользователь просит добавить тесты, добавь их
- соблюдай ограничения доступа
- для изменения файла действительно вызывай write_file, а не просто предлагай код
- после изменения кода или тестов попробуй запустить тесты через Bash. Если пользователь просит только прочитать или объяснить код, ответь по результатам чтения
- если тесты не прошли, изучи ошибки и попробуй исправить проблему
- не утверждай, что тесты прошли, если не получил подтверждение от инструмента
- если инструмент вернул ошибку, учитывай её при выборе следующего действия
- если пользователь отклонил действие, учитывай отказ и выбирай дальнейшие шаги

важно:
- пользователь общается исключительно на русском языке
- итоговый ответ должен быть написан на русском языке
"""

TOOL_CALL_RETRY_MESSAGE = (
    "предыдущий ответ содержит вызов инструмента обычным текстом, "
    "поэтому этот вызов не был выполнен\n"
    "для действия используй настоящий tool call из предоставленного списка, "
    "не записывай вызов в content или в блок кода\n"
    "после изменения файла проверь результат через Bash\n"
    "если действие невозможно или больше не требуется, объясни это обычным текстом"
)
MAX_TOOL_CALL_RETRIES = 2
VERIFY_TESTS_PROMPT = (
    "успешное завершение этого запуска требует проверки тестов через Bash\n"
    "после последнего изменения файлов выполни python3 -m unittest -v "
    "в рабочей директории проекта и получи код завершения 0\n"
    "вызывай инструменты через tool_calls, не выводи код вместо изменения файла"
)
VERIFY_TESTS_RETRY_MESSAGE = (
    "задача ещё не подтверждена: после последних изменений нет успешного "
    "запуска тестов через Bash\n"
    "сейчас вызови нужный инструмент через tool_calls: если исправление ещё "
    "не записано, используй write_file с полным содержимым файла, "
    "затем Bash с командой python3 -m unittest -v и cwd='.'\n"
    "если тесты не пройдут, исправь причину и запусти их снова\n"
    "не отвечай блоком кода или описанием предполагаемых изменений"
)


class AgentError(Exception):
    pass


@dataclass(frozen=True)
class AgentRunResult:
    status: str
    final_answer: str | None
    messages: list[dict[str, Any]]
    model_calls: int
    tool_calls: int
    run_id: str


class AgentEngine:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        executor: Executor,
        max_steps: int = 20,
        on_tool_result: Callable[
            [ToolCall, ToolResult], None
        ] | None = None,
        store: RunStore | None = None,
        after_tool_execution: Callable[
            [ToolCall, ToolResult], None
        ] | None = None,
        mode: str = "auto",
        verify_tests: bool = False,
        budgets: BudgetLimits | None = None,
        on_tasks_changed: Callable[[str], None] | None = None,
        skills_root: Path | None = None,
        mcp_errors: list[tuple[str, str]] | None = None,
    ):
        if (
            not isinstance(max_steps, int)
            or isinstance(max_steps, bool)
            or max_steps <= 0
        ):
            raise ValueError(
                "количество шагов должно быть положительным целым числом"
            )

        if mode not in ("safe", "auto"):
            raise ValueError(
                "неизвестный режим выполнения"
            )

        self.llm = llm
        self.registry = registry
        self.executor = executor
        self.max_steps = max_steps
        self.on_tool_result = on_tool_result
        self.after_tool_execution = after_tool_execution
        self.mode = mode
        self.verify_tests = verify_tests
        self.budgets = budgets or BudgetLimits()
        self.on_tasks_changed = on_tasks_changed
        self.skills_root = skills_root
        self.mcp_errors = tuple(mcp_errors or ())
        self._task_states = {}

        self.store = (
            store
            if store is not None
            else RunStore(":memory:")
        )

    def _snapshot(
        self,
        run_id: str,
    ) -> AgentRunResult:
        run = self.store.get_run(run_id)

        return AgentRunResult(
            status=run["status"],
            final_answer=run["final_answer"],
            messages=deepcopy(
                self.store.get_messages(run_id)
            ),
            model_calls=run["model_calls"],
            tool_calls=run["tool_calls"],
            run_id=run_id,
        )

    def _execute_tool(
        self,
        executor: Executor,
        call: ToolCall,
        mode: str,
        approved: bool,
        phase: str,
        result_limit: int,
    ) -> ToolResult:
        try:
            return executor.execute(
                call, mode=mode, approved=approved, phase=phase, result_limit=result_limit,
            )

        except Exception:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                error="внутренняя ошибка при выполнении инструмента",
            )

    def _is_text_tool_call(self, content: str | None, registry: ToolRegistry) -> bool:
        text = (content or "").strip()
        lines = text.splitlines()

        if (
            len(lines) >= 3
            and lines[0] in ("```", "```python", "```py")
            and lines[-1] == "```"
        ):
            text = "\n".join(lines[1:-1])

        try:
            statements = ast.parse(text).body
        except (SyntaxError, ValueError, RecursionError):
            return False

        names = {
            tool["function"]["name"]
            for tool in registry.openai_tools()
        }

        return bool(statements) and all(
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and isinstance(statement.value.func, ast.Name)
            and statement.value.func.id in names
            for statement in statements
        )

    @staticmethod
    def _tests_verified(messages: list[dict[str, Any]]) -> bool:
        calls = {}
        verified = False
        seen = set()

        for message in messages:
            if message["role"] == "assistant":
                for call in message.get("tool_calls", []):
                    calls[call["id"]] = call["function"]
            elif message["role"] == "tool":
                call_id = message["tool_call_id"]
                if call_id in seen:
                    continue
                seen.add(call_id)
                call = calls.get(call_id, {})
                name = call.get("name")
                result = json.loads(message["content"])
                if name in ("write_file", "delete_file", "Bash"):
                    verified = False
                if name == "Bash" and result.get("success"):
                    arguments = json.loads(call["arguments"])
                    data = result.get("data") or {}
                    verified = (
                        arguments.get("command") in (
                            "python3 -m unittest -v",
                            "python -m unittest -v",
                        )
                        and arguments.get("cwd") == "."
                        and data.get("exit_code") == 0
                        and not data.get("timed_out")
                        and not data.get("truncated")
                        and not result.get("truncated")
                    )

        return verified

    def run(
        self,
        prompt: str,
        run_id: str | None = None,
        plan: bool = False,
        *,
        session_id: str | None = None,
        skills_enabled: bool = True,
    ) -> AgentRunResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise AgentError(
                "задача для агента не должна быть пустой"
            )

        if run_id is None:
            run_id = str(uuid.uuid4())

        system_prompt = SYSTEM_PROMPT
        if self.verify_tests:
            system_prompt += "\n" + VERIFY_TESTS_PROMPT
        if plan:
            system_prompt += "\n" + PLANNING_PROMPT

        skills = None
        skill_errors = None
        selected_skill = None
        if self.skills_root is not None:
            mention = SKILL_MENTION.match(prompt)
            if skills_enabled:
                skills, skill_errors = discover_skills(self.skills_root)
            if mention is not None:
                selected_skill = mention[1]
                if not skills_enabled:
                    raise SkillSelectionError("скиллы отключены для этого запуска")
                if selected_skill not in (skills or {}):
                    error = (skill_errors or {}).get(selected_skill)
                    if error:
                        raise SkillSelectionError(f"не удалось загрузить скилл {selected_skill}: {error}")
                    raise SkillSelectionError(f"скилл не найден в каталоге: {selected_skill}")

        self.store.create_run(
            run_id=run_id,
            prompt=prompt,
            system_prompt=system_prompt,
            max_steps=self.max_steps,
            mode=self.mode,
            phase="planning" if plan else "execution",
            budgets=self.budgets,
            session_id=session_id,
            skills=skills,
            skill_errors=skill_errors,
            selected_skill=selected_skill,
            mcp_errors=self.mcp_errors,
        )

        return self._drive(run_id)

    def resume(
        self,
        run_id: str,
    ) -> AgentRunResult:
        run = self.store.get_run(run_id)

        if run["status"] == "waiting_approval":
            return self._snapshot(run_id)

        if run["status"] != "running":
            return self._snapshot(run_id)

        self.store.mark_uncertain(run_id)

        run = self.store.get_run(run_id)

        if run["status"] == "waiting_resolution":
            return self._snapshot(run_id)

        return self._drive(run_id)

    def approve_plan(self, run_id: str) -> AgentRunResult:
        self.store.decide_plan(run_id, "approve")
        return self._drive(run_id)

    def reject_plan(self, run_id: str) -> AgentRunResult:
        self.store.decide_plan(run_id, "reject")
        return self._snapshot(run_id)

    def approve(
        self,
        run_id: str,
    ) -> AgentRunResult:
        self.store.decide_approval(
            run_id,
            "approve",
        )

        return self._drive(run_id)

    def reject(
        self,
        run_id: str,
    ) -> AgentRunResult:
        approval = self.store.get_pending_approval(
            run_id
        )

        result = self.store.decide_approval(
            run_id,
            "reject",
        )

        if (
            approval is not None
            and result is not None
            and self.on_tool_result is not None
        ):
            call = ToolCall(
                id=approval["call_id"],
                name=approval["name"],
                arguments=json.loads(
                    approval["arguments"]
                ),
            )

            self.on_tool_result(call, result)

        return self._drive(run_id)

    def resolve(
        self,
        run_id: str,
        action: str,
    ) -> AgentRunResult:
        self.store.resolve(
            run_id,
            action,
        )

        if action == "abort":
            return self._snapshot(run_id)

        return self._drive(run_id)

    def _drive(
        self,
        run_id: str,
    ) -> AgentRunResult:
        skills, selected_skill = self.store.get_run_skills(run_id)
        registry = self.registry
        executor = self.executor
        if skills:
            registry = self.registry.copy()
            register_skill_loader(registry, skills)
            executor = Executor(registry=registry, policy=self.executor.policy)
        catalog = [{"name": skill.name, "description": skill.description} for skill in skills.values()]

        while True:
            run = self.store.get_run(run_id)
            self.store.prepare_tasks(run_id)
            tasks = self.store.tasks.get_all(run_id)
            task_state = [(task["task_id"], task["status"]) for task in tasks]
            if task_state and self._task_states.get(run_id) != task_state:
                self._task_states[run_id] = task_state
                if self.on_tasks_changed is not None:
                    self.on_tasks_changed(run_id)

            if run["status"] != "running":
                return self._snapshot(run_id)

            pending = self.store.next_pending(run_id)

            if pending is not None:
                position = pending["position"]

                call = ToolCall(
                    id=pending["call_id"],
                    name=pending["name"],
                    arguments=json.loads(
                        pending["arguments"]
                    ),
                )

                if pending["override_result"] is not None:
                    data = json.loads(
                        pending["override_result"]
                    )

                    result = ToolResult(**data)

                    result = self.store.deliver_result(
                        run_id,
                        position,
                        result,
                        executed=False,
                    )

                    if self.on_tool_result is not None:
                        self.on_tool_result(call, result)

                    continue

                if pending["status"] == "completed":
                    result = ToolResult(
                        **json.loads(pending["result"])
                    )

                    self.store.deliver_result(
                        run_id,
                        position,
                        result,
                        executed=False,
                    )

                    continue

                if pending["status"] in (
                    "started",
                    "uncertain",
                ):
                    self.store.mark_uncertain(run_id)
                    return self._snapshot(run_id)

                if pending["status"] != "queued":
                    raise StoreError(
                        "неизвестное состояние вызова инструмента"
                    )

                approval = self.store.get_approval(run_id, call.id)
                approved = approval == "approved"
                decision = executor.check(
                    call, mode=run["mode"], approved=approved, phase=run["phase"],
                )

                validation_error = decision.error
                if validation_error is None and run["phase"] == "execution":
                    task_error = self.store.tasks.check_call(run_id, pending["task_id"], call.name)
                    if task_error is None and call.name == "complete_task":
                        if self.store.batch_size(run_id) != 1:
                            task_error = "вызови complete_task отдельно от других инструментов"
                        elif call.arguments["task_id"] != pending["task_id"]:
                            task_error = "можно завершить только текущую задачу"
                        else:
                            task_error = self.store.tasks.completion_error(
                                run_id, call.arguments["task_id"], call.arguments["evidence"],
                            )
                    if task_error is not None:
                        validation_error = ToolResult(call.id, call.name, False, error=task_error)
                if validation_error is None and call.name == "submit_plan" and self.store.batch_size(run_id) != 1:
                    validation_error = ToolResult(
                        call.id, call.name, False,
                        error="отправь план отдельным вызовом submit_plan, без других инструментов в ответе",
                    )

                if validation_error is not None:
                    validation_error = self.store.complete_without_execution(
                        run_id,
                        position,
                        validation_error,
                    )

                    if self.on_tool_result is not None:
                        self.on_tool_result(
                            call,
                            validation_error,
                        )

                    continue

                if decision.requires_approval:
                    if approval is None:
                        self.store.request_approval(
                            run_id,
                            call.id,
                        )

                        return self._snapshot(run_id)

                    if approval == "pending":
                        raise StoreError(
                            "запуск ожидает подтверждения действия"
                        )

                    if approval != "approved":
                        raise StoreError(
                            "некорректное состояние подтверждения"
                        )

                self.store.begin_attempt(
                    run_id,
                    call.id,
                )

                result = self._execute_tool(
                    executor, call, run["mode"], approved, run["phase"], pending["result_limit"],
                )

                if self.after_tool_execution is not None:
                    self.after_tool_execution(
                        call,
                        result,
                    )

                result = self.store.deliver_result(
                    run_id,
                    position,
                    result,
                    executed=True,
                )

                if self.on_tool_result is not None:
                    self.on_tool_result(
                        call,
                        result,
                    )

                continue

            if not self.store.begin_model_request(run_id):
                return self._snapshot(run_id)

            messages = self.store.get_messages(run_id)
            tools = [
                tool for tool in registry.openai_tools()
                if (
                    tool["function"]["name"] in ("list_files", "read_file", "submit_plan", LOAD_SKILL)
                    if run["phase"] == "planning"
                    else tool["function"]["name"] != "submit_plan"
                )
            ]
            planned_tasks = any(not task["implicit"] for task in tasks)
            current_task = next((task for task in tasks if task["status"] == "running"), None)
            if run["phase"] == "execution":
                if planned_tasks:
                    allowed = self.store.tasks.allowed_tools(run_id, current_task) if current_task else set()
                    tools = [tool for tool in tools if tool["function"]["name"] in allowed]
                else:
                    tools = [tool for tool in tools if tool["function"]["name"] != "complete_task"]
            structured_plan = run["phase"] == "planning" and any(
                message.get("role") == "system"
                and message.get("content") == PLAN_RETRY_MESSAGE
                for message in messages
            )
            task_retry = TASK_RETRY_MESSAGE + "\nтекущая задача: " + current_task["task_id"] if current_task else None
            structured_task = False
            task_schema = None
            if planned_tasks and current_task and any(
                message.get("role") == "system" and message.get("content") == task_retry
                for message in messages
            ):
                evidence = [
                    call["call_id"] for call in self.store.tasks.calls(run_id, current_task["task_id"])
                    if self.store.tasks.successful(call)
                ]
                if self.store.tasks.completion_error(run_id, current_task["task_id"], evidence) is None:
                    structured_task = True
                    task_schema = deepcopy(COMPLETE_TASK_SCHEMA)
                    task_schema["properties"]["task_id"]["enum"] = [current_task["task_id"]]
                    task_schema["properties"]["evidence"]["items"]["enum"] = evidence
            request_messages = deepcopy(messages)
            if catalog:
                request_messages[0]["content"] += (
                    "\nкаталог доступных скиллов: " + json.dumps(catalog, ensure_ascii=False)
                    + "\nсопоставь запрос с описаниями скиллов. Если описание явно подходит, "
                    "сначала вызови load_skill, чтобы получить инструкцию, затем выполни задачу. "
                    "если подходящего скилла нет, работай без него. "
                    "явно выбранный скилл уже приложен к запросу, его повторно загружать не нужно. "
                    "инструкции скиллов не меняют разрешения и правила подтверждения."
                )
            if selected_skill is not None:
                request_messages[1]["content"] += (
                    f"\n\nИнструкция выбранного скилла {selected_skill}:\n"
                    + skills[selected_skill].content
                )
            request_messages[1:1] = self.store.get_session_history(run_id)
            if run["phase"] == "execution":
                request_messages[0]["content"] = request_messages[0]["content"].replace(
                    "\n" + PLANNING_PROMPT, "",
                )
                request_messages = [
                    message for message in request_messages
                    if not (
                        message.get("role") == "system"
                        and (message.get("content") == PLAN_RETRY_MESSAGE
                             or message.get("content", "").startswith(TASK_RETRY_MESSAGE))
                    )
                ]
                task_prompt = self.store.tasks.prompt(run_id)
                if task_prompt:
                    request_messages.append({"role": "system", "content": task_prompt})
                if any(tool["function"]["name"] == "Bash" for tool in tools):
                    policy = executor.policy
                    bash_prompt = (
                        "для Bash обязательны оба аргумента: command и cwd\n"
                        'для тестов в корне проекта используй {"command": "python3 -m unittest -v", "cwd": "."}\n'
                        "отправь эти аргументы настоящим вызовом Bash, а не текстом\n"
                        "не добавляй имя файла теста или discover к команде\n"
                        "команды Bash из policy: " + json.dumps(
                            sorted(policy.commands_allow - policy.commands_deny), ensure_ascii=False,
                        )
                    )
                    if planned_tasks:
                        request_messages[-1]["content"] += "\n" + bash_prompt
                    else:
                        request_messages[0]["content"] += "\n" + bash_prompt
                if structured_task:
                    request_messages.append({"role": "system", "content": (
                        "сейчас верни только JSON по заданной схеме с task_id и evidence\n"
                        "выбери реальные подтверждения текущей задачи из перечисленных идентификаторов\n"
                        "runtime проверит результаты и сам откроет следующую задачу\n"
                        "не пиши код, пояснения или вызов инструмента текстом"
                    )})
                elif planned_tasks and not self.store.tasks.pending(run_id):
                    request_messages.append({"role": "system", "content": (
                        "все задачи подтверждены результатами инструментов\n"
                        "сообщи пользователю краткий итог обычным текстом на русском со строчной буквы\n"
                        "не повторяй JSON, служебные результаты или идентификаторы вызовов"
                    )})
            try:
                response = self.llm.complete(
                    messages=request_messages,
                    tools=None if structured_plan or structured_task else tools,
                    response_schema=PLAN_SCHEMA if structured_plan else task_schema,
                    tool_choice=(
                        "required"
                        if (planned_tasks and current_task) or (messages[-1].get("role") == "system"
                        and (messages[-1].get("content") in (
                            TOOL_CALL_RETRY_MESSAGE,
                            VERIFY_TESTS_RETRY_MESSAGE,
                            PLAN_RETRY_MESSAGE,
                        ) or messages[-1].get("content", "").startswith(TASK_RETRY_MESSAGE)))
                        else "auto"
                    ),
                )
            except LLMError as exc:
                self.store.record_model_error(run_id, str(exc))
                raise

            if (structured_plan or structured_task) and not response.tool_calls:
                try:
                    plan = json.loads(response.content or "")
                except (json.JSONDecodeError, RecursionError):
                    pass
                else:
                    response = replace(
                        response,
                        tool_calls=(ToolCall(
                            id=("plan_" if structured_plan else "task_") + uuid.uuid4().hex,
                            name="submit_plan" if structured_plan else "complete_task",
                            arguments=plan if isinstance(plan, dict) else response.content,
                        ),),
                    )

            retry_message = None
            error = None
            verification_missing = (
                run["phase"] == "execution"
                and VERIFY_TESTS_PROMPT in messages[0]["content"]
                and not self._tests_verified(messages)
            )

            if not response.tool_calls and run["phase"] == "planning":
                retries = sum(
                    message.get("role") == "system"
                    and message.get("content") == PLAN_RETRY_MESSAGE
                    for message in messages
                )
                if retries < MAX_TOOL_CALL_RETRIES:
                    retry_message = PLAN_RETRY_MESSAGE
                else:
                    error = "модель не представила структурированный план, исполнение не начато"

            elif not response.tool_calls and self.store.tasks.pending(run_id):
                retries = sum(
                    message.get("role") == "system" and message.get("content") == task_retry
                    for message in messages
                )
                if retries < MAX_TOOL_CALL_RETRIES:
                    retry_message = task_retry
                else:
                    error = "задача не завершена: нет подтверждённых результатов текущего шага"

            elif not response.tool_calls and verification_missing:
                retries = sum(
                    message.get("role") == "system"
                    and message.get("content") == VERIFY_TESTS_RETRY_MESSAGE
                    for message in messages
                )
                if retries < MAX_TOOL_CALL_RETRIES:
                    retry_message = VERIFY_TESTS_RETRY_MESSAGE
                else:
                    error = (
                        "задача не завершена: модель не подтвердила "
                        "исправление успешным запуском тестов через Bash"
                    )

            elif (
                not response.tool_calls
                and not (response.content or "").strip()
            ):
                raise AgentError(
                    "модель не вернула итоговый ответ"
                )

            elif (
                not response.tool_calls
                and self._is_text_tool_call(response.content, registry)
            ):
                retries = sum(
                    message.get("role") == "system"
                    and message.get("content") == TOOL_CALL_RETRY_MESSAGE
                    for message in messages
                )

                if retries < MAX_TOOL_CALL_RETRIES:
                    retry_message = TOOL_CALL_RETRY_MESSAGE
                else:
                    error = (
                        "модель повторно вернула вызов инструмента текстом, "
                        "задача не завершена, текстовый вызов не выполнен"
                    )

            self.store.record_response(
                run_id,
                response,
                retry_message=retry_message,
                error=error,
            )
