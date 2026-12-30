"""The model can suggest an investigation, never an identity, grant or tool invocation."""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

MAX_TASKS = 32
MAX_TOOLS = 125
MAX_BYTES = 131_072


def _bounded(cap: int, *, required=False):
    def check(value: str) -> str:
        if required and not value.strip():
            raise ValueError("nonblank text required")
        if len(value.encode()) > cap:
            raise ValueError("UTF-8 byte limit exceeded")
        return value

    return AfterValidator(check)


Key = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")]
ToolName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")]
Text = Annotated[
    str, StringConstraints(pattern=r"\S", max_length=4096), _bounded(4096, required=True)
]


class _Object(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        hide_input_in_errors=True,
        frozen=True,
        revalidate_instances="always",
        allow_inf_nan=False,
    )


class TaskSpec(_Object):
    """Each key produces one reviewed candidate. Inputs name those upstream candidates."""

    key: Key
    goal: Text = Field(repr=False)
    purpose: Text = Field(repr=False)
    depends_on: list[Key] = Field(max_length=MAX_TASKS)
    inputs: list[Key] = Field(max_length=MAX_TASKS)
    suggested_tools: list[ToolName] = Field(max_length=MAX_TOOLS)
    required_tools: list[ToolName] = Field(max_length=MAX_TOOLS)
    acceptance_criteria: list[Text] = Field(min_length=1, max_length=24, repr=False)
    expected_output: Text = Field(repr=False)
    tool_budget: int = Field(ge=0, le=1_000_000)
    data_cutoff: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


class RouterDecision(_Object):
    route: Literal["DIRECT_RESPONSE", "SINGLE_TASK", "PLANNED_TASK", "CLARIFICATION"]
    reason: Annotated[str, _bounded(2048, required=True)] = Field(
        pattern=r"\S", max_length=2048, repr=False
    )
    answer: Annotated[str, _bounded(65_536)] = Field(max_length=65_536, repr=False)
    question: Annotated[str, _bounded(4096)] = Field(max_length=4096, repr=False)
    task: TaskSpec | None


class PlanDraft(_Object):
    objective: Annotated[str, _bounded(8192)] = Field(
        pattern=r"\S", max_length=8192, repr=False
    )
    understanding: Text = Field(repr=False)
    assumptions: list[Text] = Field(max_length=24, repr=False)
    uncertainties: list[Text] = Field(max_length=24, repr=False)
    tasks: list[TaskSpec] = Field(min_length=1, max_length=MAX_TASKS)
    final_key: Key
    completion_criteria: list[Text] = Field(min_length=1, max_length=24, repr=False)


OUTPUTS = {"runtime_route": RouterDecision, "runtime_plan": PlanDraft}
