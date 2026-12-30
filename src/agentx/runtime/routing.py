"""Static destinations for durable runs. The pending round determines the role."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

from agentx.llm import Provider, Request
from agentx.runtime.contracts import Limits, _text

Role = Literal["executor", "step", "global", "stalled", "router", "planner"]
PLANNING_ROLES = frozenset({"router", "planner"})
type Sharing = Callable[[Role, str, str, Request], bool]


def check_billing(provider: Provider, *, subscription: bool = False) -> None:
    if getattr(provider, "requires_subscription_route", False) and not subscription:
        raise ValueError("explicit subscription route required")


class Destination(BaseModel):
    """Only the nonsecret routing contract is persisted, never a provider handle."""

    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, hide_input_in_errors=True
    )
    name: str
    model: str
    subscription: bool
    allow_unreported: bool


@dataclass(frozen=True, slots=True)
class Route:
    provider: Provider = field(repr=False)
    subscription: bool = False
    allow_unreported: bool = False

    def destination(self) -> Destination:
        check_billing(self.provider, subscription=self.subscription)
        _text(self.provider.name)
        _text(self.provider.model)
        if not callable(self.provider.generate) or (
            self.allow_unreported and not self.subscription
        ):
            raise ValueError("invalid model route")
        return Destination(
            name=self.provider.name,
            model=self.provider.model,
            subscription=self.subscription,
            allow_unreported=self.allow_unreported,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class RoleProviders:
    """Limits share counts, tokens and time. The money cap covers *priced* calls and tools.

    Subscriptions need their own persistent operator quota. Increment revision when
    changing providers or sharing rules and the host generation on withdrawals.
    Sharing must be a synchronous local check, including during input sizing.
    """

    executor: Route
    step: Route
    global_: Route
    stalled: Route
    revision: str
    share: Sharing = field(repr=False)
    router: Route | None = None
    planner: Route | None = None

    def __post_init__(self):
        _text(self.revision)
        if not callable(self.share):
            raise ValueError("missing sharing policy")
        if (self.router is None) != (self.planner is None):
            raise ValueError("configure both planning roles")
        self.destinations()

    def select(self, role: Role) -> Route:
        route = {
            "router": self.router,
            "planner": self.planner,
            "executor": self.executor,
            "step": self.step,
            "global": self.global_,
            "stalled": self.stalled,
        }[role]
        if type(route) is not Route:
            raise ValueError("invalid role configuration")
        return route

    def destinations(self) -> dict[Role, Destination]:
        result = {}
        billing = {}
        for role in get_args(Role):
            if role in PLANNING_ROLES and self.router is None:
                continue
            route = self.select(role)
            d = route.destination()
            if billing.setdefault((d.name, d.model), d.subscription) != d.subscription:
                raise ValueError("conflicting billing policy")
            result[role] = d
        return result

    def validate_limits(self, limits: Limits) -> None:
        if limits.allow_unreported_model:
            raise ValueError("specify model reporting per route")
        for role, d in self.destinations().items():
            if not d.subscription and (
                limits.max_cost_micros is None
                or not (limits.input_micros or limits.output_micros)
            ):
                raise ValueError("priced route requires a tariff and cap")
            validate = getattr(self.select(role).provider, "validate_limits", None)
            if validate is not None:
                validate(
                    replace(
                        limits,
                        input_micros=0,
                        output_micros=0,
                        max_cost_micros=None,
                        allow_unreported_model=d.allow_unreported,
                    )
                    if d.subscription
                    else limits
                )

    def check(self, role: Role, request: Request):
        d = self.select(role).destination()
        try:
            if self.share(role, d.name, d.model, request) is True:
                return
        except Exception:
            pass
        raise PermissionError("sharing denied")
