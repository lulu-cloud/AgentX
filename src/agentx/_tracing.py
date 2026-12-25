"""Private OpenTelemetry SDK wiring. No automatic instrumentation or global provider."""

from __future__ import annotations

import os
import secrets
from typing import TYPE_CHECKING

from agentx._export import Delivery

if TYPE_CHECKING:
    from opentelemetry.trace import Span


class Tracing:
    def __init__(self, delivery: Delivery | None):
        # These SDK settings may load plugins or echo invalid values to the host logger.
        # Never mutate the process environment or the host's logging filters to hide them.
        if os.getenv("OTEL_PYTHON_CONTEXT") or os.getenv(
            "OTEL_PYTHON_SDK_INTERNAL_METRICS_ENABLED", "false"
        ).strip().lower() not in ("true", "false"):
            raise ValueError("Unsupported OpenTelemetry context or diagnostics configuration")

        from opentelemetry import trace
        from opentelemetry.context import Context
        from opentelemetry.metrics import NoOpMeterProvider
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import SpanLimits, SpanProcessor, TracerProvider
        from opentelemetry.sdk.trace.id_generator import IdGenerator
        from opentelemetry.sdk.trace.sampling import ALWAYS_ON

        class IsolatedIds(IdGenerator):
            # Do not consume the application's seeded random sequence.
            def generate_span_id(self) -> int:
                return secrets.randbelow((1 << 64) - 1) + 1

            def generate_trace_id(self) -> int:
                return secrets.randbelow((1 << 128) - 1) + 1

            def is_trace_id_random(self) -> bool:
                return True

        self._context = Context
        self._trace = trace
        self._provider = TracerProvider(
            resource=Resource({"service.name": "agentx"}),
            sampler=ALWAYS_ON,
            shutdown_on_exit=False,
            id_generator=IsolatedIds(),
            meter_provider=NoOpMeterProvider(),
            span_limits=SpanLimits(
                max_attributes=16,
                max_span_attributes=16,
                max_events=2,
                max_links=0,
                max_event_attributes=2,
                max_link_attributes=0,
                max_attribute_length=64,
                max_span_attribute_length=64,
            ),
        )
        if delivery is not None:

            class Enqueue(SpanProcessor):
                def on_end(self, span):
                    delivery.offer(span)

            self._provider.add_span_processor(Enqueue())
        self._tracer = self._provider.get_tracer("agentx")

    def start(self, name: str, parent: Span | None, started_ns: int) -> Span | None:
        # Explicit SDK context: never adopt external tracestate or expose a mutable
        # recording span to arbitrary code through trace.get_current_span().
        context = self._context()
        if parent is not None:
            context = self._trace.set_span_in_context(parent, context)
        span = self._tracer.start_span(
            name,
            context=context,
            start_time=started_ns,
            record_exception=False,
            set_status_on_exception=False,
        )
        return span if span.is_recording() else None

    def finish(self, span: Span, fields: dict, ended_ns: int) -> None:
        span.set_attributes(fields)
        if "retry_of" in fields:
            span.add_event("retry", {"retry_of": fields["retry_of"]}, timestamp=span.start_time)
        if "error_type" in fields:
            span.add_event(
                "exception", {"exception.type": fields["error_type"]}, timestamp=ended_ns
            )
            span.set_status(self._trace.StatusCode.ERROR)
        else:
            span.set_status(self._trace.StatusCode.OK)
        span.end(end_time=ended_ns)

    def shutdown(self) -> None:
        self._provider.shutdown()
