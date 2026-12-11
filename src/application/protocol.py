"""Versions of the contracts documented in docs/PROTOCOL.md."""

RESEARCH_PROTOCOL_VERSION = 11
REPORT_PROTOCOL_VERSION = 13


def report_protocol(events: list[dict]) -> dict[str, int | None]:
    research_version = next(
        (
            event["payload"].get("research_protocol_version")
            for event in events
            if event["kind"] == "run_started"
        ),
        None,
    )
    return {"research": research_version, "report": REPORT_PROTOCOL_VERSION}
