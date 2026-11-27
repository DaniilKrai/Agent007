from collections import Counter


def summarize_events(events: list[dict], model_calls: int) -> dict:
    responses = [
        event["data"]
        for event in events
        if event["type"] == "model_response"
    ]
    summary = {}

    for field in ("input_tokens", "output_tokens"):
        values = [
            response[field]
            for response in responses
            if response.get(field) is not None
        ]
        summary[field] = {
            "total": sum(values) if values else None,
            "reported": len(values),
            "expected": model_calls,
        }

    tool_requests = Counter(
        event["data"]["name"]
        for event in events
        if event["type"] == "tool_call"
    )
    summary["tool_requests"] = dict(sorted(tool_requests.items()))
    skill_loads = Counter(
        event["data"]["name"]
        for event in events
        if event["type"] == "skill_loaded"
    )
    summary["skill_loads"] = dict(sorted(skill_loads.items()))
    mcp_calls = Counter(
        f"{event['data']['server']}/{event['data']['tool']}"
        for event in events
        if event["type"] == "tool_call" and "server" in event["data"]
    )
    summary["mcp_calls"] = dict(sorted(mcp_calls.items()))
    return summary
