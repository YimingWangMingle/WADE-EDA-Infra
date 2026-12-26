from kreda.rl.io import canonical
from kreda.rl.judge_encoding import STATS_FIELDS as STATS


def render(trace):
    if trace.get("schema_version") == "native-code-v1":
        from .native import code_card

        return code_card(trace)
    if trace["horizon"] != 20 or len(trace["steps"]) != 20:
        raise ValueError("Expected a complete 20-step trajectory")
    native = "filtered_population" in trace["steps"][0]
    populations, seen = {}, {}

    def population(raw, filters=None):
        if raw is None:
            return None
        value = {
            "row_count": raw["row_count"],
            "statistics": {c: [s[k] for k in STATS] for c, s in raw["statistics"].items()},
        }
        if filters is not None:
            value["filters"] = filters
        else:
            value.update(predicates=raw["predicates"], intervals=raw["intervals"])
        key = canonical(value)
        if key not in seen:
            seen[key] = "P" + str(len(populations))
            populations[seen[key]] = value
        return seen[key]

    def query(raw):
        return {
            "filtering": [
                dict(f, condition={2: "eq", 5: "ne", 8: "literal_string_contains"}[f["condition"]])
                for f in raw["filtering"]
            ],
            "grouping": raw["grouping"],
            "aggregations": [
                {"field": a["field"], "function": {0: "len"}[a["type"]]}
                for a in raw["aggregations"]
            ],
        }

    root = population(trace["root"], [] if native else None)
    steps = []
    for i, raw in enumerate(trace["steps"]):
        if raw["step_index"] != i:
            raise ValueError("Nonconsecutive step indices")
        if native:
            state = query(raw["query_state"])
            preview = raw["grouped_preview"]
            step = {
                "step": i + 1,
                "operation": {0: "back", 1: "filter", 2: "group"}[int(raw["raw_action"][0])],
                "operation_description": raw["action"],
                "query_state": state,
                "population": population(raw["filtered_population"], state["filtering"]),
                "grouped_rows": raw["grouped_rows"],
                "grouped_preview": preview,
                "preview_limit": raw["grouped_preview_limit"],
                "preview_truncated": bool(preview and raw["grouped_rows"] > len(preview["data"])),
            }
        else:
            step = {
                "step": i + 1,
                "operation": (
                    "invalid_output"
                    if raw["outcome"] == "invalid_output"
                    else raw["action"]["operator"]
                ),
                "column": raw["action"]["column"],
                "outcome": raw["outcome"],
                "source": population(raw["source"]),
                "results": [population(p) for p in raw["results"]],
            }
        steps.append(step)
    return {
        "histogram_edges": trace["histogram_edges"],
        "histogram_convention": "[lower,upper); last bin includes upper"
        if native
        else "(lower,upper]",
        "statistics_fields": STATS,
        "root": root,
        "populations": populations,
        "steps": steps,
    }
