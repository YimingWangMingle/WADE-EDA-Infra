

from __future__ import annotations

from kreda.rl.io import canonical

ENCODING = "grade-judge-cards-v3"
POLICY = {
    "all_steps_and_results": True,
    "full_histograms_in_prompt": False,
    "float_significant_digits": 5,
    "highlights_per_step_maximum": 4,
    "highlight_selection": "largest TV overall plus largest with both valid counts >=30 in each of redshift, angular size and other attributes; exclude changed predicate dimensions",
    "support_threshold_is_not_significance": True,
    "omitted": "full per-region histograms and most means/stds; unhighlighted statistics are unavailable, not zero",
}


def _num(value):
    return "NA" if value is None else format(value, ".5g")


def _pred(region):
    return "&".join(f"{c}[{i}]" for c, i in sorted(region["predicates"])) or "ALL"


def _missing(region):
    values = [
        f"{c}:{v['missing_count']}"
        for c, v in sorted(region["statistics"].items())
        if v["missing_count"]
    ]
    return ",".join(values) or "none"


def encode_cards(original, *, context, remaining_steps):
    regions = original["regions"]

    def describe(region):
        return f"n={region['row_count']} predicates={_pred(region)} missing={_missing(region)}"

    def sequence(steps):
        lines = []
        for step in steps:
            action = step["action"]
            source = regions.get(step["source_id"])
            lines.append(
                f"STEP {step['step_index']} {action['operator']} "
                f"column={action['column']} candidate={action['candidate_index']} "
                f"outcome={step['outcome']}"
            )
            lines.append("source: " + (describe(source) if source else "none"))
            ranges, candidates = {}, []
            for number, result in enumerate(step["results"], 1):
                region = regions[result["region_id"]]
                reference = regions.get(result["reference_id"])
                seen = "yes" if result["previously_seen"] else "no"
                line = f"result {number}: {describe(region)} seen={seen} "
                line += f"Jaccard={_num(result['overlap_source'])}"
                if reference is None:
                    line += " reference=none"
                elif result["reference_id"] != step["source_id"]:
                    line += " reference=(" + describe(reference) + ")"
                lines.append(line)
                if reference is None:
                    continue
                rp, sp = dict(region["predicates"]), dict(reference["predicates"])
                changed = {c for c in set(rp) | set(sp) if rp.get(c) != sp.get(c)}
                for col, tv in sorted(result["tv_source"].items()):
                    rs, ss = region["statistics"][col], reference["statistics"][col]
                    if not rs["valid_count"] or not ss["valid_count"]:
                        continue
                    ranges.setdefault(col, []).append(tv)
                    if col not in changed and tv > 0:
                        candidates.append(
                            (tv, min(rs["valid_count"], ss["valid_count"]), number, col, rs, ss)
                        )
            lines.append(
                "TV ranges: "
                + (
                    "; ".join(
                        f"{c}={_num(min(v))}..{_num(max(v))}" for c, v in sorted(ranges.items())
                    )
                    or "unavailable"
                )
            )
            ranked = sorted(candidates, key=lambda x: (-x[0], -x[1], x[2], x[3]))
            chosen = ranked[:1]
            for category in ("redshift", "petroRad_r", "other"):
                eligible = [
                    x
                    for x in ranked
                    if x[1] >= 30
                    and (
                        x[3] == category
                        if category != "other"
                        else x[3] not in {"redshift", "petroRad_r"}
                    )
                ]
                chosen.extend(eligible[:1])
            used = set()
            for tv, support, number, col, rs, ss in chosen:
                if (number, col) in used:
                    continue
                used.add((number, col))
                lines.append(
                    f"highlight result {number} {col}: TV={_num(tv)} "
                    f"valid={rs['valid_count']}/{ss['valid_count']} "
                    f"means={_num(rs['mean'])}/{_num(ss['mean'])} "
                    f"stds={_num(rs['std'])}/{_num(ss['std'])}"
                )
            lines.append("")
        return "\n".join(lines) or "No steps."

    shared = (
        f"Task: {context}\nRemaining steps: {remaining_steps}\n"
        f"Evidence: deterministic summaries; full statistics omitted as declared.\n"
        f"Exact bin edges: {canonical(original['histogram_edges'])}\n"
        f"Root: {describe(regions[original['root_id']])}\n"
        "SHARED HISTORY\n" + sequence(original["shared_prefix"])
    )
    return shared, {key: sequence(original[key]) for key in ("continuation_a", "continuation_b")}
