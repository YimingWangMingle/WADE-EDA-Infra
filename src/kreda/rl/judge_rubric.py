

REVISION = "rubric-v4"


def revised_prompt(source_prompt):
    from kreda.rl.prompts import CARDS_GUIDE

    marker = "INPUT FORMAT:"
    if source_prompt.count(marker) != 1:
        raise ValueError("expected one cards INPUT FORMAT section in source prompt")
    procedure = (
        "Check each side against its reference independently, then compare the two "
        "assessments. Check for selection effects and missing evidence before deciding.\n"
    )
    return source_prompt.split(marker)[0].rstrip() + "\n" + procedure + CARDS_GUIDE
