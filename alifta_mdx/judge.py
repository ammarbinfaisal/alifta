"""Compare saved MDX with its source page in a separate vision call."""

import json

from . import prompts
from .checks import Issue
from .llm import Usage, chat


def judge_page(client, model: str, image_url: str, mdx: str,
               reasoning_effort: str | None, *, previous_mdx: str = "") -> tuple[dict, Usage]:
    reply = chat(client, model, prompts.judge_messages(image_url, mdx, previous_mdx), max_tokens=64000,
                 reasoning_effort=reasoning_effort)
    if not reply.error and reply.finish_reason != "length":
        report = prompts.parse_json_reply(reply.text)
        if report is not None:
            return report, reply.usage
    return {"verdict": "error", "notes": reply.error or "Vision judge returned no valid verdict."}, reply.usage


def judge_issues(report: dict) -> list[Issue]:
    verdict = report["verdict"]
    if verdict == "pass":
        return []
    note = str(report.get("notes") or "")
    if verdict == "error":
        return [Issue("vision_judge", "error", note)]
    findings = {key: report[key] for key in ("omissions", "additions", "misclassified", "wrong_attributes", "structure")
                if report.get(key)}
    detail = (" " + json.dumps(findings, ensure_ascii=False)) if findings else ""
    message = (note + detail).strip() or "Vision judge flagged a discrepancy with the source image."
    return [Issue("vision_fidelity", "error" if verdict == "fail" else "warn", message)]
