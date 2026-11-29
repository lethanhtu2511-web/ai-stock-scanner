"""GitHub Actions bridge for durable, disconnect-safe BOT 2 research runs.

The research workload runs on a GitHub-hosted runner, not inside the Streamlit
browser session. Reports are retained as workflow artifacts and can be fetched
when the user returns to the app.
"""
from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timezone

import requests
import streamlit as st

REPO = "lethanhtu2511-web/ai-stock-scanner"
WORKFLOW = "pattern-research.yml"
BRANCH = "bot2-agent-mcp"
ARTIFACT_NAME = "ai-stock-scanner-pattern-research"
API = "https://api.github.com"


class GitHubActionsError(RuntimeError):
    pass


def _token() -> str | None:
    try:
        cfg = st.secrets.get("github_actions", {})
        return cfg.get("token") or st.secrets.get("GITHUB_ACTIONS_TOKEN")
    except Exception:
        return None


def is_configured() -> bool:
    return bool(_token())


def _request(method: str, path: str, **kwargs):
    token = _token()
    if not token:
        raise GitHubActionsError(
            "Chưa cấu hình GitHub Actions token trong Streamlit Secrets."
        )
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    response = requests.request(
        method, f"{API}{path}", headers=headers, timeout=35, **kwargs
    )
    if response.status_code >= 400:
        detail = response.text[:500]
        raise GitHubActionsError(
            f"GitHub API trả về HTTP {response.status_code}: {detail}"
        )
    return response


def dispatch_research(max_symbols: int, lookback: int) -> None:
    """Queue a research run on GitHub Actions; returns after dispatch is accepted."""
    _request(
        "POST",
        f"/repos/{REPO}/actions/workflows/{WORKFLOW}/dispatches",
        json={
            "ref": BRANCH,
            "inputs": {
                "max_symbols": str(max_symbols),
                "lookback": str(lookback),
            },
        },
    )


def latest_research_run() -> dict | None:
    response = _request(
        "GET",
        f"/repos/{REPO}/actions/workflows/{WORKFLOW}/runs",
        params={
            "branch": BRANCH,
            "event": "workflow_dispatch",
            "per_page": 10,
        },
    )
    runs = response.json().get("workflow_runs", [])
    return runs[0] if runs else None


def get_report_artifact(run_id: int) -> tuple[dict, bytes | None]:
    response = _request(
        "GET", f"/repos/{REPO}/actions/runs/{run_id}/artifacts"
    )
    artifacts = response.json().get("artifacts", [])
    item = next(
        (
            a for a in artifacts
            if a.get("name") == ARTIFACT_NAME and not a.get("expired")
        ),
        None,
    )
    if not item:
        raise GitHubActionsError(
            "Run chưa có báo cáo artifact (có thể workflow lỗi trước khi tạo file)."
        )

    # GitHub redirects to a short-lived artifact URL. Follow the redirect with
    # the authenticated request; never expose the token or signed URL in UI.
    token = _token()
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    download = requests.get(item["archive_download_url"], headers=headers, timeout=60)
    if download.status_code >= 400:
        raise GitHubActionsError(
            f"Không tải được artifact (HTTP {download.status_code})."
        )

    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        report_name = next(
            (n for n in archive.namelist() if n.endswith("pattern_research_report.json")),
            None,
        )
        events_name = next(
            (n for n in archive.namelist() if n.endswith("pattern_events.csv")),
            None,
        )
        if not report_name:
            raise GitHubActionsError("Artifact không chứa báo cáo JSON.")
        report = json.loads(archive.read(report_name).decode("utf-8"))
        events = archive.read(events_name) if events_name else None
    return report, events


def format_run_time(value: str | None) -> str:
    if not value:
        return "—"
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc).strftime("%d/%m/%Y %H:%M UTC")
    except ValueError:
        return value
