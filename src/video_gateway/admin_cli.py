from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_gateway_server_settings
from .database import (
    create_team,
    get_team_by_id,
    init_db,
    list_teams,
    rotate_team_secret,
    set_team_policy,
    set_team_status,
)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    env_path = Path(args.env_file).resolve() if getattr(args, "env_file", "") else None
    database_path = load_gateway_server_settings(env_path).database_path
    init_db(database_path)

    if args.command == "init-db":
        print(f"Database ready: {database_path}")
        return 0

    if args.command == "create-team":
        team, credential = create_team(
            database_path,
            team_name=args.team_name,
            team_id=args.team_id,
            tenant_scope=args.tenant_scope,
            expires_at=args.expires_at,
        )
        print(json.dumps(
            {
                "team_id": team.team_id,
                "team_name": team.team_name,
                "tenant_scope": team.tenant_scope,
                "client_id": credential.client_id,
                "client_secret": credential.client_secret,
                "status": team.status,
            },
            ensure_ascii=False,
            indent=2,
        ))
        return 0

    if args.command == "set-policy":
        updated = set_team_policy(
            database_path,
            team_id=args.team_id,
            allow_frame_vision=_parse_optional_bool(args.allow_frame_vision),
            allow_script_analysis=_parse_optional_bool(args.allow_script_analysis),
            allow_rewrite_script=_parse_optional_bool(args.allow_rewrite_script),
            allow_first_frame_image=_parse_optional_bool(args.allow_first_frame_image),
            allow_video_generate=_parse_optional_bool(args.allow_video_generate),
            allow_debug=_parse_optional_bool(args.allow_debug),
            max_requests_per_day=args.max_requests_per_day,
            max_requests_per_minute=args.max_requests_per_minute,
            max_video_duration_seconds=args.max_video_duration_seconds,
            max_frame_count=args.max_frame_count,
            allowed_prompt_labels=_parse_csv(args.allowed_prompt_labels) if args.allowed_prompt_labels is not None else None,
            allowed_models=_parse_csv(args.allowed_models) if args.allowed_models is not None else None,
        )
        _print_team(updated)
        return 0

    if args.command == "set-status":
        updated = set_team_status(database_path, team_id=args.team_id, status=args.status)
        _print_team(updated)
        return 0

    if args.command == "rotate-secret":
        updated, credential = rotate_team_secret(database_path, team_id=args.team_id)
        print(json.dumps(
            {
                "team_id": updated.team_id,
                "client_id": credential.client_id,
                "client_secret": credential.client_secret,
                "secret_version": updated.secret_version,
            },
            ensure_ascii=False,
            indent=2,
        ))
        return 0

    if args.command == "list-teams":
        data = [
            {
                "team_id": team.team_id,
                "team_name": team.team_name,
                "status": team.status,
                "client_id": team.client_id,
                "allow_frame_vision": team.allow_frame_vision,
                "allow_script_analysis": team.allow_script_analysis,
                "allow_rewrite_script": team.allow_rewrite_script,
                "allow_first_frame_image": team.allow_first_frame_image,
                "allow_video_generate": team.allow_video_generate,
                "max_requests_per_day": team.max_requests_per_day,
                "max_requests_per_minute": team.max_requests_per_minute,
            }
            for team in list_teams(database_path)
        ]
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0

    if args.command == "show-team":
        team = get_team_by_id(database_path, args.team_id)
        if team is None:
            raise SystemExit(f"Team not found: {args.team_id}")
        _print_team(team)
        return 0

    parser.print_help()
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="video-gateway-admin", description="Manage gateway teams and policies.")
    parser.add_argument("--env-file", default="", help="Optional .env file path.")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("init-db", help="Initialize the gateway database.")

    create_parser = subparsers.add_parser("create-team", help="Create a new team and generate credentials.")
    create_parser.add_argument("--team-name", required=True, help="Display name for the team.")
    create_parser.add_argument("--team-id", default="", help="Optional explicit team ID.")
    create_parser.add_argument("--tenant-scope", default="", help="Optional tenant scope. Defaults to team_id.")
    create_parser.add_argument("--expires-at", default="", help="Optional ISO datetime when access expires.")

    policy_parser = subparsers.add_parser("set-policy", help="Set team permissions and quotas.")
    policy_parser.add_argument("--team-id", required=True)
    policy_parser.add_argument("--allow-frame-vision", default=None, help="true / false")
    policy_parser.add_argument("--allow-script-analysis", default=None, help="true / false")
    policy_parser.add_argument("--allow-rewrite-script", default=None, help="true / false")
    policy_parser.add_argument("--allow-first-frame-image", default=None, help="true / false")
    policy_parser.add_argument("--allow-video-generate", default=None, help="true / false")
    policy_parser.add_argument("--allow-debug", default=None, help="true / false")
    policy_parser.add_argument("--max-requests-per-day", type=int, default=None)
    policy_parser.add_argument("--max-requests-per-minute", type=int, default=None)
    policy_parser.add_argument("--max-video-duration-seconds", type=int, default=None)
    policy_parser.add_argument("--max-frame-count", type=int, default=None)
    policy_parser.add_argument(
        "--allowed-prompt-labels",
        default=None,
        help="Deprecated compatibility field. Stored only, no longer enforced at runtime.",
    )
    policy_parser.add_argument(
        "--allowed-models",
        default=None,
        help="Deprecated compatibility field. Stored only, no longer enforced at runtime.",
    )

    status_parser = subparsers.add_parser("set-status", help="Change team status.")
    status_parser.add_argument("--team-id", required=True)
    status_parser.add_argument("--status", required=True, choices=["active", "suspended", "revoked"])

    rotate_parser = subparsers.add_parser("rotate-secret", help="Rotate a team's client credentials.")
    rotate_parser.add_argument("--team-id", required=True)

    subparsers.add_parser("list-teams", help="List all teams.")

    show_parser = subparsers.add_parser("show-team", help="Show detailed team configuration.")
    show_parser.add_argument("--team-id", required=True)

    return parser


def _parse_optional_bool(raw_value: str | None) -> bool | None:
    if raw_value is None:
        return None
    lowered = raw_value.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise SystemExit(f"Invalid boolean value: {raw_value}")


def _parse_csv(raw_value: str) -> list[str]:
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def _print_team(team) -> None:
    print(json.dumps(
        {
            "team_id": team.team_id,
            "team_name": team.team_name,
            "tenant_scope": team.tenant_scope,
            "status": team.status,
            "expires_at": team.expires_at,
            "client_id": team.client_id,
            "secret_version": team.secret_version,
            "allow_frame_vision": team.allow_frame_vision,
            "allow_script_analysis": team.allow_script_analysis,
            "allow_rewrite_script": team.allow_rewrite_script,
            "allow_first_frame_image": team.allow_first_frame_image,
            "allow_video_generate": team.allow_video_generate,
            "allow_debug": team.allow_debug,
            "max_requests_per_day": team.max_requests_per_day,
            "max_requests_per_minute": team.max_requests_per_minute,
            "max_video_duration_seconds": team.max_video_duration_seconds,
            "max_frame_count": team.max_frame_count,
            "allowed_prompt_labels": team.allowed_prompt_labels,
            "allowed_models": team.allowed_models,
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    raise SystemExit(main())
