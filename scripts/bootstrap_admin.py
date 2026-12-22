"""Explicit local CLI to bootstrap an initial ADMIN (or scoped) user account.

Never ships default credentials and never prints passwords.

Usage:
    uv run python scripts/bootstrap_admin.py --email admin@example.local --name "Admin"
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.auth.permissions import Role  # noqa: E402
from backend.auth.service import AuthConfig, AuthService  # noqa: E402
from backend.core.config import get_settings  # noqa: E402
from backend.database.configuration import DatabaseSettings  # noqa: E402
from backend.database.repositories.auth_repo import AuthRepository  # noqa: E402
from backend.database.session import (  # noqa: E402
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)


async def _run(email: str, display_name: str, role: Role, password: str) -> int:
    app_settings = get_settings()
    db_settings = DatabaseSettings()
    jwt_secret = app_settings.jwt_secret or "placeholder-secret-not-used-for-bootstrap-cli"
    engine = create_engine_from_settings(db_settings)
    factory = create_session_factory(engine)
    try:
        async with session_scope(factory) as session:
            svc = AuthService(AuthRepository(session), AuthConfig(jwt_secret=jwt_secret))
            user = await svc.bootstrap_user(
                email=email,
                password=password,
                display_name=display_name,
                role=role,
            )
            print(f"Created user id={user.id} email={user.email} role={user.role}")
    finally:
        await engine.dispose()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Bootstrap an InferGrid user account")
    parser.add_argument("--email", required=True, help="Account email address")
    parser.add_argument("--name", required=True, help="Display name")
    parser.add_argument(
        "--role",
        choices=[r.value for r in Role],
        default=Role.ADMIN.value,
        help="Account role (default: admin)",
    )
    args = parser.parse_args()

    password = os.environ.get("INFERGRID_BOOTSTRAP_PASSWORD")
    if not password:
        password = getpass.getpass("Enter password (min 8 chars): ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("Error: passwords do not match.", file=sys.stderr)
            return 1

    if len(password) < 8:
        print("Error: password must be at least 8 characters.", file=sys.stderr)
        return 1

    return asyncio.run(_run(args.email, args.name, Role(args.role), password))


if __name__ == "__main__":
    raise SystemExit(main())
