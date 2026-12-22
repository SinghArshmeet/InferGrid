"""Centralized RBAC role-permission matrix and resource ownership enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from backend.registry.contracts import ModelRecord


class Role(StrEnum):
    """Supported InferGrid user roles."""

    ADMIN = "admin"
    DEVELOPER = "developer"
    VIEWER = "viewer"


class Permission(StrEnum):
    """Granular authorization scopes enforced on API routes and API keys."""

    USERS_MANAGE = "users:manage"
    MODELS_READ = "models:read"
    MODELS_WRITE = "models:write"
    MODELS_ARCHIVE = "models:archive"
    ARTIFACTS_WRITE = "artifacts:write"
    INFERENCE_EXECUTE = "inference:execute"
    API_KEYS_MANAGE = "api_keys:manage"
    RUNTIME_READ = "runtime:read"
    DEPLOYMENTS_READ = "deployments:read"
    DEPLOYMENTS_WRITE = "deployments:write"


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.ADMIN: frozenset(Permission),
    Role.DEVELOPER: frozenset(
        {
            Permission.MODELS_READ,
            Permission.MODELS_WRITE,
            Permission.MODELS_ARCHIVE,
            Permission.ARTIFACTS_WRITE,
            Permission.INFERENCE_EXECUTE,
            Permission.API_KEYS_MANAGE,
            Permission.RUNTIME_READ,
            Permission.DEPLOYMENTS_READ,
            Permission.DEPLOYMENTS_WRITE,
        }
    ),
    Role.VIEWER: frozenset(
        {
            Permission.MODELS_READ,
            Permission.DEPLOYMENTS_READ,
        }
    ),
}


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    """Authenticated caller identity resolved from JWT or scoped API key."""

    user_id: UUID
    email: str
    display_name: str
    role: Role
    auth_method: str  # "jwt" or "api_key"
    api_key_id: UUID | None = None
    scopes: frozenset[Permission] = frozenset()

    @property
    def actor_label(self) -> str:
        if self.api_key_id is not None:
            return f"apikey:{self.api_key_id}"
        return f"user:{self.user_id}"

    def has_permission(self, permission: Permission) -> bool:
        """Check whether principal holds ``permission`` (capped by owner role)."""
        role_allowed = ROLE_PERMISSIONS[self.role]
        if permission not in role_allowed:
            return False
        if self.auth_method == "api_key":
            return permission in self.scopes
        return True

    def can_read_model(self, model: ModelRecord) -> bool:
        """Return True when principal is permitted to view ``model`` metadata."""
        if not self.has_permission(Permission.MODELS_READ):
            return False
        if self.role is Role.ADMIN:
            return True
        if model.owner_user_id == self.user_id:
            return True
        return model.visibility == "shared"

    def can_mutate_model(self, model: ModelRecord) -> bool:
        """Return True when principal owns ``model`` or is ADMIN."""
        if self.role is Role.ADMIN:
            return True
        return model.owner_user_id == self.user_id


def validate_requested_scopes(role: Role, requested: list[str]) -> list[str]:
    """Ensure API key scopes are valid and never exceed the owner's role permissions."""
    if not requested:
        raise ValueError("At least one scope must be specified.")
    allowed = ROLE_PERMISSIONS[role]
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in requested:
        try:
            perm = Permission(raw.strip())
        except ValueError as exc:
            raise ValueError(f"Unknown permission scope '{raw}'.") from exc
        if perm not in allowed:
            raise ValueError(
                f"Scope '{perm.value}' exceeds permissions allowed for role '{role.value}'."
            )
        if perm.value not in seen:
            normalized.append(perm.value)
            seen.add(perm.value)
    return normalized
