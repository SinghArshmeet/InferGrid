"""InferGrid model registry contracts, versioning, provenance, and service."""

from backend.registry.contracts import (
    ArtifactFormat,
    ArtifactRecord,
    ConsistencyReport,
    ModelRecord,
    ModelVersionRecord,
    RegistryEventRecord,
    ValidationEvidenceRecord,
    ValidationOutcome,
    VersionStatus,
    VersionTagRecord,
)
from backend.registry.exceptions import RegistryError, RegistryErrorCode
from backend.registry.provenance import (
    build_engine_model_spec,
    match_validation_evidence,
    resolve_precision_eligibility,
    to_engine_validation_record,
)
from backend.registry.service import ModelRegistryService
from backend.registry.validation import (
    ALLOWED_VERSION_TRANSITIONS,
    normalize_model_name,
    validate_version_tag,
)
from backend.registry.versioning import SemanticVersion

__all__ = [
    "ALLOWED_VERSION_TRANSITIONS",
    "ArtifactFormat",
    "ArtifactRecord",
    "ConsistencyReport",
    "ModelRecord",
    "ModelRegistryService",
    "ModelVersionRecord",
    "RegistryError",
    "RegistryErrorCode",
    "RegistryEventRecord",
    "SemanticVersion",
    "ValidationEvidenceRecord",
    "ValidationOutcome",
    "VersionStatus",
    "VersionTagRecord",
    "build_engine_model_spec",
    "match_validation_evidence",
    "normalize_model_name",
    "resolve_precision_eligibility",
    "to_engine_validation_record",
    "validate_version_tag",
]
