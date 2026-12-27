"""Persistent, file-backed identity for SoraAgent.

``USER.md`` is the single authoritative place for durable facts about the user.
``SOUL.md`` is the single authoritative place for the agent's stable persona.
Both files use a deliberately small, strict format so they can be injected into
the system prompt without a parser or schema:

    - Key: Value

There is no AGENTS.md support in this module and there must never be any.  The
only documents loaded here are exactly ``USER.md`` and ``SOUL.md``; there is no
directory scan and no fallback that would pick up another Markdown file.

Every accepted edit is written atomically and the previous active backup is
archived.  Backups are lossless gzip files because identity is a core feature
and must not depend on the optional ``zstandard`` package.  Retention defaults
to three backup payloads per document: the newest active backup plus two older
archives.
"""

from __future__ import annotations

from ..audit import append_event as append_event
from .config import _ANY_EDIT_OPEN_RE as _ANY_EDIT_OPEN_RE
from .config import _ANY_EDIT_RE as _ANY_EDIT_RE
from .config import _BACKUP_PREFIX as _BACKUP_PREFIX
from .config import _KIND_LABELS as _KIND_LABELS
from .config import _KIND_LIMITS as _KIND_LIMITS
from .config import _PHONE_RE as _PHONE_RE
from .config import _PLACEHOLDERS as _PLACEHOLDERS
from .config import _PROFILE_PATTERNS as _PROFILE_PATTERNS
from .config import _SECRET_KEY_PARTS as _SECRET_KEY_PARTS
from .config import _SECRET_PATTERNS as _SECRET_PATTERNS
from .config import _SECRET_VALUE_PATTERNS as _SECRET_VALUE_PATTERNS
from .config import _SENTINEL_RE as _SENTINEL_RE
from .config import _SOUL_EDIT_CLOSE_RE as _SOUL_EDIT_CLOSE_RE
from .config import _SOUL_EDIT_OPEN_RE as _SOUL_EDIT_OPEN_RE
from .config import _SOUL_EDIT_RE as _SOUL_EDIT_RE
from .config import _USER_EDIT_CLOSE_RE as _USER_EDIT_CLOSE_RE
from .config import _USER_EDIT_OPEN_RE as _USER_EDIT_OPEN_RE
from .config import _USER_EDIT_RE as _USER_EDIT_RE
from .config import DEFAULT_MAX_REPAIRS as DEFAULT_MAX_REPAIRS
from .config import DEFAULT_RETENTION as DEFAULT_RETENTION
from .config import IDENTITY_HEADING as IDENTITY_HEADING
from .config import PROFILE_MARKER as PROFILE_MARKER
from .config import PROFILE_WITHHELD as PROFILE_WITHHELD
from .config import SECRET_MARKER as SECRET_MARKER
from .config import SOUL_LIMIT as SOUL_LIMIT
from .config import STATE_HEADING as STATE_HEADING
from .config import USER_LIMIT as USER_LIMIT
from .config import BackupInfo as BackupInfo
from .config import ExtractedIdentityEdits as ExtractedIdentityEdits
from .config import IdentityApply as IdentityApply
from .config import IdentityBackupError as IdentityBackupError
from .config import IdentityConfig as IdentityConfig
from .config import IdentityError as IdentityError
from .config import IdentityIssue as IdentityIssue
from .config import IdentityLoad as IdentityLoad
from .config import IdentityValidation as IdentityValidation
from .config import _as_utc as _as_utc
from .config import _clamp_int as _clamp_int
from .config import _env_bool as _env_bool
from .config import _env_int as _env_int
from .config import _has_control_chars as _has_control_chars
from .config import _is_placeholder as _is_placeholder
from .config import _now as _now
from .config import _parse_bullets as _parse_bullets
from .config import _secret_key as _secret_key
from .config import _secret_value as _secret_value
from .config import canonicalize as canonicalize
from .config import log as log
from .monitor import IdentityMonitor as IdentityMonitor
from .monitor import StreamingEditFilter as StreamingEditFilter
from .monitor import _collapse_text as _collapse_text
from .monitor import _extract_block as _extract_block
from .monitor import extract_identity_edits as extract_identity_edits
from .store import IdentityStore as IdentityStore
from .store import default_identity as default_identity
