"""Conservative sanitizer for curated, local sharing copies of evidence metadata."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

PRIVATE_KEYS = {
    "api_key", "access_token", "authorization", "password", "secret", "prompt",
    "private_prompt", "environment_variables", "command_line", "uuid", "gpu_uuid",
    "host_fingerprint",
}


def sanitize_share(value: Any, root: Path) -> Any:
    if isinstance(value, dict):
        return {
            key: "<REDACTED>" if key.lower() in PRIVATE_KEYS else sanitize_share(item, root)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [sanitize_share(item, root) for item in value]
    if isinstance(value, str):
        for path in (root.resolve(), Path.home().resolve()):
            value = re.sub(re.escape(str(path)), "<LOCAL_PATH>", value, flags=re.I)
        value = re.sub(r"(?i)Bearer\s+\S+", "Bearer <REDACTED>", value)
        value = re.sub(r"\b(?:sk-[A-Za-z0-9_-]+|ghp_[A-Za-z0-9_-]+)\b", "<REDACTED>", value)
        value = re.sub(r"(?i)\bGPU-[0-9a-f-]{16,}\b", "<REDACTED_DEVICE>", value)
        value = re.sub(r"(?i)[A-Z]:[\\/][^\s\"']+", "<LOCAL_PATH>", value)
        return value
    return value
