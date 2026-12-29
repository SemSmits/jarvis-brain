"""App options, as filled in by the user in Home Assistant."""

import json
from dataclasses import dataclass
from pathlib import Path

OPTIONS_PATH = Path("/data/options.json")
DATABASE_PATH = Path("/data/jarvis.db")


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str = ""
    model: str = "claude-haiku-5-5"
    effort: str = "high"
    thinking: bool = True
    web: bool = True
    country: str = "NL"
    nightly_model: str = "claude-sonnet-5-6"
    guest_mode_entity: str = "input_boolean.jarvis_gastmodus"
    max_tokens: int = 6000

    @classmethod
    def load(cls, path: Path = OPTIONS_PATH) -> "Settings":
        if not path.exists():
            return cls()
        options = json.loads(path.read_text())
        known = {k: v for k, v in options.items() if k in cls.__dataclass_fields__ and v is not None}
        return cls(**known)
