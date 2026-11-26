import re

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from agent_my.tools.registry import ToolRegistry


LOAD_SKILL = "load_skill"
SKILL_MENTION = re.compile(r"^\s*\$([a-z0-9]+(?:-[a-z0-9]+)*)(?=\s|$)")


class SkillSelectionError(ValueError):
    pass


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    content: str


def _read_skill(directory: Path) -> Skill:
    path = directory / "SKILL.md"
    if directory.is_symlink() or path.is_symlink():
        raise ValueError("символьные ссылки в каталоге скиллов не поддерживаются")

    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()
    if not lines or lines[0] != "---":
        raise ValueError("в начале SKILL.md ожидается блок YAML между строками ---")

    end = next((index for index in range(1, len(lines)) if lines[index] == "---"), None)
    if end is None:
        raise ValueError("не найдена закрывающая строка --- для блока YAML")

    metadata = yaml.safe_load("\n".join(lines[1:end]))
    if not isinstance(metadata, dict):
        raise ValueError("блок YAML должен содержать поля name и description")

    name = metadata.get("name")
    if (
        not isinstance(name, str)
        or len(name) > 64
        or re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) is None
    ):
        raise ValueError("name должен содержать до 64 строчных букв, цифр и дефисов")
    if name != directory.name:
        raise ValueError("name должен совпадать с именем папки скилла")

    description = metadata.get("description")
    if not isinstance(description, str) or not 1 <= len(description.strip()) <= 1024:
        raise ValueError("description должен содержать от 1 до 1024 символов")
    if not "\n".join(lines[end + 1:]).strip():
        raise ValueError("после блока YAML ожидаются инструкции скилла")

    return Skill(name=name, description=description.strip(), content=content)


def discover_skills(root: Path) -> tuple[dict[str, Skill], dict[str, str]]:
    skills = {}
    errors = {}

    try:
        entries = sorted(root.iterdir())
    except OSError as exc:
        return skills, {"catalog": str(exc)}

    for directory in entries:
        try:
            if not directory.is_dir():
                continue
            skill = _read_skill(directory)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            errors[directory.name] = str(exc)
            continue
        skills[skill.name] = skill

    return skills, errors


def register_skill_loader(registry: "ToolRegistry", skills: dict[str, Skill]) -> None:
    def load_skill(name: str, result_limit: int | None = None) -> dict:
        skill = skills.get(name)
        if skill is None:
            raise ValueError(f"скилл не найден в каталоге: {name}")
        return {"name": skill.name, "content": skill.content}

    registry.register(
        name=LOAD_SKILL,
        description="прочитать полную инструкцию скилла по имени из каталога запуска",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string", "minLength": 1}},
            "required": ["name"],
            "additionalProperties": False,
        },
        handler=load_skill,
    )
