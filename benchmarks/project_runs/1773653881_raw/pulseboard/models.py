from dataclasses import dataclass, field


@dataclass
class Task:
    id: int = 0
    title: str
    status: str = "todo"
    tags: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: date.today().isoformat())
    due: str | None = None
    priority: int = 3
