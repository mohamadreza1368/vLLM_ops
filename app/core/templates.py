from pathlib import Path
from fastapi.templating import Jinja2Templates
from .formatters import format_compact

templates_dir = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))
templates.env.filters["compact"] = format_compact
