from typing import Literal
from pydantic import BaseModel, HttpUrl, Field


class Vacancy(BaseModel):
    title: str = Field(min_length=1)
    company: str = Field(min_length=1)
    content: str = Field(min_length=1)

    salary: str | None = None
    location: str | None = None

    url: HttpUrl


class JsonListConfig(BaseModel):
    api_url: HttpUrl
    items_path: list[str]

    id_field: str
    title_field: str

    query_params: dict[str, str | int] = Field(
        default_factory=dict
    )


class ValidationReport(BaseModel):
    valid: bool
    records_checked: int = 0
    errors: list[str] = Field(default_factory=list)


class InvestigationResult(BaseModel):
    status: Literal["validated", "needs_review"]
    config: JsonListConfig | None = None
    reason: str


class InspectPageRequest(BaseModel):
    url: HttpUrl