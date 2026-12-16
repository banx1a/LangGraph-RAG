from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("session_id", "question", mode="before")
    @classmethod
    def _strip_text(cls, value):
        return value.strip() if isinstance(value, str) else value


class Citation(BaseModel):
    index: int
    source: str
    page: int
    category: str = ""
    snippet: str = ""


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    route: str
    query: str
    retry_count: int
    latency_ms: int
