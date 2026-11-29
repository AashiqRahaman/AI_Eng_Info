from typing import Literal
from pydantic import BaseModel, Field

class Citation(BaseModel):
    source_id: str = Field(description="Exact ID of the document chunk")
    quote: str = Field(max_length=200, description="Verbatim supporting snippet")

class RAGResponse(BaseModel):
    answer: str = Field(description="Direct, factual answer based only on the provided context")
    intent: Literal["factual", "analytical", "out_of_scope"] = Field(
        description="Classification of the user query"
    )
    confidence: float = Field(
        ge=0.0, 
        le=1.0, 
        description="Confidence score between 0.0 and 1.0"
    )
    citations: list[Citation] = Field(
        default_factory=list, 
        description="Supporting sources; leave empty if out_of_scope"
    )
    follow_up: str | None = Field(
        default=None, 
        description="Optional clarifying question if context is ambiguous"
    )