"""NeuralAgent Form Models and Schemas."""

from enum import Enum
from typing import List, Optional
from datetime import datetime
from pydantic import BaseModel, Field


class QuestionType(str, Enum):
    SHORT_TEXT = "short_text"
    LONG_TEXT = "long_text"
    MULTIPLE_CHOICE = "multiple_choice"
    CHECKBOX = "checkbox"
    DROPDOWN = "dropdown"
    FILE_UPLOAD = "file_upload"
    DATE = "date"
    TIME = "time"
    LINEAR_SCALE = "linear_scale"
    MULTIPLE_CHOICE_GRID = "mcq_grid"
    CHECKBOX_GRID = "checkbox_grid"


class FormField(BaseModel):
    field_id: str
    question: str
    question_type: QuestionType
    options: List[str] = Field(default_factory=list)
    is_required: bool = False
    helper_text: str = ""
    section: str = ""
    # Provider specific raw data if needed for precise filling
    provider_raw_data: Optional[dict] = None


class FormAnswer(BaseModel):
    field_id: str
    question: str
    question_type: QuestionType
    answer: str | List[str]
    confidence: float = 1.0
    source: str = "llm"  # "llm" | "profile" | "hardcoded" | "user_edit"
    # Optional explainability field from LLM
    reasoning: Optional[str] = None


class FormFillPreview(BaseModel):
    preview_id: str
    form_url: str
    provider: str  # "google_forms" | "typeform" | "jotform" | "generic"
    form_title: str
    metadata: dict = Field(default_factory=dict)  # company, role
    fields: List[FormField] = Field(default_factory=list)
    answers: List[FormAnswer] = Field(default_factory=list)
    filled_screenshot_b64: Optional[str] = None
    
    # Workflow status: "extracting" | "generating" | "preview" | "filled" | "error"
    status: str = "extracting"
    error: Optional[str] = None
    
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class FillRequest(BaseModel):
    url: str
    instructions: Optional[str] = None


class EditAnswerRequest(BaseModel):
    field_id: str
    new_answer: str | List[str]
