from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class QueryFilters(BaseModel):
    document_id: str | None = None
    file_name: str | None = None
    report_year: int | None = None
    report_year_min: int | None = None
    report_year_max: int | None = None
    report_type: str | None = None
    content_type: str | None = None
    # [新增] 物流业务过滤字段
    knowledge_type: str | None = Field(
        default=None,
        description="物流FAQ、包裹异常、物流理赔、退货规则、换货规则",
    )
    issue_type: str | None = Field(
        default=None,
        description="丢件、破损、少件、配送延迟、已签收未收到等",
    )
    carrier: str | None = Field(
        default=None,
        description="快递公司",
    )
    order_status: str | None = Field(
        default=None,
        description="待揽收、运输中、派送中、已签收、退回中等",
    )
    policy_type: str | None = Field(
        default=None,
        description="丢失理赔、破损理赔、运费险、七天无理由等",
    )


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    filters: QueryFilters = Field(default_factory=QueryFilters)
    top_k: int | None = None


class SourceCitation(BaseModel):
    chunk_id: str
    document_id: str
    file_name: str
    report_year: int | None
    report_type: str
    page_start: int | None
    page_end: int | None
    citation_label: str
    content_type: str
    text: str
    score: float
    page_image_path: str | None = None
    section_path: list[str] = Field(default_factory=list)
    pdf_url: str | None = None
    page_image_url: str | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceCitation]


class DocumentSummary(BaseModel):
    id: str
    file_name: str
    report_year: int | None
    report_type: str
    title: str | None
    page_count: int
    status: str
    chunk_count: int


class TableAudit(BaseModel):
    chunk_id: str
    document_id: str
    file_name: str
    report_year: int | None
    page_start: int | None
    citation_label: str
    rows: int | None
    cols: int | None
    quality_score: float | None
    quality_status: str | None
    quality_issues: list[str]
    csv_path: str | None
    html_path: str | None
    json_path: str | None
    markdown_preview: str
    extraction_method: str = "pymupdf"
    bbox: list[float] | None = None


class UploadJobFile(BaseModel):
    name: str
    relative_path: str | None = None
    status: str
    document_id: str | None = None
    error: str | None = None


class UploadJobStatus(BaseModel):
    job_id: str
    status: str
    total_files: int
    processed_files: int
    failed_files: int
    current_file: str | None = None
    message: str
    files: list[UploadJobFile]
    started_at: float
    finished_at: float | None = None


class HandoffTranscriptItem(BaseModel):
    role: Literal["customer", "agent"]
    text: str = Field(min_length=1, max_length=4000)


class HandoffCreateRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    transcript: list[HandoffTranscriptItem] = Field(default_factory=list)


class HandoffMessageCreate(BaseModel):
    body: str = Field(min_length=1, max_length=4000)


class AgentClaimRequest(BaseModel):
    agent_name: str = Field(min_length=1, max_length=120)


class HandoffMessageRecord(BaseModel):
    id: int
    sender: Literal["customer", "agent", "system"]
    body: str
    created_at: datetime


class HandoffSessionRecord(BaseModel):
    id: str
    status: Literal["queued", "active", "closed"]
    reason: str
    assigned_agent: str | None = None
    auto_connect_after_seconds: int = 10
    created_at: datetime
    updated_at: datetime
    messages: list[HandoffMessageRecord] = Field(default_factory=list)
