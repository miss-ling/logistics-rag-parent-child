import React from "react";
import { createRoot } from "react-dom/client";
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  Database,
  FileSearch,
  Filter,
  FolderOpen,
  Loader2,
  RefreshCw,
  Search,
  Send,
  SlidersHorizontal,
  Upload,
} from "lucide-react";
import { assetUrl, getDocuments, getTables, getUploadJob, ingest, streamQuestion, uploadDocuments } from "./api";
import { PdfChunkPreview } from "./PdfChunkPreview";
import type { DocumentSummary, QueryResponse, SourceCitation, TableAudit, UploadJobStatus } from "./types";
import "./styles.css";

const exampleQuestions = [
  "包裹显示已签收但实际没有收到，应该怎么办？",
  "物流超过 48 小时没有更新，可以怎么处理？",
  "包裹丢失后申请理赔需要准备哪些材料？",
  "预售商品什么时候发货？",
];

function App() {
  const [documents, setDocuments] = React.useState<DocumentSummary[]>([]);
  const [selectedDocument, setSelectedDocument] = React.useState("");
  const [knowledgeType, setKnowledgeType] = React.useState("");
  const [issueType, setIssueType] = React.useState("");
  const [orderStatus, setOrderStatus] = React.useState("");
  const [policyType, setPolicyType] = React.useState("");
  const [contentType, setContentType] = React.useState("");
  const [question, setQuestion] = React.useState(exampleQuestions[0]);
  const [topK, setTopK] = React.useState(8);
  const [response, setResponse] = React.useState<QueryResponse | null>(null);
  const [tables, setTables] = React.useState<TableAudit[]>([]);
  const [showTables, setShowTables] = React.useState(false);
  const [selectedSource, setSelectedSource] = React.useState(0);
  const [loading, setLoading] = React.useState(false);
  const [streaming, setStreaming] = React.useState(false);
  const [ingesting, setIngesting] = React.useState(false);
  const [error, setError] = React.useState("");
  const [activeView, setActiveView] = React.useState<"ask" | "upload">("ask");

  const refreshDocuments = React.useCallback(async () => {
    try {
      const [nextDocuments, nextTables] = await Promise.all([getDocuments(), getTables()]);
      setDocuments(nextDocuments);
      setTables(nextTables);
    } catch (err) {
      setError(err instanceof Error ? err.message : "无法加载文档列表");
    }
  }, []);

  React.useEffect(() => {
    refreshDocuments();
  }, [refreshDocuments]);

  async function submitQuery(event?: React.FormEvent) {
    event?.preventDefault();
    if (!question.trim()) return;
    setLoading(true);
    setStreaming(false);
    setError("");
    setSelectedSource(0);
    setResponse(null);
    try {
      const filters = {
        document_id: selectedDocument || null,
        knowledge_type: knowledgeType || null,
        issue_type: issueType || null,
        order_status: orderStatus || null,
        policy_type: policyType || null,
        content_type: contentType || null,
      };
      await streamQuestion(question, filters, topK, {
        onSources: (sources) => {
          setStreaming(true);
          setResponse({ question, answer: "", sources });
        },
        onDelta: (text) => {
          setResponse((current) =>
            current ? { ...current, answer: current.answer + text } : current,
          );
        },
        onDone: () => {
          setStreaming(false);
        },
        onError: (message) => {
          setError(message);
          setStreaming(false);
        },
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setLoading(false);
      setStreaming(false);
    }
  }

  async function runIngest(ocr: boolean, vision = false) {
    setIngesting(true);
    setError("");
    try {
      await ingest(undefined, ocr, vision);
      await refreshDocuments();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ingestion failed");
    } finally {
      setIngesting(false);
    }
  }

  const selected = response?.sources[selectedSource] ?? null;
  const indexedChunks = documents.reduce((sum, doc) => sum + doc.chunk_count, 0);
  const indexedPages = documents.reduce((sum, doc) => sum + doc.page_count, 0);
  const tableCounts = tables.reduce(
    (acc, table) => {
      const key = table.quality_status ?? "unknown";
      acc[key] = (acc[key] ?? 0) + 1;
      return acc;
    },
    {} as Record<string, number>,
  );

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand-row">
          <div className="brand-mark">
            <Database size={20} />
          </div>
          <div>
            <h1>LogiRAG</h1>
            <p>物流规则与客服知识库</p>
          </div>
        </div>

        <section className="metrics">
          <div>
            <span>{documents.length}</span>
            <p>文档</p>
          </div>
          <div>
            <span>{indexedPages}</span>
            <p>页面</p>
          </div>
          <div>
            <span>{indexedChunks}</span>
            <p>知识块</p>
          </div>
        </section>

        <section className="table-health">
          <button className="table-health-toggle" onClick={() => setShowTables((value) => !value)}>
            <span>表格质检</span>
            <strong>{tables.length}</strong>
          </button>
          <div className="table-status-row">
            <span className="status-pass">{tableCounts.pass ?? 0} pass</span>
            <span className="status-review">{tableCounts.review ?? 0} review</span>
            <span className="status-fail">{tableCounts.fail ?? 0} fail</span>
          </div>
        </section>

        <section className="control-section">
          <div className="section-title">
            <Filter size={16} />
            <span>检索过滤</span>
          </div>
          <label>
            文档
            <select value={selectedDocument} onChange={(event) => setSelectedDocument(event.target.value)}>
              <option value="">全部已索引文档</option>
              {documents.map((doc) => (
                <option value={doc.id} key={doc.id}>
                  {doc.report_year ? `${doc.report_year} ` : ""}
                  {doc.file_name}
                </option>
              ))}
            </select>
          </label>
          <label>
            业务类型
            <select value={knowledgeType} onChange={(event) => setKnowledgeType(event.target.value)}>
              <option value="">全部业务</option>
              <option value="物流FAQ">物流 FAQ</option>
              <option value="包裹异常">包裹异常</option>
              <option value="物流理赔">物流理赔</option>
              <option value="退货规则">退货规则</option>
              <option value="换货规则">换货规则</option>
            </select>
          </label>
          <label>
            异常类型
            <select value={issueType} onChange={(event) => setIssueType(event.target.value)}>
              <option value="">全部异常</option>
              <option value="已签收未收到">已签收未收到</option>
              <option value="物流停滞">物流停滞</option>
              <option value="丢件">丢件</option>
              <option value="破损">破损</option>
              <option value="少件">少件</option>
              <option value="派送失败">派送失败</option>
              <option value="错误投递">错误投递</option>
            </select>
          </label>
          <label>
            订单状态
            <select value={orderStatus} onChange={(event) => setOrderStatus(event.target.value)}>
              <option value="">全部状态</option>
              <option value="待揽收">待揽收</option>
              <option value="运输中">运输中</option>
              <option value="派送中">派送中</option>
              <option value="已签收">已签收</option>
              <option value="退回中">退回中</option>
            </select>
          </label>
          <label>
            规则类型
            <select value={policyType} onChange={(event) => setPolicyType(event.target.value)}>
              <option value="">全部规则</option>
              <option value="丢失理赔">丢失理赔</option>
              <option value="破损理赔">破损理赔</option>
              <option value="运费险">运费险</option>
              <option value="七天无理由">七天无理由</option>
            </select>
          </label>
          <label>
            内容类型
            <select value={contentType} onChange={(event) => setContentType(event.target.value)}>
              <option value="">文本与表格</option>
              <option value="text">仅文本</option>
              <option value="table">仅表格</option>
              <option value="image">图片提取</option>
            </select>
          </label>
          <label>
            参考证据数
            <input
              type="range"
              min="3"
              max="14"
              value={topK}
              onChange={(event) => setTopK(Number(event.target.value))}
            />
            <span className="range-readout">{topK} 条证据</span>
          </label>
        </section>

        <section className="control-section">
          <div className="section-title">
            <SlidersHorizontal size={16} />
            <span>索引管理</span>
          </div>
          <button className="secondary-button" onClick={() => runIngest(false)} disabled={ingesting}>
            {ingesting ? <Loader2 className="spin" size={16} /> : <RefreshCw size={16} />}
            重新索引 PDF
          </button>
          <button className="secondary-button" onClick={() => runIngest(true)} disabled={ingesting}>
            {ingesting ? <Loader2 className="spin" size={16} /> : <FileSearch size={16} />}
            OCR 索引
          </button>
          <button className="secondary-button" onClick={() => runIngest(false, true)} disabled={ingesting}>
            {ingesting ? <Loader2 className="spin" size={16} /> : <FileSearch size={16} />}
            视觉模型索引
          </button>
        </section>
      </aside>

      <section className="workspace">
        <nav className="workspace-tabs" aria-label="Workspace">
          <button className={activeView === "ask" ? "active" : ""} onClick={() => setActiveView("ask")}>
            <BookOpen size={16} />
            智能问答
          </button>
          <button className={activeView === "upload" ? "active" : ""} onClick={() => setActiveView("upload")}>
            <Upload size={16} />
            上传文档
          </button>
        </nav>

        {error && <div className="error-banner">{error}</div>}

        {activeView === "upload" ? (
          <UploadScreen onError={setError} onRefreshDocuments={refreshDocuments} />
        ) : (
          <>
        <form className="query-bar" onSubmit={submitQuery}>
          <Search size={19} />
          <textarea
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="输入物流、理赔、配送或售后问题..."
            rows={2}
          />
          <button type="submit" disabled={loading || !question.trim()} title="发送问题">
            {loading ? <Loader2 className="spin" size={18} /> : <Send size={18} />}
          </button>
        </form>

        <div className="examples">
          {exampleQuestions.map((item) => (
            <button key={item} onClick={() => setQuestion(item)}>
              {item}
            </button>
          ))}
        </div>

        {showTables && (
          <section className="table-audit-panel">
            <div className="panel-heading">
              <FileSearch size={18} />
              <span>表格提取质检</span>
            </div>
            <div className="table-audit-grid">
              {tables.map((table) => (
                <article className={`table-card ${table.quality_status ?? "unknown"}`} key={table.chunk_id}>
                  <div className="table-card-top">
                    <strong>{table.citation_label}</strong>
                    <span>{table.quality_status ?? "unknown"}</span>
                  </div>
                  <div className="table-card-meta">
                    <span>{table.rows ?? "?"} x {table.cols ?? "?"}</span>
                    <span>score {table.quality_score?.toFixed(2) ?? "n/a"}</span>
                  </div>
                  {table.quality_issues.length > 0 && (
                    <p className="table-issues">{table.quality_issues.join(", ")}</p>
                  )}
                  <pre>{table.markdown_preview}</pre>
                </article>
              ))}
            </div>
          </section>
        )}

        <section className="answer-layout">
          <article className="answer-panel">
            <div className="panel-heading">
              <BookOpen size={18} />
              <span>回答</span>
            </div>
            {response ? (
              <>
                {streaming && <div className="streaming-status">正在生成回答...</div>}
                <AnswerText
                  answer={response.answer}
                  sources={response.sources}
                  onSelectSource={setSelectedSource}
                />
              </>
            ) : (
              <div className="empty-state">
                输入物流客服问题，系统会检索业务规则并基于证据回答，同时标注页码和原始文档位置。
              </div>
            )}
          </article>

          <aside className="sources-panel">
            <div className="panel-heading">
              <FileSearch size={18} />
              <span>检索证据</span>
            </div>
            <div className="source-list">
              {response?.sources.map((source, index) => (
                <button
                  className={index === selectedSource ? "source-item selected" : "source-item"}
                  key={source.chunk_id}
                  onClick={() => setSelectedSource(index)}
                >
                  <span>{index + 1}</span>
                  <strong>{source.citation_label}</strong>
                  <small>{source.content_type} · score {source.score.toFixed(2)}</small>
                </button>
              ))}
            </div>
            {selected && (
              <div className="source-detail">
                <div className="source-meta">
                  <span>{selected.report_type === "logistics_policy" ? "物流规则" : selected.report_type.replace("_", " ")}</span>
                  {selected.report_year && <span>{selected.report_year}</span>}
                  {selected.page_start && <span>第 {selected.page_start} 页</span>}
                  {selected.section_path.length > 0 && <span>{selected.section_path.join(" > ")}</span>}
                  {selected.content_type === "image" && <span>视觉提取</span>}
                </div>
                <SourcePreview source={selected} />
                <EvidenceHighlight source={selected} />
              </div>
            )}
          </aside>
        </section>
          </>
        )}
      </section>
    </main>
  );
}

function UploadScreen({
  onError,
  onRefreshDocuments,
}: {
  onError: (message: string) => void;
  onRefreshDocuments: () => Promise<void>;
}) {
  const folderInputRef = React.useRef<HTMLInputElement | null>(null);
  const fileInputRef = React.useRef<HTMLInputElement | null>(null);
  const [selectedFiles, setSelectedFiles] = React.useState<File[]>([]);
  const [job, setJob] = React.useState<UploadJobStatus | null>(null);
  const [uploading, setUploading] = React.useState(false);
  const [force, setForce] = React.useState(false);
  const [renderPages, setRenderPages] = React.useState(true);

  const pdfFiles = React.useMemo(
    () => selectedFiles.filter((file) => file.name.toLowerCase().endsWith(".pdf")),
    [selectedFiles],
  );
  const totalSize = pdfFiles.reduce((sum, file) => sum + file.size, 0);
  const progress = job?.total_files ? Math.round((job.processed_files / job.total_files) * 100) : 0;
  const activeJob = job?.status === "queued" || job?.status === "running";

  React.useEffect(() => {
    if (!job || !activeJob) return;
    const timer = window.setInterval(async () => {
      try {
        const nextJob = await getUploadJob(job.job_id);
        setJob(nextJob);
        if (nextJob.status === "completed" || nextJob.status === "failed") {
          window.clearInterval(timer);
          await onRefreshDocuments();
        }
      } catch (err) {
        onError(err instanceof Error ? err.message : "无法刷新入库进度");
      }
    }, 1200);
    return () => window.clearInterval(timer);
  }, [activeJob, job, onError, onRefreshDocuments]);

  function chooseFiles(fileList: FileList | null) {
    const nextFiles = Array.from(fileList ?? []);
    setSelectedFiles(nextFiles);
    setJob(null);
    onError("");
  }

  async function startUpload() {
    if (!pdfFiles.length) return;
    setUploading(true);
    onError("");
    try {
      const nextJob = await uploadDocuments(pdfFiles, force, renderPages);
      setJob(nextJob);
    } catch (err) {
      onError(err instanceof Error ? err.message : "上传失败");
    } finally {
      setUploading(false);
    }
  }

  return (
    <section className="upload-screen">
      <div className="upload-hero">
        <div>
          <span className="eyebrow">文档入库</span>
          <h2>上传物流知识库 PDF</h2>
          <p>选择文件夹或 PDF。系统会自动解析、语义切分、上下文增强、向量化和索引，并实时显示处理进度。</p>
        </div>
        <div className="upload-stats">
          <strong>{pdfFiles.length}</strong>
          <span>已选择 PDF</span>
          <small>{formatBytes(totalSize)}</small>
        </div>
      </div>

      <div className="upload-actions">
        <input
          ref={folderInputRef}
          type="file"
          accept="application/pdf,.pdf"
          multiple
          hidden
          onChange={(event) => chooseFiles(event.target.files)}
          {...{ webkitdirectory: "", directory: "" }}
        />
        <input
          ref={fileInputRef}
          type="file"
          accept="application/pdf,.pdf"
          multiple
          hidden
          onChange={(event) => chooseFiles(event.target.files)}
        />
        <button className="upload-choice" onClick={() => folderInputRef.current?.click()} type="button">
          <FolderOpen size={18} />
          选择文件夹
        </button>
        <button className="upload-choice" onClick={() => fileInputRef.current?.click()} type="button">
          <FileSearch size={18} />
          选择 PDF
        </button>
        <label className="inline-check">
          <input type="checkbox" checked={force} onChange={(event) => setForce(event.target.checked)} />
          强制重新索引同名文件
        </label>
        <label className="inline-check">
          <input type="checkbox" checked={renderPages} onChange={(event) => setRenderPages(event.target.checked)} />
          生成页面预览
        </label>
      </div>

      <div className="upload-progress-panel">
        <div className="progress-header">
          <div>
            <strong>{job?.message ?? (pdfFiles.length ? "准备上传" : "尚未选择 PDF")}</strong>
            <span>{job?.current_file ?? "文档将逐个处理，以保证解析和索引稳定。"}</span>
          </div>
          <button onClick={startUpload} disabled={!pdfFiles.length || uploading || activeJob} type="button">
            {uploading || activeJob ? <Loader2 className="spin" size={16} /> : <Upload size={16} />}
            {uploading ? "上传中..." : activeJob ? "处理中..." : "开始入库"}
          </button>
        </div>
        <div className="progress-track" aria-label="Ingestion progress">
          <span style={{ width: `${progress}%` }} />
        </div>
        <div className="progress-readout">
          <span>{job ? `${job.processed_files}/${job.total_files} 已完成` : `${pdfFiles.length} 个待处理`}</span>
          <span>{job?.failed_files ? `${job.failed_files} 个失败` : `${progress}%`}</span>
        </div>
      </div>

      <div className="upload-file-list">
        {(job?.files ?? pdfFiles.map(fileToQueuedJobFile)).map((file) => (
          <div className="upload-file-row" key={file.relative_path ?? file.name}>
            <span className={`file-status ${file.status}`}>
              {file.status === "indexed" ? <CheckCircle2 size={15} /> : file.status === "failed" ? <AlertCircle size={15} /> : <FileSearch size={15} />}
            </span>
            <div>
              <strong>{file.name}</strong>
              <small>{file.relative_path ?? file.status}{file.error ? ` · ${file.error}` : ""}</small>
            </div>
            <em>{file.status}</em>
          </div>
        ))}
      </div>
    </section>
  );
}

function fileToQueuedJobFile(file: File) {
  const relativePath = (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
  return {
    name: file.name,
    relative_path: relativePath,
    status: "queued",
    document_id: null,
    error: null,
  };
}

function formatBytes(bytes: number): string {
  if (!bytes) return "0 MB";
  const units = ["B", "KB", "MB", "GB"];
  const exponent = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / 1024 ** exponent).toFixed(exponent === 0 ? 0 : 1)} ${units[exponent]}`;
}

function AnswerText({
  answer,
  sources,
  onSelectSource,
}: {
  answer: string;
  sources: SourceCitation[];
  onSelectSource: (index: number) => void;
}) {
  return (
    <div className="answer-text">
      {answer.split("\n").map((line, index) => {
        if (line.trim().toLowerCase() === "references:") {
          return (
            <h3 className="references-title" key={`${index}-${line}`}>
              参考来源
            </h3>
          );
        }
        return (
          <p className={line.startsWith("- [") ? "reference-line" : undefined} key={`${index}-${line}`}>
            <ClickableCitations line={line} sources={sources} onSelectSource={onSelectSource} />
          </p>
        );
      })}
    </div>
  );
}

function ClickableCitations({
  line,
  sources,
  onSelectSource,
}: {
  line: string;
  sources: SourceCitation[];
  onSelectSource: (index: number) => void;
}) {
  const parts = line.split(/(\[\d+\])/g);
  return (
    <>
      {parts.map((part, index) => {
        const match = part.match(/^\[(\d+)\]$/);
        if (!match) return <React.Fragment key={`${part}-${index}`}>{part}</React.Fragment>;
        const sourceIndex = Number(match[1]) - 1;
        const source = sources[sourceIndex];
        if (!source) return <React.Fragment key={`${part}-${index}`}>{part}</React.Fragment>;
        return (
          <button
            className="citation-chip"
            key={`${part}-${index}`}
            title={source.citation_label}
            onClick={() => onSelectSource(sourceIndex)}
            type="button"
          >
            {part}
          </button>
        );
      })}
    </>
  );
}

function SourcePreview({ source }: { source: SourceCitation }) {
  const pdfPageUrl = source.pdf_url ? buildPdfUrl(source, false) : "";
  const pdfSearchUrl = source.pdf_url ? buildPdfUrl(source, true) : "";
  const imageUrl = assetUrl(source.page_image_url);

  return (
    <div className="source-preview">
      <div className="preview-actions">
        {source.pdf_url && (
          <a href={pdfPageUrl} target="_blank" rel="noreferrer">
            打开 PDF 页面
          </a>
        )}
        {pdfSearchUrl && (
          <a href={pdfSearchUrl} target="_blank" rel="noreferrer">
            在 PDF 中定位证据
          </a>
        )}
        {source.page_image_url && (
          <a href={imageUrl} target="_blank" rel="noreferrer">
            打开页面图片
          </a>
        )}
      </div>
      {pdfPageUrl ? (
        <PdfChunkPreview source={source} />
      ) : imageUrl ? (
        <img src={imageUrl} alt={source.citation_label} />
      ) : (
        <div className="preview-empty">该证据暂无可用的文档预览。</div>
      )}
    </div>
  );
}

function EvidenceHighlight({ source }: { source: SourceCitation }) {
  return (
    <section className={`chunk-highlight ${source.content_type}`}>
      <div className="chunk-highlight-heading">
        <strong>召回证据原文</strong>
        <span>{source.content_type}</span>
      </div>
      <pre>{source.text}</pre>
    </section>
  );
}

function buildPdfUrl(source: SourceCitation, includeSearch: boolean): string {
  const baseUrl = assetUrl(source.pdf_url);
  const params = new URLSearchParams();
  if (source.page_start) params.set("page", String(source.page_start));
  if (includeSearch) {
    const phrase = chunkSearchPhrase(source.text);
    if (phrase) params.set("search", phrase);
  }
  const hash = params.toString();
  return hash ? `${baseUrl}#${hash}` : baseUrl;
}

function chunkSearchPhrase(text: string): string {
  const cleanLines = text
    .split("\n")
    .map((line) => line.replace(/[|*_`#>-]/g, " ").replace(/\s+/g, " ").trim())
    .filter((line) => line.length > 24 && !/^[-\s]+$/.test(line));
  const candidate = cleanLines[0] ?? text.replace(/\s+/g, " ").trim();
  return candidate.slice(0, 120);
}

createRoot(document.getElementById("root")!).render(<App />);
