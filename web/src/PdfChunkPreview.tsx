import { assetUrl } from "./api";
import type { SourceCitation } from "./types";

export function PdfChunkPreview({ source }: { source: SourceCitation }) {
  const pdfUrl = assetUrl(source.pdf_url);
  if (!pdfUrl) {
    return (
      <div className="preview-empty">
        该证据没有可用的 PDF 页面。
      </div>
    );
  }

  const page = source.page_start ?? 1;
  return (
    <div className="pdf-highlight-viewer">
      <iframe
        src={`${pdfUrl}#page=${page}`}
        title={`${source.file_name} 第 ${page} 页`}
      />
      <div className="pdf-highlight-status">
        当前定位：第 {page} 页。原始召回文本已显示在证据高亮区。
      </div>
    </div>
  );
}
