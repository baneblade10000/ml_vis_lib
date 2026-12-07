import { Link, Navigate, useParams } from "react-router-dom";
import { useI18n } from "@ml-vis/react";
import { LocaleSwitcher } from "../LocaleSwitcher";
import { usePlaygroundT } from "../i18n";
import { getTheoryById } from "../theory";

/** A theory block: a PDF document shown inline under a header with its title. */
export function TheoryPage() {
  const { id } = useParams<{ id: string }>();
  const { locale } = useI18n();
  const t = usePlaygroundT(locale);
  const block = id ? getTheoryById(id) : undefined;

  if (!block) {
    return <Navigate to="/" replace />;
  }

  const title = t(block.titleKey);
  const src = `${import.meta.env.BASE_URL}${block.file}`;

  return (
    <div className="viz-page theory-page">
      <div className="viz-page-top">
        <Link to="/" className="catalog-back catalog-back--toolbar">
          ← {t("backToCatalog")}
        </Link>
        <h2 className="viz-page-title">{title}</h2>
        <span className="viz-page-badge">{t("theoryPages").replace("{n}", String(block.pages))}</span>
        <div className="viz-page-actions">
          <a
            href={src}
            target="_blank"
            rel="noopener noreferrer"
            className="nn-btn nn-btn--ghost viz-page-action"
          >
            {t("theoryOpenPdf")}
          </a>
          <a href={src} download className="nn-btn nn-btn--ghost viz-page-action">
            {t("theoryDownloadPdf")}
          </a>
        </div>
        <LocaleSwitcher />
      </div>
      <div className="theory-frame">
        <iframe
          className="public-page-frame"
          src={`${src}#toolbar=1`}
          title={title}
          aria-label={title}
        >
          <p className="theory-meta">{t("theoryNoPreview")}</p>
        </iframe>
      </div>
    </div>
  );
}
