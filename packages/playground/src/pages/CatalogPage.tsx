import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useI18n } from "@ml-vis/react";
import { LocaleSwitcher } from "../LocaleSwitcher";
import { usePlaygroundT } from "../i18n";
import { visualizations } from "../visualizations";
import { CatalogTopicGraph } from "../catalog/CatalogTopicGraph";
import { searchCatalog, theoryNodeKey } from "../catalog/search";
import { getTheoryById, theoryBlocks } from "../theory";
import { catalogKnowledgeTree, type CatalogTreeNode } from "../catalog/tree";

type CatalogMode = "graph" | "list";

const MODE_STORAGE_KEY = "ml-vis:catalog-mode";

function readStoredMode(): CatalogMode {
  return localStorage.getItem(MODE_STORAGE_KEY) === "graph" ? "graph" : "list";
}

export function CatalogPage() {
  const { locale } = useI18n();
  const t = usePlaygroundT(locale);
  const [mode, setMode] = useState<CatalogMode>(readStoredMode);

  useEffect(() => {
    localStorage.setItem(MODE_STORAGE_KEY, mode);
  }, [mode]);
  const [query, setQuery] = useState("");

  return (
    <div className="catalog-page">
      <div className="catalog-intro">
        <div className="catalog-intro-head">
          <input
            type="search"
            className="catalog-search"
            placeholder={t("catalogSearchPlaceholder")}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Escape") setQuery("");
            }}
          />
          <div className="catalog-mode-switch">
            <button
              type="button"
              className={`catalog-mode-option${mode === "graph" ? " selected" : ""}`}
              aria-pressed={mode === "graph"}
              onClick={() => setMode("graph")}
            >
              {t("catalogViewGraph")}
            </button>
            <button
              type="button"
              className={`catalog-mode-option${mode === "list" ? " selected" : ""}`}
              aria-pressed={mode === "list"}
              onClick={() => setMode("list")}
            >
              {t("catalogViewList")}
            </button>
          </div>
          <LocaleSwitcher />
          <span className="catalog-wip-badge">{t("siteUnderDevelopment")}</span>
        </div>
      </div>
      {mode === "graph" ? <CatalogTopicGraph query={query} /> : <CatalogOutline query={query} />}
    </div>
  );
}

/** Flat hierarchical list of the knowledge tree, styled like a book's TOC. */
function CatalogOutline({ query }: { query: string }) {
  const { locale } = useI18n();
  const t = usePlaygroundT(locale);
  const search = searchCatalog(locale, query);
  const label = (node: CatalogTreeNode) => (locale === "ru" ? node.label.ru : node.label.en);

  const sections = catalogKnowledgeTree.children ?? [];
  const vizById = new Map(visualizations.map((viz) => [viz.id, viz]));

  // Visualizations the tree doesn't reference still surface when they match.
  const treeVizIds = new Set<string>();
  const treeTheoryIds = new Set<string>();
  for (const section of sections) {
    for (const subtopic of section.children ?? []) {
      for (const vizId of subtopic.vizIds ?? []) treeVizIds.add(vizId);
      for (const id of subtopic.theoryIds ?? []) treeTheoryIds.add(id);
    }
  }
  const extraViz = search.searching
    ? visualizations.filter((viz) => search.lit.has(viz.id) && !treeVizIds.has(viz.id))
    : [];

  const extraTheory = search.searching
    ? theoryBlocks.filter((block) => search.matchedTheory.has(theoryNodeKey(block.id)) && !treeTheoryIds.has(block.id))
    : [];

  const nothingFound =
    search.searching &&
    extraViz.length === 0 &&
    extraTheory.length === 0 &&
    !sections.some((section) => search.lit.has(section.id));

  return (
    <div className="catalog-outline">
      {sections.map((section, sectionIndex) => {
        if (search.searching && !search.lit.has(section.id)) return null;
        const sectionNo = sectionIndex + 1;
        return (
          <section key={section.id} className="catalog-outline-section">
            <h3 className="catalog-outline-topic">
              <span className="catalog-outline-number">{sectionNo}.</span>
              {label(section)}
            </h3>
            <ul className="catalog-outline-list">
              {(section.children ?? []).map((subtopic, subtopicIndex) => {
                if (search.searching && !search.lit.has(subtopic.id)) return null;
                const vizIds = (subtopic.vizIds ?? []).filter(
                  (vizId) => !search.searching || search.lit.has(vizId),
                );
                const theoryIds = (subtopic.theoryIds ?? []).filter(
                  (id) => !search.searching || search.lit.has(theoryNodeKey(id)),
                );
                const hasMaterial = vizIds.length > 0 || theoryIds.length > 0;
                return (
                  <li
                    key={subtopic.id}
                    className={`catalog-outline-entry${hasMaterial ? "" : " is-planned"}`}
                  >
                    <span className="catalog-outline-number">
                      {sectionNo}.{subtopicIndex + 1}.
                    </span>
                    <span className="catalog-outline-body">
                      <span className="catalog-outline-label">{label(subtopic)}</span>
                      {hasMaterial && (
                        <span className="catalog-outline-links">
                          {theoryIds.map((id) => {
                            const block = getTheoryById(id);
                            if (!block) return null;
                            return (
                              <Link key={id} to={block.path} className="catalog-outline-link is-theory">
                                {t(block.titleKey)}
                              </Link>
                            );
                          })}
                          {vizIds.map((vizId) => {
                            const viz = vizById.get(vizId);
                            if (!viz) return null;
                            return (
                              <Link key={vizId} to={viz.path} className="catalog-outline-link">
                                {t(viz.titleKey)}
                              </Link>
                            );
                          })}
                        </span>
                      )}
                    </span>
                  </li>
                );
              })}
            </ul>
          </section>
        );
      })}
      {extraViz.length > 0 && (
        <section className="catalog-outline-section">
          <h3 className="catalog-outline-topic">{t("catalogOtherMatches")}</h3>
          <ul className="catalog-outline-list">
            {extraViz.map((viz) => (
              <li key={viz.id} className="catalog-outline-entry">
                <span className="catalog-outline-links">
                  <Link to={viz.path} className="catalog-outline-link">
                    {t(viz.titleKey)}
                  </Link>
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}
      {extraTheory.length > 0 && (
        <section className="catalog-outline-section">
          <h3 className="catalog-outline-topic">{t("catalogOtherMatches")}</h3>
          <ul className="catalog-outline-list">
            {extraTheory.map((block) => (
              <li key={block.id} className="catalog-outline-entry">
                <span className="catalog-outline-links">
                  <Link to={block.path} className="catalog-outline-link is-theory">
                    {t(block.titleKey)}
                  </Link>
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}
      {nothingFound && <p className="catalog-list-empty">{t("catalogSearchEmpty")}</p>}
    </div>
  );
}
