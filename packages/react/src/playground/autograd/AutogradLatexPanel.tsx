import katex from "katex";
import { autogradToLatex, type AutogradGraph } from "@ml-vis/core/autograd";
import "katex/dist/katex.min.css";

export function AutogradLatexPanel({ graph }: { graph: AutogradGraph }) {
  const lines = autogradToLatex(graph);

  return (
    <aside className="nn-flow-dock nn-flow-dock--right ag-latex-panel" aria-label="LaTeX" data-testid="autograd-latex">
      <h2 className="nn-flow-dock-title">LaTeX</h2>
      <div className="ag-latex-lines">
        {lines.length > 0 ? (
          lines.map((line, index) => (
            <div
              className="ag-latex-line"
              data-testid="autograd-latex-line"
              key={`${index}:${line}`}
              dangerouslySetInnerHTML={{
                __html: katex.renderToString(line, { displayMode: true, throwOnError: false }),
              }}
            />
          ))
        ) : (
          <span className="ag-latex-empty">—</span>
        )}
      </div>
    </aside>
  );
}
