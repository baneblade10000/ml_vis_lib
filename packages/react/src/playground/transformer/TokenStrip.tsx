export interface TokenStripProps {
  tokens: number[];
  /** Display label per token id (from the snapshot). */
  labels: string[];
  tone?: "input" | "target" | "prediction";
  /** For `prediction`: expected tokens to mark correct/incorrect positions. */
  expected?: number[];
}

/**
 * Labels of `tokens` as the sentence is written: its first word opens with a
 * capital letter. The engine keeps every word lower-case — case is the view's.
 */
export function sentenceLabels(tokens: number[], labels: string[]): string[] {
  let opened = false;
  return tokens.map((tok) => {
    const label = labels[tok] ?? "?";
    if (opened || tok >= labels.length - 2) return label;
    opened = true;
    return label.charAt(0).toUpperCase() + label.slice(1);
  });
}

export function TokenStrip({ tokens, labels, tone = "input", expected }: TokenStripProps) {
  const texts = sentenceLabels(tokens, labels);
  return (
    <div className={`tf-tokens tf-tokens--${tone}`}>
      {tokens.map((tok, i) => {
        const special = tok >= labels.length - 2;
        const correct = expected && i < expected.length ? expected[i] === tok : null;
        return (
          <span
            key={i}
            className={`tf-token${special ? " tf-token--special" : ""}${
              correct === true ? " tf-token--ok" : correct === false ? " tf-token--bad" : ""
            }`}
          >
            {texts[i]}
            {correct === true && <i className="tf-token__mark" aria-hidden>✓</i>}
            {correct === false && <i className="tf-token__mark" aria-hidden>✗</i>}
          </span>
        );
      })}
      {tokens.length === 0 && <span className="tf-token tf-token--special">∅</span>}
    </div>
  );
}
