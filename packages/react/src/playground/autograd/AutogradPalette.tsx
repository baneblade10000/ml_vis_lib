import { AUTOGRAD_PALETTE_OPS, OP_SPECS, type AutogradOp } from "@ml-vis/core/autograd";
import katex from "katex";
import { AUTOGRAD_DRAG_TYPE } from "./adapter";
import { useAutogradMessages } from "./messages";

function onDragStart(event: React.DragEvent, op: AutogradOp) {
  event.dataTransfer.setData(AUTOGRAD_DRAG_TYPE, op);
  event.dataTransfer.setData("text/plain", op);
  event.dataTransfer.effectAllowed = "move";
}

const ARG_OPS: AutogradOp[] = AUTOGRAD_PALETTE_OPS.filter((op) => op === "input" || op === "const");
const FN_OPS: AutogradOp[] = AUTOGRAD_PALETTE_OPS.filter((op) => op !== "input" && op !== "const");

function PaletteGroup({
  title,
  ops,
  onAddOp,
}: {
  title: string;
  ops: AutogradOp[];
  onAddOp: (op: AutogradOp) => void;
}) {
  const t = useAutogradMessages();
  return (
    <>
      <div className="nn-network-palette-title">{title}</div>
      <div className="nn-network-palette-items ag-palette-items">
        {ops.map((op) => (
          <div
            key={op}
            className="nn-network-palette-item ag-palette-item"
            draggable
            role="button"
            tabIndex={0}
            data-testid={`autograd-palette-add-${op}`}
            onDragStart={(e) => onDragStart(e, op)}
            onClick={() => onAddOp(op)}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                onAddOp(op);
              }
            }}
            title={t.opLabels[op]}
          >
            <span
              className={`nn-network-palette-icon ag-palette-icon${OP_SPECS[op].symbol.length > 2 ? " ag-palette-icon--word" : ""}`}
            >
              {op === "input" ? (
                <span
                  className="ag-palette-variable-icon"
                  aria-hidden="true"
                  dangerouslySetInnerHTML={{
                    __html: katex.renderToString("x", { throwOnError: false }),
                  }}
                />
              ) : (
                OP_SPECS[op].symbol
              )}
            </span>
            <span className="nn-network-palette-label">{t.opLabels[op]}</span>
          </div>
        ))}
      </div>
    </>
  );
}

export function AutogradPalette({ onAddOp }: { onAddOp: (op: AutogradOp) => void }) {
  const t = useAutogradMessages();

  return (
    <div className="nn-network-palette ag-palette" data-testid="autograd-palette">
      <PaletteGroup title={t.argBlocks} ops={ARG_OPS} onAddOp={onAddOp} />
      <PaletteGroup title={t.fnBlocks} ops={FN_OPS} onAddOp={onAddOp} />
      <p className="nn-network-palette-hint">{t.paletteHint}</p>
    </div>
  );
}
