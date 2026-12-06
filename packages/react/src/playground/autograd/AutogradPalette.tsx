import { AUTOGRAD_PALETTE_OPS, OP_SPECS, type AutogradOp } from "@ml-vis/core/autograd";
import { AUTOGRAD_DRAG_TYPE } from "./adapter";
import { useAutogradMessages } from "./messages";

function onDragStart(event: React.DragEvent, op: AutogradOp) {
  event.dataTransfer.setData(AUTOGRAD_DRAG_TYPE, op);
  event.dataTransfer.setData("text/plain", op);
  event.dataTransfer.effectAllowed = "move";
}

export function AutogradPalette({ onAddOp }: { onAddOp: (op: AutogradOp) => void }) {
  const t = useAutogradMessages();

  return (
    <div className="nn-network-palette ag-palette" data-testid="autograd-palette">
      <div className="nn-network-palette-title">{t.blocks}</div>
      <div className="nn-network-palette-items ag-palette-items">
        {AUTOGRAD_PALETTE_OPS.map((op) => (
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
            <span className="nn-network-palette-icon ag-palette-icon">
              {op === "input" ? (
                <svg className="ag-palette-variable-icon" viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M5.5 4.5C8 8.5 12.5 15.5 18.5 20M18.5 4C15 8.5 10 14.5 5 19.5" />
                </svg>
              ) : (
                OP_SPECS[op].symbol
              )}
            </span>
            <span className="nn-network-palette-label">{t.opLabels[op]}</span>
          </div>
        ))}
      </div>
      <p className="nn-network-palette-hint">{t.paletteHint}</p>
    </div>
  );
}
