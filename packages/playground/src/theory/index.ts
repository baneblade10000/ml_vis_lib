import type { PlaygroundMessages } from "../i18n";

export type TheoryId = "dlbook-ch4-numerical";

/** A theory block: a PDF document attached to a subtopic of the knowledge tree. */
export interface TheoryBlock {
  id: TheoryId;
  path: string;
  titleKey: keyof PlaygroundMessages;
  descriptionKey: keyof PlaygroundMessages;
  /** Path under public/, relative to the app base. */
  file: string;
  /** Page count, shown on the card. */
  pages: number;
}

export const theoryBlocks: TheoryBlock[] = [
  {
    id: "dlbook-ch4-numerical",
    path: "/theory/dlbook-ch4-numerical",
    titleKey: "theoryDlbookCh4Title",
    descriptionKey: "theoryDlbookCh4Description",
    file: "theory/nc.pdf",
    pages: 11,
  },
];

export function getTheoryById(id: string): TheoryBlock | undefined {
  return theoryBlocks.find((block) => block.id === id);
}
