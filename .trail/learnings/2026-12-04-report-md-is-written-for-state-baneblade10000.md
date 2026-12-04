---
title: "Report.md is written for state experts: formal register, fixed structure, repo-sourced numbers"
author: Baneblade10000
date: 2026-12-04
branch: master
id: l-a4ad3f9c
scope: repo
status: active
src: agent
touches:
  - public-url.txt
  - packages/playground/src/catalog/tree.ts
---

## Decided
report.md (repo root, gitignored) is an official report for state experts (госэкспертиза), so it keeps a научно-технический register: sections Введение (цель + задачи) → Состав и функциональность → Программная реализация → Апробация → Заключение. No colloquialisms, no unglossed anglicisms, no marketing claims, no dev-speak (монорепозиторий/крейты reformulated as состав комплекса); tool names in Russian with English in parens; abbreviations (ML, MLP, CNN, WNN) expanded at first use. Quantitative claims quote only repo-verified numbers: 8 sections / 30 subsections / 8 viz attached to 6 subsections / 7 progression edges; ≈41k LOC (30.1k TS, 6.1k standalone JS, 5.0k Rust); 12 TS test suites + 14 Rust unit tests; MIT; Docker image available.

## Tried and ruled out
Pinning the demo URL into the report: the tunnel address in public-url.txt is ephemeral, so a ____ placeholder is left instead.

## Watch out
Facts only the user knows stay as ____ placeholders (deploy URL, апробация) — must be filled before submission. Figure spots are numbered «Рисунок N — …» with the 🖼 marker kept so the user can find where to paste screenshots.

In the code: report.md; counts sourced from packages/playground/src/catalog/tree.ts, crates/, packages/ (wc -l).
