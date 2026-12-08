---
title: "Hierarchy playground: taxonomies are real classifications with real ranks and unambiguous species; made-up classes like «Звери» and «Птицы» are out"
author: Vitali
date: 2026-12-08
branch: master
id: l-db2294c0
scope: repo
status: active
src: agent
touches:
  - packages/playground/public/hierarchy/data.js
  - packages/playground/public/hierarchy.html
  - packages/playground/public/hierarchy/main.js#drawSphereLabels
---

## Decided
- On 2026-12-08 Vitali rejected the first taxonomy set («какие нахух "звери" и "птицы" … ты хоть нормальную таксономию сделай, за которую мне стыдно не будет»): the page must show classifications a lecturer can put on a slide. `TAXONOMIES` in `public/hierarchy/data.js` holds four real ones, index 0 is the default: Млекопитающие (класс → 3 отряда → 7 семейств → 20 видов), Позвоночные (5 классов → 13 отрядов → 26 видов), Музыкальные инструменты (по источнику звука: струнные, духовые, ударные → две подгруппы → 18 инструментов), Города (части света → страны → 24 города; Америка поделена на Северную и Южную, поэтому её города на уровень глубже).
- My choice, not stated by Vitali: every leaf is an unambiguous species, not a genus or a collective name — волк, лисица, песец; шимпанзе, бонобо, человек; зубр, сайгак, овцебык; кряква, гусь серый; гавиал, кайман очковый; сёмга, кумжа. Макак, павиан, шакал, верблюд, утка, лягушка are gone.
- Sizes stay where the page was checked: 18–26 leaves, 2–3 children per internal node, three levels (four for Города).

## Tried and ruled out
- A made-up tree with «Звери», «Птицы», «Транспорт», «Растения» as sibling top classes: zoologically wrong (birds are animals too) and embarrassing in front of students — Vitali's words.
- Short but sloppy species names (горилла, орангутан, макак, косула): each is a genus or a group of species. Replaced by species with short unambiguous names, even when less iconic (бонобо, песец, квакша).

## Watch out
- A tree with leaves at different depths (Города) broke two depth-based conditions in `drawSphereLabels` (`main.js`): in flat mode the leaves at depth < `hier.depth` got no labels, and the deepest leaves were ranked below leaves higher up. Both now test `node.children.length === 0`: `rank: leaf ? 99 : d`.
- Sphere labels yield by level: every top class and 72–100 % of second-level nodes get one, but only 56–60 % of leaves. On the plane every node of Млекопитающие and Города fits.
- «Человек» is a leaf under Гоминиды on purpose: Homo sapiens is a hominid species. Ask if Vitali finds it flippant.
- Body text that names classes must follow the default tree: the «Идея» card in `hierarchy.html` names волк, бонобо, тигр, леопард.
