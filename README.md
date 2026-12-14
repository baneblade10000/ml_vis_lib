# ML Visualizations

Interactive demos for exploring machine learning concepts. Canvas 2D renderer with automatic downsampling for large datasets.

## Stack

- **pnpm** + **Turborepo** monorepo
- **TypeScript** strict mode
- **@ml-vis/core** — framework-agnostic Canvas renderer
- **@ml-vis/react** — thin React wrappers + Storybook
- **@ml-vis/playground** — demo app
- Static files only: published to **`gh-pages`** (GitHub Pages queue is unreliable for this repo) or served by **Caddy** from a server

## Quick start (local)

```bash
pnpm install
pnpm build
pnpm dev
```

- Playground: http://localhost:5173
- Storybook: `pnpm storybook` → http://localhost:6006

## Deployment

The playground is a static site: `pnpm build` writes it to
`packages/playground/dist`. There is nothing to keep running except a web server
that reads that folder.

### Push to `master` (public copy)

`.github/workflows/pages.yml` builds `dist` (`BASE_PATH=./`) and force-publishes
it to the `gh-pages` branch as a `deploy: <sha>` commit.

raw.githack caches the **branch** URL aggressively, so after a deploy open the
**commit-pinned** URL (tip of `gh-pages`, from the Actions “deploy: &lt;sha&gt;” commit):

https://raw.githack.com/baneblade10000/ml_vis_lib/8e9d9fc/index.html

(Branch URL may stay stale for hours: `…/gh-pages/index.html`.)

Workflow: https://github.com/baneblade10000/ml_vis_lib/actions/workflows/pages.yml

### Own server (Caddy)

Any static host works; the reference setup is Caddy running as a user service,
no root required. Configs are in `deploy/`: `Caddyfile` (port 8080, `/health`,
`/assets/*`, SPA fallback to `index.html`) and `ml-vis.service`.

One-time setup on the server (needs `git`, Node.js ≥ 20 and pnpm 9):

```bash
git clone <repo-url> ~/ml_vis_lib
mkdir -p ~/.config/ml-vis ~/.config/systemd/user
cp ~/ml_vis_lib/deploy/Caddyfile ~/.config/ml-vis/
cp ~/ml_vis_lib/deploy/ml-vis.service ~/.config/systemd/user/
# keep the service running after logout
sudo loginctl enable-linger $USER
systemctl --user daemon-reload
systemctl --user enable --now ml-vis
curl http://localhost:8080/health     # ok
```

Update after new commits — Caddy reads the files from disk on every request,
so a new build is live without a restart:

```bash
cd ~/ml_vis_lib
git pull
pnpm install --frozen-lockfile
pnpm build
```

The site is served from the domain root (`base: /`). On a sub-path, build with
`BASE_PATH=./` as the workflow does. Restart the service only after editing the
Caddyfile:

```bash
systemctl --user restart ml-vis
```

## Packages

| Package | Description |
|---------|-------------|
| `@ml-vis/core` | ScatterPlot, section layout/registry/store, data utils |
| `@ml-vis/react` | `<ScatterPlotChart />`, `<Section>`, `<SectionLayout>`, `<SectionNav>` |
| `@ml-vis/playground` | Interactive demo |

## Development

```bash
pnpm test          # vitest in core
pnpm lint          # typecheck all packages
pnpm build         # build all packages
```

## License

MIT
