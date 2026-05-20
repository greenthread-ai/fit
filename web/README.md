# fit · web

The React UI for the `fit` vLLM deployment planner. Two-pane interactive form:
configure model + workload + GPU inventory on the left, see ranked deployment
configurations on the right. Auto-replans on edit (350ms debounce).

## Stack

- React 19 + TypeScript + Vite
- Tailwind CSS + shadcn/ui primitives (Radix under the hood)
- `sonner` for toasts, `lucide-react` for icons
- Path alias `@/` → `src/`

## Visual language

This UI mirrors the GreenThread `ai-console` console so a user moving between
products perceives one suite. When extending the UI:

- **Tokens** live in `src/index.css` (HSL custom properties) and are wired into
  Tailwind via `tailwind.config.js`. The palette matches `ai-console` (warm
  cream light theme, warm dark theme) with one fit-specific accent —
  `--brand-green` (`hsl(141 100% 31%)`, GreenThread green) — reserved for
  positive-verdict signals. Don't sprinkle it elsewhere.
- **Primitives** in `src/components/ui/` follow the shadcn/ui patterns from
  `ai-console`. Lift new primitives from there rather than reinventing.
- **Page shell** is `src/components/app-shell.tsx`. Logo + title bar on top,
  scrollable two-pane below.
- **Forms** use `<Field label … hint …>` (`src/components/field.tsx`) so jargon
  always has an info-tooltip beside it.
- **Verdicts** flow through `verdictMeta()` in `src/lib/verdict.ts`. To add a
  new verdict, extend the map there — don't reach for `replace(/_/g, ' ')`.

## Run

```bash
npm install
npm run dev      # http://localhost:5173, proxies /api → :8080
npm run build    # writes into ../internal/webui/dist for the Go embed
```
