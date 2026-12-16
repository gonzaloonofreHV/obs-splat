import type { MarkdownRenderer } from 'vitepress'

// Render ```mermaid fences as <Mermaid>; the diagram itself is drawn client-side.
export function mermaidFence(md: MarkdownRenderer): void {
  const fallback = md.renderer.rules.fence!
  md.renderer.rules.fence = (tokens, idx, options, env, self) => {
    const token = tokens[idx]
    if (token.info.trim() === 'mermaid') {
      return `<Mermaid code="${encodeURIComponent(token.content)}" />`
    }
    return fallback(tokens, idx, options, env, self)
  }
}
