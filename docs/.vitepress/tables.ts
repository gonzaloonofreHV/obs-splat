import type { MarkdownRenderer } from 'vitepress'

// Wrap every Markdown table in a scroll container and classify it, so the theme can
// style reference tables (a few text columns) and data tables (many or numeric
// columns) differently:
//   lx-table--data   four or more columns, or at least one right-aligned column
export function tableWrapper(md: MarkdownRenderer): void {
  const open = md.renderer.rules.table_open ?? ((tokens, idx, options, _env, self) => self.renderToken(tokens, idx, options))
  const close = md.renderer.rules.table_close ?? ((tokens, idx, options, _env, self) => self.renderToken(tokens, idx, options))

  md.renderer.rules.table_open = (tokens, idx, options, env, self) => {
    let columns = 0
    let numeric = false
    for (let i = idx + 1; i < tokens.length && tokens[i].type !== 'thead_close'; i++) {
      if (tokens[i].type !== 'th_open') continue
      columns++
      if (/text-align:\s*right/.test(tokens[i].attrGet('style') ?? '')) numeric = true
    }
    const kind = columns >= 4 || numeric ? ' lx-table--data' : ''
    return `<div class="lx-table${kind}"><div class="lx-table__scroll">` + open(tokens, idx, options, env, self)
  }

  md.renderer.rules.table_close = (tokens, idx, options, env, self) =>
    close(tokens, idx, options, env, self) + '</div></div>'
}
