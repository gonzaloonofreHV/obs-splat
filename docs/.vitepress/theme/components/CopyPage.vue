<script setup lang="ts">
import { ref } from 'vue'
import { useData } from 'vitepress'
import { siteOrigin, type DocsBuild } from '../../versions'
import { glyphs } from '../data/glyphs'
import { pageMarkdown } from '../markdown'

// Page sources, one lazily loaded chunk per page.
const sources = import.meta.glob<string>('../../../source/**/*.md', { query: '?raw', import: 'default' })

const { page, site, theme } = useData()
const state = ref<'idle' | 'done' | 'failed'>('idle')
let reset: ReturnType<typeof setTimeout> | undefined

async function markdown(): Promise<string> {
  const path = page.value.relativePath
  const source = await sources[`../../../source/${path}`]()
  const root = siteOrigin + site.value.base
  const images = new Map([...document.querySelectorAll<HTMLImageElement>('.vp-doc img')].map((img) => [img.alt, siteOrigin + new URL(img.src).pathname]))
  const build = theme.value.build as DocsBuild
  return pageMarkdown(source, {
    url: root + path.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, ''),
    site: (link) => root + link.slice(1),
    image: (alt) => images.get(alt),
    label: `ObsSplat ${build.id === 'dev' ? 'main branch' : `v${build.release}`} documentation`,
  })
}

// Without a secure context (plain HTTP on a LAN address) there is no Clipboard API.
function legacyCopy(text: string): boolean {
  const area = document.createElement('textarea')
  area.value = text
  area.style.cssText = 'position:fixed;top:0;left:0;opacity:0'
  document.body.appendChild(area)
  area.select()
  const ok = document.execCommand('copy')
  area.remove()
  return ok
}

async function copy() {
  const text = markdown()
  let ok = true
  try {
    // Handing the pending text to ClipboardItem keeps the write inside the click for
    // browsers that refuse clipboard access after an await (Safari).
    if (navigator.clipboard && typeof ClipboardItem !== 'undefined')
      await navigator.clipboard.write([new ClipboardItem({ 'text/plain': text.then((t) => new Blob([t], { type: 'text/plain' })) })])
    else if (navigator.clipboard) await navigator.clipboard.writeText(await text)
    else ok = legacyCopy(await text)
  } catch {
    ok = await text.then(legacyCopy, () => false)
  }
  state.value = ok ? 'done' : 'failed'
  clearTimeout(reset)
  reset = setTimeout(() => (state.value = 'idle'), 2000)
}
</script>

<template>
  <button v-if="!page.isNotFound" class="lx-copy" type="button" title="Copy this page as Markdown" @click="copy">
    <svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path :d="state === 'done' ? glyphs.tick : glyphs.copy" /></svg>
    <span aria-live="polite">{{ state === 'done' ? 'Copied' : state === 'failed' ? 'Copy failed' : 'Copy page' }}</span>
  </button>
</template>

<style scoped>
.lx-copy {
  display: flex;
  flex: none;
  align-items: center;
  gap: 6px;
  height: 28px;
  margin-left: auto;
  padding: 0 10px;
  border: 1px solid var(--vp-c-border);
  border-radius: var(--lx-radius);
  font-size: 13px;
  font-weight: 500;
  color: var(--vp-c-text-2);
  transition:
    color 0.2s,
    background-color 0.2s;
}

.lx-copy:hover {
  color: var(--vp-c-text-1);
  background-color: var(--vp-c-bg-soft);
}

.lx-copy svg {
  fill: none;
  stroke: currentColor;
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}
</style>
