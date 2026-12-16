<script setup lang="ts">
import { computed } from 'vue'
import { withBase } from 'vitepress'
import { sections } from '../../sections'
import { glyphs } from '../data/glyphs'

// Cards for the sub-pages of a parent page, read from the same tree as the sidebar.
const props = defineProps<{ parent: string }>()
const pages = computed(() => sections.flatMap((s) => s.items).find((p) => p.link === props.parent)?.items ?? [])
</script>

<template>
  <ul class="lx-pages">
    <li v-for="page in pages" :key="page.link">
      <a :href="withBase(page.link)">
        <span class="head">
          <svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true"><path :d="glyphs[page.glyph]" /></svg>
          <b>{{ page.text }}</b>
        </span>
        <span class="summary">{{ page.summary }}</span>
      </a>
    </li>
  </ul>
</template>

<style scoped>
.lx-pages {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
  gap: 16px;
  margin: 24px 0 32px;
  padding: 0;
  list-style: none;
}

.lx-pages li {
  margin: 0;
}

.lx-pages a {
  display: block;
  height: 100%;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: var(--lx-radius);
  color: inherit;
  text-decoration: none;
  transition: border-color 0.2s, background-color 0.2s;
}

.lx-pages a:hover {
  border-color: var(--vp-c-text-3);
  background-color: var(--vp-c-bg-alt);
}

.head {
  display: flex;
  align-items: center;
  gap: 12px;
}

.head svg {
  flex: none;
  fill: none;
  stroke: var(--lx-accent);
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.head b {
  font-size: 15px;
  line-height: 24px;
  font-weight: 600;
  color: var(--vp-c-text-1);
}

.summary {
  display: block;
  margin-top: 8px;
  font-size: 14px;
  line-height: 22px;
  color: var(--vp-c-text-2);
}
</style>
