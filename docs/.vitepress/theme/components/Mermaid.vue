<script setup lang="ts">
import { onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'

const props = defineProps<{ code: string }>()
const { isDark } = useData()
const svg = ref('')
let renders = 0

const palette = {
  light: {
    background: '#ffffff',
    primaryColor: '#f4f4f5',
    primaryTextColor: '#0f0f0e',
    primaryBorderColor: '#45453f',
    lineColor: '#8a8a87',
    textColor: '#0f0f0e',
    edgeLabelBackground: '#ffffff',
  },
  dark: {
    background: '#000000',
    primaryColor: '#111110',
    primaryTextColor: '#f6f5f3',
    primaryBorderColor: '#c9c8c4',
    lineColor: '#6b6b68',
    textColor: '#f6f5f3',
    edgeLabelBackground: '#000000',
  },
}

async function render(): Promise<void> {
  // Labels are measured at render time, so wait for Geist to be available.
  await document.fonts.ready
  const { default: mermaid } = await import('mermaid')
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'strict',
    theme: 'base',
    fontFamily: 'Geist Variable, ui-sans-serif, system-ui, sans-serif',
    themeVariables: { ...(isDark.value ? palette.dark : palette.light), fontSize: '14px' },
    flowchart: { curve: 'basis', padding: 12 },
  })
  const id = `lx-mermaid-${Math.random().toString(36).slice(2)}-${renders++}`
  svg.value = (await mermaid.render(id, decodeURIComponent(props.code))).svg
}

onMounted(render)
watch(isDark, render)
</script>

<template>
  <div class="lx-mermaid" v-html="svg" />
</template>

<style scoped>
.lx-mermaid {
  display: flex;
  justify-content: center;
  margin: 16px 0;
  padding: 24px 16px;
  min-height: 120px;
  border: 1px solid var(--vp-c-divider);
  border-radius: var(--lx-radius);
  overflow-x: auto;
}

.lx-mermaid :deep(svg) {
  max-width: 100%;
  height: auto;
}

/* Keep .vp-doc typography out of the measured HTML labels. */
.lx-mermaid :deep(p) {
  margin: 0;
  line-height: 1.5;
}
</style>
