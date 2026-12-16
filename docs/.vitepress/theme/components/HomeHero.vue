<script setup lang="ts">
import { withBase } from 'vitepress'
import SplatArt from './SplatArt.vue'
</script>

<template>
  <section class="lx-hero">
    <div class="lx-hero__text">
      <slot />
      <div class="lx-hero__actions">
        <a class="lx-btn lx-btn--primary" :href="withBase('/quick-start-guide')">Quick Start</a>
        <a class="lx-btn" :href="withBase('/performance/protocol-results')">Results</a>
      </div>
    </div>
    <div class="lx-hero__art" aria-hidden="true">
      <SplatArt />
    </div>
  </section>
</template>

<style scoped>
/* The split stage of the README banner: typography on the page background on the left, the
   splat art in a raised, dotted studio viewport on the right. */
.lx-hero {
  container-type: inline-size;
  position: relative;
  display: grid;
  grid-template-columns: minmax(0, 0.92fr) minmax(0, 1.08fr);
  min-height: 300px;
  margin: 0 0 40px;
  border: 1px solid var(--vp-c-divider);
  border-radius: var(--lx-radius);
  overflow: hidden;
  background-color: var(--vp-c-bg);
}

.lx-hero :deep(.header-anchor) {
  display: none;
}

.lx-hero__art {
  position: relative;
  display: flex;
  align-items: center;
  border-left: 1px solid var(--vp-c-divider);
  /* The viewport colour behind the letterboxed SVG, as in the banner. */
  background: #f1f3f6;
}

.dark .lx-hero__art {
  background: #080808;
}

.lx-hero__text {
  position: relative;
  z-index: 1;
  display: flex;
  flex-direction: column;
  justify-content: center;
  padding: 32px;
}

.lx-hero__text :slotted(h1) {
  margin: 0;
  padding: 0;
  border: 0;
  font-size: 40px;
  line-height: 1.05;
  font-weight: 560;
  letter-spacing: -0.04em;
  overflow-wrap: normal;
}

.lx-hero__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 28px;
}

.lx-btn {
  display: inline-flex;
  align-items: center;
  height: 36px;
  padding: 0 16px;
  border: 1px solid var(--vp-c-border);
  border-radius: var(--lx-radius);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  font-size: 14px;
  font-weight: 500;
  text-decoration: none;
  transition: background-color 0.2s, border-color 0.2s;
}

.lx-btn:hover {
  border-color: var(--vp-c-text-3);
  color: var(--vp-c-text-1);
}

.lx-btn--primary {
  border-color: transparent;
  background: var(--vp-button-brand-bg);
  color: var(--vp-button-brand-text);
}

.lx-btn--primary:hover {
  border-color: transparent;
  background: var(--vp-button-brand-hover-bg);
  color: var(--vp-button-brand-hover-text);
}

/* Narrow heroes stack the art under the text. */
@container (max-width: 640px) {
  .lx-hero {
    grid-template-columns: minmax(0, 1fr);
    min-height: 0;
  }

  .lx-hero__art {
    aspect-ratio: 664 / 400;
    border-left: 0;
    border-top: 1px solid var(--vp-c-divider);
  }
}

@container (max-width: 520px) {
  .lx-hero__text :slotted(h1) {
    font-size: 32px;
  }
}
</style>
