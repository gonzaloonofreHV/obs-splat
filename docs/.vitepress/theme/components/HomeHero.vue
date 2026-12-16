<script setup lang="ts">
import { withBase } from 'vitepress'
</script>

<template>
  <section class="lx-hero">
    <div class="lx-hero__layout">
      <div class="lx-hero__text">
        <div class="lx-hero__label"><span aria-hidden="true">░▒▓█</span> Perception</div>
        <slot />
        <div class="lx-hero__actions">
          <a class="lx-btn lx-btn--primary" :href="withBase('/quick-start-guide')">Quick Start</a>
          <a class="lx-btn" :href="withBase('/performance/protocol-results')">Results</a>
        </div>
      </div>
      <div class="lx-hero__art" aria-hidden="true"></div>
    </div>
  </section>
</template>

<style scoped>
.lx-hero {
  --ink: #101113;
  --blue: #254add;
  --paper: #fff;
  --rule: #dce0e7;
  container-type: inline-size;
  margin-bottom: 40px;
  background: var(--paper);
  border: 1px solid var(--rule);
  border-radius: 12px;
  overflow: hidden;
}

.dark .lx-hero {
  --ink: #f7f8fa;
  --blue: #90afff;
  --paper: #0b0c0f;
  --rule: #303540;
}

.lx-hero__layout {
  display: grid;
  grid-template-columns: 47% 53%;
  align-items: center;
}

.lx-hero__text {
  padding: 5cqw 0 5cqw 5cqw;
}

.lx-hero__label {
  display: flex;
  align-items: center;
  gap: 10px;
  font: 500 13px/1.4 var(--vp-font-family-mono);
  color: var(--blue);
}

.lx-hero__label span {
  letter-spacing: 2px;
}

.lx-hero__text :slotted(h1) {
  margin: 20px 0 0;
  padding: 0;
  border: 0;
  color: var(--ink);
  font: 520 clamp(30px, 5.35cqw, 58px)/1.04 var(--vp-font-family-base);
  letter-spacing: -0.055em;
  overflow-wrap: normal;
}

.lx-hero :deep(.header-anchor) {
  display: none;
}

.lx-hero__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 26px;
}

.lx-btn {
  display: inline-flex;
  align-items: center;
  height: 38px;
  padding: 0 16px;
  border: 1px solid var(--rule);
  border-radius: 8px;
  color: var(--ink);
  font-size: 14px;
  font-weight: 500;
  text-decoration: none;
}

.lx-btn--primary {
  color: var(--paper);
  background: var(--ink);
  border-color: var(--ink);
}

.lx-btn:is(:hover, :focus-visible) {
  background: var(--blue);
  border-color: var(--blue);
  color: var(--paper);
}

.lx-hero__art {
  aspect-ratio: 680 / 420;
  background: url('../../../_static/brand/frames-light.svg') center / contain no-repeat;
}

.dark .lx-hero__art {
  background-image: url('../../../_static/brand/frames-dark.svg');
}

@container (max-width: 580px) {
  .lx-hero__layout {
    grid-template-columns: 100%;
  }

  .lx-hero__text {
    padding: 24px 7cqw 10px;
  }

  .lx-hero__text :slotted(h1) {
    font-size: clamp(26px, 9cqw, 42px);
    margin-top: 16px;
  }

  .lx-hero__actions {
    margin-top: 20px;
  }

  .lx-hero__art {
    width: min(100%, 380px);
    justify-self: center;
  }
}
</style>
