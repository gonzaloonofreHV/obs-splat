<script setup lang="ts">
import { glyphs, type Glyph } from '../data/glyphs'

export type ArchTone = 'ink' | 'blue' | 'green' | 'orange' | 'red' | 'violet'

export type ArchGlyph = Glyph

defineProps<{ glyph: ArchGlyph; tone: ArchTone }>()
</script>

<template>
  <svg class="arch-icon" :class="`tone-${tone}`" viewBox="0 0 40 40" width="40" height="40" aria-hidden="true">
    <rect class="badge" width="40" height="40" rx="8" />
    <g transform="translate(8 8)">
      <path class="stroke" :d="glyphs[glyph]" />
    </g>
  </svg>
</template>

<style scoped>
.arch-icon {
  display: block;
  flex: none;
}

.badge {
  fill: var(--tone);
}

.stroke {
  fill: none;
  stroke: var(--tone-fg);
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.tone-ink {
  --tone: #0f0f0e;
  --tone-fg: #ffffff;
}

.tone-blue {
  --tone: var(--lx-blue-1);
  --tone-fg: #ffffff;
}

.tone-green {
  --tone: var(--lx-green-1);
  --tone-fg: #ffffff;
}

.tone-orange {
  --tone: var(--lx-orange-1);
  --tone-fg: #ffffff;
}

.tone-red {
  --tone: var(--lx-red-1);
  --tone-fg: #ffffff;
}

.tone-violet {
  --tone: var(--lx-violet-1);
  --tone-fg: #ffffff;
}

.dark .tone-ink {
  --tone: #f6f5f3;
  --tone-fg: #0f0f0e;
}
</style>
