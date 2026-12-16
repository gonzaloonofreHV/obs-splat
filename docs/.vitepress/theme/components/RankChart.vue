<script setup lang="ts">
import { computed } from 'vue'
import { rankings, type RankId, type RankSpec } from '../data/benchmarks'

const props = defineProps<{ id: RankId }>()
const spec = computed<RankSpec>(() => rankings[props.id])
const max = computed(() => Math.max(...spec.value.rows.map((r) => r.value)))
const fmt = (v: number) => new Intl.NumberFormat('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(v)
</script>

<template>
  <figure class="lx-rank">
    <figcaption>
      <p class="lx-rank__title">{{ spec.title }}</p>
      <p v-if="spec.note" class="lx-rank__note">{{ spec.note }}</p>
    </figcaption>
    <ol>
      <li v-for="row in spec.rows" :key="row.label">
        <span class="label">{{ row.label }}<small v-if="row.detail">{{ row.detail }}</small></span>
        <span class="track"><i :class="`tone-${row.tone}`" :style="{ width: (row.value / max) * 100 + '%' }" /></span>
        <span class="value">{{ fmt(row.value) }}{{ spec.unit }}</span>
      </li>
    </ol>
  </figure>
</template>

<style scoped>
.lx-rank {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: var(--lx-radius);
}

.lx-rank__title {
  margin: 0;
  font-size: 14px;
  line-height: 20px;
  font-weight: 600;
  color: var(--vp-c-text-1);
}

.lx-rank__note {
  margin: 0;
  font-size: 13px;
  line-height: 20px;
  color: var(--vp-c-text-2);
}

ol {
  display: grid;
  grid-template-columns: minmax(160px, max-content) minmax(80px, 1fr) max-content;
  gap: 10px 16px;
  align-items: center;
  margin: 16px 0 0;
  padding: 0;
  list-style: none;
}

li {
  display: contents;
}

.label {
  font-size: 13px;
  line-height: 18px;
  color: var(--vp-c-text-1);
}

.label small {
  display: block;
  font-size: 12px;
  color: var(--vp-c-text-2);
}

.track {
  height: 12px;
  border-radius: 2px;
  background: var(--vp-c-bg-soft);
}

.track i {
  display: block;
  height: 100%;
  border-radius: 2px;
  background: var(--tone);
}

.value {
  font-size: 13px;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
  text-align: right;
  color: var(--vp-c-text-1);
}

.tone-blue { --tone: var(--lx-blue-1); }
.tone-orange { --tone: var(--lx-orange-1); }
.tone-red { --tone: var(--lx-red-1); }
</style>
