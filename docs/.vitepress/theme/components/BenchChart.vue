<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { charts, type ChartId, type ChartSpec } from '../data/benchmarks'

const props = defineProps<{ id: ChartId }>()
const spec = computed<ChartSpec>(() => charts[props.id])

// Drawn in real pixels (no viewBox scaling), so text stays the same size at any width.
const frame = ref<HTMLElement>()
const available = ref(720)
let observer: ResizeObserver | undefined
onMounted(() => {
  observer = new ResizeObserver(([entry]) => (available.value = Math.round(entry.contentRect.width)))
  observer.observe(frame.value!)
})
onBeforeUnmount(() => observer?.disconnect())

const M = { top: 12, right: 16, bottom: 40, left: 52 }
const H = 300
const minWidth = computed(() => (spec.value.type === 'bar' ? 96 * spec.value.categories.length : 300))
const W = computed(() => Math.max(available.value, minWidth.value))
const plotW = computed(() => W.value - M.left - M.right)
const plotH = H - M.top - M.bottom
const lines = computed(() => Math.max(...spec.value.categories.map((c) => c.split('\n').length)))
const height = computed(() => H + (lines.value - 1) * 14 + (spec.value.xLabel ? 18 : 0))

const values = computed(() => spec.value.series.flatMap((s) => s.values).filter((v): v is number => v != null))
const scale = computed(() => {
  const max = Math.max(...values.value, spec.value.reference?.value ?? 0)
  if (spec.value.log) {
    return { lo: 10 ** Math.floor(Math.log10(Math.min(...values.value))), hi: 10 ** Math.ceil(Math.log10(max)), step: 0 }
  }
  // Four to five gridlines on a 1 / 2 / 2.5 / 5 step.
  const raw = max / 4
  const pow = 10 ** Math.floor(Math.log10(raw))
  const m = raw / pow
  const step = (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * pow
  return { lo: 0, hi: Math.ceil(max / step) * step, step }
})
const domain = computed<[number, number]>(() => [scale.value.lo, scale.value.hi])
const ticks = computed(() => {
  const { lo, hi, step } = scale.value
  const out: number[] = []
  if (spec.value.log) for (let v = lo; v <= hi * 1.0001; v *= 10) out.push(v)
  else for (let v = lo; v <= hi + step / 2; v += step) out.push(v)
  return out
})

function y(v: number): number {
  const [lo, hi] = domain.value
  const t = spec.value.log ? (Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo)) : (v - lo) / (hi - lo)
  return M.top + plotH * (1 - t)
}
const band = computed(() => plotW.value / spec.value.categories.length)
const cx = (i: number) => M.left + band.value * (i + 0.5)

const fmt = (v: number) =>
  new Intl.NumberFormat('en-US', { maximumFractionDigits: v < 1000 ? 2 : 0 }).format(v)

// Lines: one path per series, broken where a value is missing.
const paths = computed(() =>
  spec.value.series.map((s) =>
    s.values.reduce((d, v, i) => (v == null ? d : d + `${d && s.values[i - 1] != null ? 'L' : 'M'}${cx(i).toFixed(1)} ${y(v).toFixed(1)}`), ''),
  ),
)

// Bars: groups fill 72% of each band.
const bars = computed(() => {
  const n = spec.value.series.length
  const group = band.value * 0.72
  const w = Math.min(28, group / n)
  const start = (band.value - w * n) / 2
  return { w, x: (ci: number, si: number) => M.left + band.value * ci + start + w * si }
})

const active = ref(-1)
const tipLeft = computed(() => cx(active.value))
const tipRight = computed(() => active.value >= spec.value.categories.length / 2)
</script>

<template>
  <figure class="lx-chart">
    <figcaption>
      <p class="lx-chart__title">{{ spec.title }}</p>
      <p class="lx-chart__note">
        <template v-if="spec.note">{{ spec.note }} · </template>{{ spec.unit }}<template v-if="spec.lowerIsBetter">, lower is better</template>
      </p>
    </figcaption>

    <ul class="lx-chart__legend">
      <li v-for="s in spec.series" :key="s.name"><i :class="[`tone-${s.tone}`, spec.type]" />{{ s.name }}</li>
      <li v-if="spec.reference"><i class="reference" />{{ spec.reference.label }}</li>
    </ul>

    <div ref="frame" class="lx-chart__scroll">
      <div class="lx-chart__plot" :style="{ width: W + 'px' }">
        <svg :width="W" :height="height" role="img" :aria-label="spec.title" @mouseleave="active = -1">
          <g class="grid">
            <template v-for="t in ticks" :key="t">
              <line :x1="M.left" :x2="W - M.right" :y1="y(t)" :y2="y(t)" />
              <text :x="M.left - 8" :y="y(t)" dy="0.35em" text-anchor="end">{{ fmt(t) }}</text>
            </template>
          </g>

          <rect v-if="active >= 0" class="hover" :x="M.left + band * active" :y="M.top" :width="band" :height="plotH" />

          <g v-if="spec.reference" class="reference">
            <line :x1="M.left" :x2="W - M.right" :y1="y(spec.reference.value)" :y2="y(spec.reference.value)" />
          </g>

          <template v-if="spec.type === 'line'">
            <g v-for="(s, si) in spec.series" :key="s.name" :class="`tone-${s.tone}`">
              <path class="line" :d="paths[si]" />
              <template v-for="(v, i) in s.values" :key="i">
                <circle v-if="v != null" class="dot" :cx="cx(i)" :cy="y(v)" :r="active === i ? 4 : 2.5" />
              </template>
            </g>
          </template>
          <template v-else>
            <g v-for="(s, si) in spec.series" :key="s.name" :class="`tone-${s.tone}`">
              <template v-for="(v, i) in s.values" :key="i">
                <rect v-if="v != null" class="bar" :x="bars.x(i, si)" :y="y(v)" :width="bars.w - 2" :height="M.top + plotH - y(v)" rx="2" />
              </template>
            </g>
          </template>

          <line class="axis" :x1="M.left" :x2="W - M.right" :y1="M.top + plotH" :y2="M.top + plotH" />
          <g class="labels">
            <text v-for="(c, i) in spec.categories" :key="c" :x="cx(i)" :y="M.top + plotH + 18" text-anchor="middle">
              <tspan v-for="(line, li) in c.split('\n')" :key="li" :x="cx(i)" :dy="li ? 14 : 0">{{ line }}</tspan>
            </text>
            <text v-if="spec.xLabel" class="x-label" :x="M.left + plotW / 2" :y="height - 4" text-anchor="middle">{{ spec.xLabel }}</text>
          </g>

          <rect
            v-for="(_, i) in spec.categories"
            :key="i"
            class="hit"
            :x="M.left + band * i"
            :y="M.top"
            :width="band"
            :height="plotH"
            @mouseenter="active = i"
          />
        </svg>

        <div v-if="active >= 0" class="lx-chart__tip" :class="{ right: tipRight }" :style="{ left: tipLeft + 'px', top: M.top + 'px' }">
          <p>{{ spec.categories[active].replace('\n', ' ') }}</p>
          <dl>
            <template v-for="s in spec.series" :key="s.name">
              <dt><i :class="[`tone-${s.tone}`, spec.type]" />{{ s.name }}</dt>
              <dd>{{ s.values[active] == null ? 'n/a' : fmt(s.values[active]!) + ' ' + spec.unit }}</dd>
            </template>
            <template v-if="spec.reference">
              <dt><i class="reference" />{{ spec.reference.label }}</dt>
              <dd>{{ fmt(spec.reference.value) }} {{ spec.unit }}</dd>
            </template>
          </dl>
        </div>
      </div>
    </div>
  </figure>
</template>

<style scoped>
.lx-chart {
  margin: 24px 0;
  padding: 16px 16px 8px;
  border: 1px solid var(--vp-c-divider);
  border-radius: var(--lx-radius);
}

.lx-chart__title {
  margin: 0;
  font-size: 14px;
  line-height: 20px;
  font-weight: 600;
  color: var(--vp-c-text-1);
}

.lx-chart__note {
  margin: 0;
  font-size: 13px;
  line-height: 20px;
  color: var(--vp-c-text-2);
}

.lx-chart__legend {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 16px;
  margin: 12px 0 8px;
  padding: 0;
  list-style: none;
}

.lx-chart__legend li {
  display: flex;
  align-items: center;
  gap: 6px;
  margin: 0;
  font-size: 12.5px;
  line-height: 20px;
  color: var(--vp-c-text-2);
}

/* swatches: a short line for line series, a square for bars, a dash for the reference */
i {
  display: inline-block;
  flex: none;
  width: 12px;
  height: 12px;
  border-radius: 2px;
  background: var(--tone);
}

i.line {
  height: 2px;
  border-radius: 1px;
}

i.reference {
  height: 0;
  border-top: 2px dashed var(--vp-c-text-3);
  border-radius: 0;
  background: none;
}

.lx-chart__scroll {
  overflow-x: auto;
}

.lx-chart__plot {
  position: relative;
}

svg {
  display: block;
  font-variant-numeric: tabular-nums;
}

text {
  font-size: 11.5px;
  fill: var(--vp-c-text-2);
}

.x-label {
  fill: var(--vp-c-text-3);
}

.grid line {
  stroke: var(--vp-c-divider);
}

.axis {
  stroke: var(--vp-c-border);
}

.reference line {
  stroke: var(--vp-c-text-3);
  stroke-width: 1.5;
  stroke-dasharray: 5 4;
}

.line {
  fill: none;
  stroke: var(--tone);
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.dot {
  fill: var(--tone);
  stroke: var(--vp-c-bg);
  stroke-width: 1.5;
}

.bar {
  fill: var(--tone);
}

.hover {
  fill: var(--vp-c-text-1);
  fill-opacity: 0.05;
}

.hit {
  fill: transparent;
}

.lx-chart__tip {
  position: absolute;
  z-index: 2;
  min-width: 180px;
  margin-left: 12px;
  padding: 10px 12px;
  border: 1px solid var(--vp-c-border);
  border-radius: var(--lx-radius);
  background: var(--vp-c-bg-elv);
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12);
  pointer-events: none;
}

.lx-chart__tip.right {
  margin-left: -12px;
  transform: translateX(-100%);
}

.lx-chart__tip p {
  margin: 0 0 6px;
  font-size: 12.5px;
  line-height: 18px;
  font-weight: 600;
  color: var(--vp-c-text-1);
}

.lx-chart__tip dl {
  display: grid;
  grid-template-columns: auto auto;
  gap: 2px 16px;
  margin: 0;
  font-size: 12.5px;
  line-height: 18px;
  white-space: nowrap;
}

.lx-chart__tip dt {
  display: flex;
  align-items: center;
  gap: 6px;
  color: var(--vp-c-text-2);
}

.lx-chart__tip dd {
  margin: 0;
  text-align: right;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
  color: var(--vp-c-text-1);
}

.tone-blue { --tone: var(--lx-blue-1); }
.tone-orange { --tone: var(--lx-orange-1); }
.tone-red { --tone: var(--lx-red-1); }
.tone-green { --tone: var(--lx-green-1); }
.tone-violet { --tone: #6d4bd8; }
.tone-teal { --tone: #0f8f8a; }
.tone-sky { --tone: #6f97dc; }
.tone-gray { --tone: #9a9a96; }
.tone-ink { --tone: var(--vp-c-text-1); }

.dark .tone-violet { --tone: #9a80f0; }
.dark .tone-teal { --tone: #35b8b1; }
.dark .tone-sky { --tone: #a9c4f2; }
.dark .tone-gray { --tone: #7d7d79; }
</style>
