<script setup lang="ts">
// The studio viewport of the README banner (benchmarks/render_readme_assets.py,
// _spacetime_splat_artwork): three cascading 16:10 frames, t - 1 (coarse LR), the output
// instant t + τ (fine HR grid, Perception viewfinder) and t + 1 (coarse LR), joined by straight
// motion rays, with 4×4 Bayer Shade splat footprints on the HR grid. Same coordinates as the
// banner, so the viewBox crops its right half.

// Back-left (t - 1), hero (τ) and front-right (t + 1) frames: x, y, width, height.
const back = { x: 656, y: 48, w: 256, h: 160 }
const hero = { x: 784, y: 96, w: 320, h: 208 }
const front = { x: 976, y: 192, w: 256, h: 160 }

// LR cells (column, row) of the five splatted samples and their footprint radii.
const streams: [number, number, number, number][] = [
  [1, 0, 26, 18],
  [4, 0, 26, 18],
  [2, 2, 34, 23],
  [0, 4, 26, 18],
  [3, 4, 26, 18],
]

const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5]
const CELL = 4

function gridLines(x: number, y: number, w: number, h: number, nx: number, ny: number): string {
  let d = ''
  for (let k = 1; k < nx; k++) d += `M${(x + (w * k) / nx).toFixed(1)} ${y}V${y + h}`
  for (let k = 1; k < ny; k++) d += `M${x} ${(y + (h * k) / ny).toFixed(1)}H${x + w}`
  return d
}

// Shade level (0..4) of every 4 px cell of the hero frame: the maximum of five anisotropic
// Gaussians aligned with the motion vector (+208, +72).
function footprints(): string[] {
  const ang = Math.atan2(72, 208)
  const ca = Math.cos(ang)
  const sa = Math.sin(ang)
  const cols = hero.w / CELL
  const rows = hero.h / CELL
  const byLevel: string[] = ['', '', '', '', '']
  for (let r = 0; r < rows; r++) {
    const py = hero.y + (r + 0.5) * CELL
    let run = 0
    let runStart = 0
    const flush = (end: number) => {
      if (run > 0) byLevel[run] += `M${hero.x + runStart * CELL} ${hero.y + r * CELL}h${(end - runStart) * CELL}v${CELL}h-${(end - runStart) * CELL}Z`
    }
    for (let c = 0; c < cols; c++) {
      const px = hero.x + (c + 0.5) * CELL
      let v = 0
      for (const [gx, gy, rx, ry] of streams) {
        const dx = px - (880 + gx * 32)
        const dy = py - (136 + gy * 32)
        const xr = (dx * ca + dy * sa) / rx
        const yr = (-dx * sa + dy * ca) / ry
        v = Math.max(v, Math.exp(-(xr * xr + yr * yr) * 2))
      }
      const level = v < 0.13 ? 0 : v > 0.72 ? 4 : v > 0.45 ? 3 : v > 0.24 ? 2 : 1
      if (level !== run) {
        flush(c)
        run = level
        runStart = c
      }
    }
    flush(cols)
  }
  return byLevel
}

const levels = footprints()

// Bayer dither cells of Shade levels 1..3 (thresholds 4, 8, 12 of 16).
const bayer = [1, 2, 3].map((lv) =>
  BAYER.flatMap((b, i) => (b < 4 * lv ? [{ x: (i % 4) * (CELL / 4), y: Math.floor(i / 4) * (CELL / 4) }] : [])),
)

const rays = streams.map(([gx, gy]) => {
  const x0 = back.x + gx * 32 + 16
  const y0 = back.y + gy * 32 + 16
  return { x0, y0, xm: x0 + 208, ym: y0 + 72, x2: x0 + 416, y2: y0 + 144 }
})

const arm = 22
const brackets =
  `M${hero.x} ${hero.y + arm}V${hero.y}H${hero.x + arm}` +
  `M${hero.x + hero.w - arm} ${hero.y}H${hero.x + hero.w}V${hero.y + arm}` +
  `M${hero.x} ${hero.y + hero.h - arm}V${hero.y + hero.h}H${hero.x + arm}` +
  `M${hero.x + hero.w - arm} ${hero.y + hero.h}H${hero.x + hero.w}V${hero.y + hero.h - arm}`
</script>

<template>
  <svg class="splat-art" viewBox="616 0 664 400" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
    <defs>
      <pattern id="lxa-dots" width="16" height="16" patternUnits="userSpaceOnUse">
        <rect class="dot" x="7" y="7" width="1.5" height="1.5" />
      </pattern>
      <radialGradient id="lxa-fade" cx="948" cy="200" r="340" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stop-color="#fff" stop-opacity="1" />
        <stop offset="70%" stop-color="#fff" stop-opacity=".6" />
        <stop offset="100%" stop-color="#fff" stop-opacity=".15" />
      </radialGradient>
      <mask id="lxa-mask"><rect x="616" y="0" width="664" height="400" fill="url(#lxa-fade)" /></mask>
      <linearGradient id="lxa-in" x1="670" y1="0" x2="1010" y2="0" gradientUnits="userSpaceOnUse">
        <stop class="accent-stop" offset="0" stop-opacity=".34" />
        <stop class="accent-stop" offset="1" stop-opacity=".95" />
      </linearGradient>
      <linearGradient id="lxa-out" x1="880" y1="0" x2="1220" y2="0" gradientUnits="userSpaceOnUse">
        <stop class="fg-stop" offset="0" stop-opacity=".46" />
        <stop class="fg-stop" offset="1" stop-opacity=".18" />
      </linearGradient>
      <pattern v-for="(cells, i) in bayer" :id="`lxa-shade${i + 1}`" :key="i" :width="CELL" :height="CELL" patternUnits="userSpaceOnUse">
        <rect v-for="(c, j) in cells" :key="j" class="accent" :x="c.x" :y="c.y" :width="CELL / 4" :height="CELL / 4" />
      </pattern>
    </defs>

    <rect class="stage" x="616" y="0" width="664" height="400" />
    <rect x="616" y="0" width="664" height="400" fill="url(#lxa-dots)" mask="url(#lxa-mask)" />

    <!-- t - 1: coarse LR frame with the source cells of the five samples -->
    <rect class="outer" :x="back.x" :y="back.y" :width="back.w" :height="back.h" />
    <path class="grid" :d="gridLines(back.x, back.y, back.w, back.h, 8, 5)" />
    <rect class="frame" :x="back.x" :y="back.y" :width="back.w" :height="back.h" />
    <rect v-for="([gx, gy], i) in streams" :key="`b${i}`" class="src" :x="back.x + gx * 32 + 1" :y="back.y + gy * 32 + 1" width="30" height="30" />

    <!-- t + 1: coarse LR frame with the cells the samples move to -->
    <rect class="outer" :x="front.x" :y="front.y" :width="front.w" :height="front.h" />
    <path class="grid" :d="gridLines(front.x, front.y, front.w, front.h, 8, 5)" />
    <rect class="frame" :x="front.x" :y="front.y" :width="front.w" :height="front.h" />
    <rect v-for="([gx, gy], i) in streams" :key="`f${i}`" class="dst" :x="front.x + (gx + 3) * 32 + 1" :y="front.y + gy * 32 + 1" width="30" height="30" />

    <!-- t + τ: fine HR frame, raised, with the Perception viewfinder -->
    <rect class="shadow" :x="hero.x + 6" :y="hero.y + 6" :width="hero.w" :height="hero.h" />
    <rect class="hero" :x="hero.x" :y="hero.y" :width="hero.w" :height="hero.h" />
    <path class="grid grid--fine" :d="gridLines(hero.x, hero.y, hero.w, hero.h, 20, 13)" />
    <rect class="frame frame--hero" :x="hero.x" :y="hero.y" :width="hero.w" :height="hero.h" />
    <path class="brackets" :d="brackets" />

    <!-- motion rays: t - 1 to t + τ in the accent, t + τ to t + 1 in ink -->
    <template v-for="(r, i) in rays" :key="`r${i}`">
      <path :d="`M${r.x0} ${r.y0}L${r.xm} ${r.ym}`" stroke="url(#lxa-in)" stroke-width="1.3" />
      <path :d="`M${r.xm} ${r.ym}L${r.x2} ${r.y2}`" stroke="url(#lxa-out)" stroke-width="1.2" />
      <rect class="accent crisp" :x="r.x0 - 2" :y="r.y0 - 2" width="4" height="4" />
      <rect class="end crisp" :x="r.x2 - 2" :y="r.y2 - 2" width="4" height="4" />
    </template>

    <!-- splat footprints on the HR grid -->
    <path v-for="lv in [1, 2, 3]" :key="`s${lv}`" class="crisp" :d="levels[lv]" :fill="`url(#lxa-shade${lv})`" />
    <path class="accent crisp" :d="levels[4]" />
  </svg>
</template>

<style scoped>
.splat-art {
  --a-fg: #000000;
  --a-accent: #de1d02;
  --a-stage: #f1f3f6;
  --a-dot: #000000;
  --a-dot-op: 0.13;
  --a-outer: #e9ecf1;
  --a-hero: #ffffff;
  --a-shadow: #f7f8fa;
  --a-shadow-op: 0.55;
  --a-src-op: 0.14;
  --a-dst-op: 0.08;
  display: block;
  width: 100%;
  height: 100%;
}

.dark .splat-art {
  --a-fg: #f7f8fa;
  --a-accent: #fe2e14;
  --a-stage: #080808;
  --a-dot: #ffffff;
  --a-dot-op: 0.16;
  --a-outer: #050505;
  --a-hero: #0e0e0e;
  --a-shadow: #000000;
  --a-shadow-op: 0.78;
  --a-src-op: 0.2;
  --a-dst-op: 0.09;
}

.stage { fill: var(--a-stage); }
.dot { fill: var(--a-dot); fill-opacity: var(--a-dot-op); }
.accent { fill: var(--a-accent); }
.accent-stop { stop-color: var(--a-accent); }
.fg-stop { stop-color: var(--a-fg); }
.crisp { shape-rendering: crispEdges; }
.outer { fill: var(--a-outer); fill-opacity: 0.86; }
.hero { fill: var(--a-hero); fill-opacity: 0.96; }
.shadow { fill: var(--a-shadow); fill-opacity: var(--a-shadow-op); stroke: var(--a-fg); stroke-opacity: 0.1; }
.grid { fill: none; stroke: var(--a-fg); stroke-opacity: 0.1; stroke-width: 1; }
.grid--fine { stroke-opacity: 0.085; }
.frame { fill: none; stroke: var(--a-fg); stroke-opacity: 0.24; stroke-width: 1; }
.frame--hero { stroke-opacity: 0.44; stroke-width: 1.3; }
.src { fill: var(--a-accent); fill-opacity: var(--a-src-op); }
.dst { fill: var(--a-fg); fill-opacity: var(--a-dst-op); }
.end { fill: var(--a-fg); fill-opacity: 0.55; }
.brackets { fill: none; stroke: var(--a-accent); stroke-width: 2.5; stroke-linecap: square; shape-rendering: crispEdges; }
</style>
