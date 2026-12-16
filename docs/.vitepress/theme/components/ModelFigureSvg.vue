<script setup lang="ts">
import { withBase } from 'vitepress'
import { glyphs, type Glyph } from '../data/glyphs'
import data from '../data/model-figure-tracks.json'

// The model from left to right in the drawing language of ArchitectureDiagram.vue, sized for
// the doc column (740 px wide, 1:1): tone badges with monochrome glyphs and labels, 2 px arrows
// of a 40 px shaft and an 8 px head, dashed frames for the two phases. Under every step, its real
// output for the released weights on two frames of Tears of Steel (CC BY 3.0, Blender Foundation),
// rendered at t + τ = 2.5.

type Tone = 'ink' | 'blue' | 'violet' | 'orange' | 'green'

const img = (name: string) => withBase(`/figures/model/${name}.webp`)

const SLOT = 84 // one step: badge, label, image
const BADGE = 36
const IW = 76 // image 76 x 43 (7:4, as 224 x 128 LR and 896 x 512 HR)
const IH = 43
const BADGE_Y = 30
const MID = BADGE_Y + BADGE / 2
const LABEL_Y = 84
const IMG_Y = 96
const CAP_Y = 156
const FRAME_H = 176

const enc = 96 // encode frame
const ren = 376 // render frame
const FW = 3 * SLOT + 16

interface Step {
  x: number
  glyph: Glyph
  tone: Tone
  label: string
  caption: string
  image: string
  pixelated?: boolean
}

const steps: Step[] = [
  { x: 0, glyph: 'film', tone: 'ink', label: 'LR video', caption: 'frames y', image: 'lr_t', pixelated: true },
  { x: enc + 8, glyph: 'move', tone: 'blue', label: 'Flow', caption: 'RAFT', image: 'flow' },
  { x: enc + 8 + SLOT, glyph: 'layers', tone: 'blue', label: 'Encoder', caption: 'RVRT + IART', image: 'feat_a', pixelated: true },
  { x: enc + 8 + 2 * SLOT, glyph: 'spline', tone: 'violet', label: 'Motion head', caption: 'trajectories', image: 'lr_t_zoom', pixelated: true },
  { x: ren + 8, glyph: 'stamp', tone: 'orange', label: 'Splat', caption: 'frame t alone', image: 'splat_t' },
  { x: ren + 8 + SLOT, glyph: 'merge', tone: 'orange', label: 'Set fusion', caption: 'RGB base B', image: 'base' },
  { x: ren + 8 + 2 * SLOT, glyph: 'gemm', tone: 'green', label: 'S2D decoder', caption: 'residual R', image: 'residual' },
  { x: 656, glyph: 'maximize', tone: 'ink', label: 'HR frame', caption: 'B + R', image: 'out' },
]

const badgeX = (s: Step) => s.x + (SLOT - BADGE) / 2
const imgX = (s: Step) => s.x + (SLOT - IW) / 2

// Arrows between neighbouring badges: a 2 px shaft and an 8 x 10 head whose tip touches the badge.
const arrows = steps.slice(0, -1).map((s, i) => {
  const x1 = badgeX(s) + BADGE
  const x2 = badgeX(steps[i + 1])
  return { shaft: `M${x1} ${MID}H${x2 - 8}`, head: `M${x2} ${MID}L${x2 - 8} ${MID - 5}L${x2 - 8} ${MID + 5}Z`, mid: (x1 + x2) / 2 }
})

// Trajectories of the motion head on the zoomed crop, and the crop outlined on the input frame.
const motion = steps[3]
const tx = (v: number) => imgX(motion) + (v * IW) / data.w
const ty = (v: number) => IMG_Y + (v * IH) / data.h
const tracks = data.tracks.map((pts) => ({
  d: pts.map(([px, py], i) => `${i ? 'L' : 'M'}${tx(px).toFixed(1)} ${ty(py).toFixed(1)}`).join(''),
  end: [tx(pts[pts.length - 1][0]), ty(pts[pts.length - 1][1])],
}))
const zoom = {
  x: imgX(steps[0]) + (data.x0 * IW) / 224,
  y: IMG_Y + (data.y0 * IH) / 128,
  w: (data.w * IW) / 224,
  h: (data.h * IH) / 128,
}

const out = steps[7]
const corners = (bx: number, by: number, w: number, h: number, a: number) =>
  `M${bx} ${by + a}V${by}H${bx + a}M${bx + w - a} ${by}H${bx + w}V${by + a}` +
  `M${bx} ${by + h - a}V${by + h}H${bx + a}M${bx + w - a} ${by + h}H${bx + w}V${by + h - a}`
</script>

<template>
  <svg class="lx-mf" viewBox="0 -9 740 186" role="img" aria-label="ObsSplat from left to right: LR video; once per input frame, flow, encoder and motion head; per output instant, splat, set fusion and decoder; HR frame. Under each step, its real output on a short clip.">
    <defs>
      <clipPath v-for="(s, i) in steps" :id="`lxmf-img${i}`" :key="i">
        <rect :x="imgX(s)" :y="IMG_Y" :width="IW" :height="IH" rx="4" />
      </clipPath>
    </defs>

    <!-- Phases -->
    <rect class="frame" :x="enc" y="1" :width="FW" :height="FRAME_H - 2" rx="8" />
    <rect class="frame" :x="ren" y="1" :width="FW" :height="FRAME_H - 2" rx="8" />

    <!-- Arrows -->
    <template v-for="(a, i) in arrows" :key="`a${i}`">
      <path class="shaft" :d="a.shaft" />
      <path class="head" :d="a.head" />
    </template>

    <!-- Phase titles over the frames' top edge -->
    <rect class="title-bg" :x="enc + 10" y="-6" width="146" height="14" />
    <text class="t-title" :x="enc + 14" y="5">Once per input frame</text>
    <rect class="title-bg" :x="ren + 10" y="-6" width="166" height="14" />
    <text class="t-title" :x="ren + 14" y="5">Per output instant t + τ</text>

    <!-- Steps -->
    <g v-for="(s, i) in steps" :key="s.label">
      <rect class="badge" :class="`tone-${s.tone}`" :x="badgeX(s)" :y="BADGE_Y" :width="BADGE" :height="BADGE" rx="8" />
      <path class="glyph" :class="`tone-${s.tone}`" :d="glyphs[s.glyph]" :transform="`translate(${badgeX(s) + 6} ${BADGE_Y + 6}) scale(1)`" />
      <text class="t-label" :x="s.x + SLOT / 2" :y="LABEL_Y" text-anchor="middle">{{ s.label }}</text>
      <g :clip-path="`url(#lxmf-img${i})`">
        <image :class="{ px: s.pixelated }" :href="img(s.image)" :x="imgX(s)" :y="IMG_Y" :width="IW" :height="IH" preserveAspectRatio="none" />
      </g>
      <text class="t-cap" :x="s.x + SLOT / 2" :y="CAP_Y" text-anchor="middle">{{ s.caption }}</text>
    </g>

    <!-- Motion head: trajectories over the zoomed crop -->
    <g clip-path="url(#lxmf-img3)">
      <rect class="veil" :x="imgX(motion)" :y="IMG_Y" :width="IW" :height="IH" />
      <path v-for="(t, i) in tracks" :key="`h${i}`" class="track-halo" :d="t.d" />
      <path v-for="(t, i) in tracks" :key="`t${i}`" class="track" :d="t.d" />
      <circle v-for="(t, i) in tracks" :key="`e${i}`" class="track-end" :cx="t.end[0]" :cy="t.end[1]" r="1.3" />
    </g>

    <rect v-for="(s, i) in steps" :key="`f${i}`" class="img-line" :x="imgX(s)" :y="IMG_Y" :width="IW" :height="IH" rx="4" />
    <rect class="crop" :x="zoom.x" :y="zoom.y" :width="zoom.w" :height="zoom.h" />
    <path class="viewfinder" :d="corners(imgX(out) - 3, IMG_Y - 3, IW + 6, IH + 6, 7)" />
  </svg>
</template>

<style scoped>
.lx-mf {
  --c-box: color-mix(in srgb, var(--vp-c-text-1) 18%, var(--vp-c-bg));
  --c-line: color-mix(in srgb, var(--vp-c-text-1) 62%, var(--vp-c-bg));
  display: block;
  width: 100%;
  max-width: 740px;
  height: auto;
  margin: 0 auto;
  font-family: var(--vp-font-family-base);
}

.tone-ink { --tone: #0f0f0e; --tone-fg: #ffffff; }
.tone-blue { --tone: var(--lx-blue-1); --tone-fg: #ffffff; }
.tone-violet { --tone: var(--lx-violet-1); --tone-fg: #ffffff; }
.tone-orange { --tone: var(--lx-orange-1); --tone-fg: #ffffff; }
.tone-green { --tone: var(--lx-green-1); --tone-fg: #ffffff; }
.dark .tone-ink { --tone: #f6f5f3; --tone-fg: #0f0f0e; }

.frame { fill: none; stroke: var(--c-box); stroke-width: 2; stroke-dasharray: 6 5; }
.title-bg { fill: var(--vp-c-bg); }
.badge { fill: var(--tone); }
.glyph { fill: none; stroke: var(--tone-fg); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.shaft { fill: none; stroke: var(--c-line); stroke-width: 2; }
.head { fill: var(--c-line); }

text { fill: var(--vp-c-text-1); }
.t-title { font-size: 13px; font-weight: 600; }
.t-label { font-size: 12.5px; font-weight: 500; }
.t-cap { font-size: 11.5px; fill: var(--vp-c-text-2); }
.t-arrow { font-size: 12px; font-weight: 500; fill: var(--vp-c-text-2); }

.img-line { fill: none; stroke: var(--c-box); stroke-width: 1; }
.px { image-rendering: pixelated; }
.crop { fill: none; stroke: var(--lx-violet-1); stroke-width: 1.5; }
.veil { fill: #ffffff; fill-opacity: 0.3; }
.track-halo { fill: none; stroke: #ffffff; stroke-opacity: 0.8; stroke-width: 2.6; stroke-linecap: round; }
.track { fill: none; stroke: var(--lx-violet-1); stroke-width: 1.3; stroke-linecap: round; stroke-linejoin: round; }
.track-end { fill: var(--lx-violet-1); }
.viewfinder { fill: none; stroke: var(--lx-perception); stroke-width: 2; stroke-linecap: square; }
</style>
