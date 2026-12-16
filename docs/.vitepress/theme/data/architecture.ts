// Boxes of the architecture diagram on the home page and the architecture overview.
// ArchitectureDiagram.vue draws them; markdown.ts lists them in the Markdown copy of the page.
import type { ArchGlyph, ArchTone } from '../components/ArchIcon.vue'

export interface Layer {
  title: string
  tone: ArchTone
  items: [name: string, glyph: ArchGlyph][]
}

export const input: Layer = {
  title: 'LR video',
  tone: 'ink',
  items: [
    ['Frames', 'film'],
    ['Exposure', 'aperture'],
  ],
}

/** The pipeline inside ObsSplat, top to bottom; `arrows[i]` labels the step below `stages[i]`. */
export const stages: Layer[] = [
  {
    title: 'Once per input frame, LR grid',
    tone: 'blue',
    items: [
      ['Flow', 'move'],
      ['Encoder', 'layers'],
      ['Alignment', 'crosshair'],
    ],
  },
  {
    title: 'Motion head',
    tone: 'violet',
    items: [
      ['B-spline', 'spline'],
      ['Visibility', 'eye'],
      ['Importance', 'gauge'],
    ],
  },
  {
    title: 'Per output instant, HR grid',
    tone: 'orange',
    items: [
      ['Splat', 'stamp'],
      ['Coverage', 'grid'],
      ['Set fusion', 'merge'],
      ['RGB base', 'rgb'],
    ],
  },
  {
    title: 'Reconstruction',
    tone: 'green',
    items: [
      ['S2D decoder', 'gemm'],
      ['Residual', 'plus'],
      ['Scale head', 'maximize'],
    ],
  },
]

export const arrows = {
  in: 'T frames',
  between: ['features, flow', 'evaluated at t + τ', 'fused tokens, base'],
  out: 'base + residual',
}

export const output: Layer = {
  title: 'HR frame at t + τ',
  tone: 'ink',
  items: [
    ['×2', 'minimize'],
    ['×4', 'grid'],
    ['×6, ×8', 'maximize'],
  ],
}

/** Splatted with the samples of each source frame (left side box). */
export const observations: Layer = {
  title: 'Observations',
  tone: 'ink',
  items: [
    ['Raw RGB', 'image'],
    ['Payload', 'cube'],
    ['Flow error', 'graph'],
  ],
}

/** Condition every decoder block through FiLM (right side box). */
export const conditioning: Layer = {
  title: 'Conditioning',
  tone: 'ink',
  items: [
    ['Time τ', 'timer'],
    ['Exposure', 'aperture'],
  ],
}
