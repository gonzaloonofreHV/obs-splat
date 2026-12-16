// Single source of truth for the documentation tree: drives both the sidebar
// (config.mts) and the section index on the home page (DocSections.vue).

import type { Glyph } from './theme/data/glyphs'

export interface DocPage {
  text: string
  link: string
  /** Sub-pages: a collapsible group in the sidebar and cards on the parent page. */
  items?: (DocPage & { summary: string; glyph: Glyph })[]
}

export type SectionTone = 'blue' | 'violet' | 'orange' | 'nvidia' | 'teal' | 'ink' | 'rose'

export interface DocSection {
  title: string
  /** Accent colour of the section: sidebar mark, active indicator, link underlines. */
  tone: SectionTone
  items: DocPage[]
}

export const sections: DocSection[] = [
  {
    title: 'Getting Started',
    tone: 'blue',
    items: [
      { text: 'Quick Start', link: '/quick-start-guide' },
      { text: 'Installation', link: '/installation/install' },
    ],
  },
  {
    title: 'Core Features',
    tone: 'violet',
    items: [
      { text: 'Continuous Space and Time', link: '/features/space-time-rendering' },
      { text: 'Streaming Video I/O', link: '/features/video-io' },
      { text: 'Tiling, ROI & Multi-GPU', link: '/features/tiling-roi-multi-gpu' },
      { text: 'Web Studio, ComfyUI & Docker', link: '/features/web-studio-and-comfyui' },
    ],
  },
  {
    title: 'Fine-Tuning',
    tone: 'rose',
    items: [
      { text: 'Data Preparation', link: '/finetuning/data-preparation' },
      { text: 'Fine-Tuning Guide', link: '/finetuning/guide' },
      { text: 'LoRA Adapters', link: '/finetuning/lora' },
      { text: 'Evaluation', link: '/finetuning/evaluation' },
    ],
  },
  {
    title: 'Architecture',
    tone: 'orange',
    items: [
      { text: 'Model Architecture', link: '/architecture/overview' },
      { text: 'Numerics & Precision', link: '/architecture/numerics-and-precision' },
      { text: 'GPU Backends', link: '/architecture/gpu-backends' },
      { text: 'CPU Kernels', link: '/architecture/cpu-kernels' },
    ],
  },
  {
    title: 'Performance',
    tone: 'nvidia',
    items: [
      { text: 'Protocol Results', link: '/performance/protocol-results' },
      { text: 'Real-World Results', link: '/performance/real-world-results' },
      {
        text: 'Throughput',
        link: '/performance/throughput',
        items: [
          { text: 'Methodology', link: '/performance/throughput/methodology', glyph: 'check', summary: 'What the end-to-end harness times, how inputs are generated and how to reproduce a run.' },
          { text: 'Hopper GH200', link: '/performance/throughput/hopper', glyph: 'gpu-rack', summary: 'The reference GPU: Gluon TMA + WGMMA kernels and CUDA graphs, every scale and time factor.' },
          { text: 'Blackwell RTX 5090', link: '/performance/throughput/blackwell', glyph: 'gpu-card', summary: 'Consumer Blackwell (sm_120): TMA + mma_v2 kernels and pipelined device-to-host copies.' },
          { text: 'Ada RTX 4090', link: '/performance/throughput/ada', glyph: 'gpu-card', summary: 'Ada Lovelace (sm_89): cp.async kernels, window sharing and tiled 1440p in 24 GB.' },
          { text: 'Ampere A100 & RTX 3090', link: '/performance/throughput/ampere', glyph: 'gpu-card', summary: 'Ampere (sm_80 and sm_86): eight-warp cp.async + mma_v2 kernels and L2-tuned scheduling.' },
          { text: 'CPUs', link: '/performance/throughput/cpu', glyph: 'chip', summary: 'Grace ARM64 (SVE / NEON / BFMMLA) and x86_64 (AVX-512 BF16, AVX2 + FMA3) without a GPU.' },
        ],
      },
    ],
  },
  {
    title: 'Reference',
    tone: 'teal',
    items: [
      {
        text: 'Python API',
        link: '/reference/python-api',
        items: [
          { text: 'Inference', link: '/reference/python/inference', glyph: 'function', summary: 'load_model, upscale, upscale_stream and upscale_video, with every argument.' },
          { text: 'Data and Fine-Tuning', link: '/reference/python/data-and-finetuning', glyph: 'layers', summary: 'Dataset inspection and preparation, the fine-tuning engine, its configs and LoRA.' },
          { text: 'Evaluation and Utilities', link: '/reference/python/evaluation-and-utilities', glyph: 'gauge', summary: 'evaluate_weights, system_info, download_weights and the precision helpers.' },
        ],
      },
      { text: 'Command-Line Interface', link: '/reference/cli' },
      { text: 'File Formats', link: '/reference/file-formats' },
    ],
  },
  {
    title: 'Developer Guide',
    tone: 'ink',
    items: [
      { text: 'Testing', link: '/developer/testing' },
      { text: 'Building & Releasing', link: '/developer/building-and-releasing' },
    ],
  },
]
