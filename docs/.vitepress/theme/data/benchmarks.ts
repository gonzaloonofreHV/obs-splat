// Chart data for the performance pages. Every value is copied from a table on the page that embeds
// the chart: protocol-results.md, real-world-results.md and throughput.md.

export type Tone = 'blue' | 'orange' | 'red' | 'green' | 'violet' | 'teal' | 'sky' | 'gray' | 'ink'

export interface Series {
  name: string
  tone: Tone
  values: (number | null)[]
}

export interface ChartSpec {
  type: 'line' | 'bar'
  title: string
  note?: string
  unit: string
  xLabel?: string
  categories: string[]
  series: Series[]
  /** Horizontal reference line, e.g. a baseline. */
  reference?: { label: string; value: number }
  /** Logarithmic value axis. */
  log?: boolean
  /** Lower values are better (latency). */
  lowerIsBetter?: boolean
}

export const charts = {
  'board-psnr': {
    type: 'bar',
    title: 'Degradation board by profile',
    note: 'PSNR-Y Average, 64 windows of Adobe240 valid, ×4 space, ×8 time',
    unit: 'dB',
    categories: ['clean', 'exp3', 'exp7', 'noise', 'H.264', 'H.265', 'security', 'night'],
    series: [
      { name: 'ObsSplat-Adobe', tone: 'gray', values: [32.72, 30.43, 27.8, 25.97, 25.81, 25.55, 24.96, 23.63] },
      { name: 'ObsSplat', tone: 'red', values: [32.56, 32.49, 31.44, 28.62, 26.93, 26.5, 26.83, 25.84] },
    ],
  },
  'ocr-fanvid-char': {
    type: 'bar',
    title: 'FANVID plate OCR: character accuracy',
    note: '5,522 plate frames, ×4 space, ×2 time',
    unit: '%',
    categories: ['clean', 'H.264', 'security', 'night'],
    series: [
      { name: 'Bicubic', tone: 'gray', values: [45.6, 17.2, 11.0, 6.0] },
      { name: 'ObsSplat', tone: 'red', values: [83.3, 18.2, 15.4, 9.4] },
    ],
  },
  'ocr-fanvid-confident-wrong': {
    type: 'bar',
    title: 'FANVID plate OCR: confident-wrong characters',
    note: 'Characters read with confidence of at least 0.9 that are not on the plate',
    unit: '%',
    lowerIsBetter: true,
    categories: ['clean', 'H.264', 'security', 'night'],
    series: [
      { name: 'Bicubic', tone: 'gray', values: [2.38, 1.15, 0.85, 0.37] },
      { name: 'ObsSplat', tone: 'red', values: [1.29, 2.48, 1.74, 1.39] },
    ],
  },
  'throughput-gpu': {
    type: 'bar',
    title: 'End-to-end throughput on GPUs',
    note: 'benchmarks/inference.py, uint8 RGB in host memory to uint8 RGB in host memory',
    unit: 'FPS',
    log: true,
    categories: ['×4, ×8 time\n320×180', '×4, ×1 time\n320×180', '×8, ×2 time\n240×135', '×2, ×1 time, tiled\n1280×720'],
    series: [
      { name: 'GH200', tone: 'red', values: [355.9, 61.5, 215.3, 5.19] },
      { name: 'RTX 5090', tone: 'ink', values: [230.2, 50.5, 172.0, 3.86] },
      { name: 'RTX 4090', tone: 'gray', values: [151.2, 33.8, 117.0, 2.42] },
      { name: 'A100', tone: 'orange', values: [145.7, 30.6, 93.0, 2.43] },
      { name: 'RTX 3090', tone: 'blue', values: [72.3, 16.2, 58.8, 1.16] },
    ],
  },
  'throughput-cpu': {
    type: 'bar',
    title: 'End-to-end throughput on CPUs',
    note: 'benchmarks/inference.py --device cpu, smaller inputs than the GPU workloads',
    unit: 'FPS',
    categories: ['×4, ×4 time\n224×128', '×4, ×1 time\n224×128', '×8, ×2 time\n160×96', '×2, ×1 time, tiled\n464×180'],
    series: [
      { name: 'Grace, 32 cores', tone: 'red', values: [16.41, 3.84, 17.63, 2.71] },
      { name: 'Ryzen 9 9900X, 12 cores', tone: 'gray', values: [11.52, 2.61, 12.68, 2.14] },
    ],
  },
} satisfies Record<string, ChartSpec>

export type ChartId = keyof typeof charts

export interface RankSpec {
  title: string
  note?: string
  unit: string
  rows: { label: string; detail?: string; value: number; tone: Tone }[]
}

export const rankings = {
  'protocol-psnr-gain': {
    title: 'ObsSplat PSNR-Y lead over the published RMS',
    note: 'RMS Table 1 protocol, ×4 space, ×8 time (Vid4 ×2 time)',
    unit: ' dB',
    rows: [
      { label: 'GoPro Center', detail: 'RMS 33.40, ObsSplat 33.63', value: 0.23, tone: 'red' },
      { label: 'GoPro Average', detail: 'RMS 32.54, ObsSplat 32.92', value: 0.38, tone: 'red' },
      { label: 'Adobe240 Center', detail: 'RMS 33.55, ObsSplat 33.56', value: 0.01, tone: 'red' },
      { label: 'Adobe240 Average', detail: 'RMS 32.78, ObsSplat 32.84', value: 0.06, tone: 'red' },
      { label: 'Vid4', detail: 'RMS 26.87, ObsSplat 27.04', value: 0.17, tone: 'red' },
    ],
  },
} satisfies Record<string, RankSpec>

export type RankId = keyof typeof rankings
