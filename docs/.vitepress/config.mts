import { readFileSync } from 'node:fs'
import { defineConfigWithTheme, type DefaultTheme, type HeadConfig } from 'vitepress'
import { mermaidFence } from './mermaid'
import { sections } from './sections'
import { tableWrapper } from './tables'
import { buildPath, siteOrigin, siteRoot, type DocsBuild } from './versions'

const pyproject = readFileSync(new URL('../../pyproject.toml', import.meta.url), 'utf8')
const release = process.env.DOCS_RELEASE || (pyproject.match(/^version\s*=\s*"([^"]+)"/m)?.[1] ?? 'dev')

// DOCS_VERSION selects which copy of the site is built (see versions.ts): unset for the
// latest release at the root, a release line ("0.1") for a pinned copy, "dev" for main.
const id = process.env.DOCS_VERSION || 'latest'
if (!/^(latest|dev|\d+\.\d+)$/.test(id)) throw new Error(`DOCS_VERSION must be "dev" or a release line such as "0.1", got "${id}"`)
const build: DocsBuild = { id, release }

const base = buildPath(id)
const siteUrl = `${siteOrigin}${base}`
const ogImageUrl = `${siteOrigin}${base}og-card.png`
const repo = 'https://github.com/latrixlabs/obs-splat'
const description =
  'Continuous space-time video super-resolution for real-world footage: one model renders frames at ×2, ×4, ×6 or ×8 and at any instant between input frames, with native GPU and CPU kernels, streaming video I/O, fine-tuning and LoRA.'

const sidebar: DefaultTheme.SidebarItem[] = sections.map((section, i) => ({
  text: section.title,
  items: [
    ...(i === 0 ? [{ text: 'Overview', link: '/' }] : []),
    ...section.items.map(({ text, link, items }) =>
      items ? { text, link, collapsed: true, items: items.map((sub) => ({ text: sub.text, link: sub.link })) } : { text, link },
    ),
  ],
}))

export default defineConfigWithTheme<DefaultTheme.Config & { build: DocsBuild }>({
  lang: 'en-US',
  title: 'ObsSplat',
  titleTemplate: ':title · ObsSplat',
  description,
  base,
  srcDir: 'source',
  outDir: 'build/html',
  cleanUrls: true,
  sitemap: id === 'latest' ? { hostname: siteUrl } : undefined,

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: `${base}favicon.svg` }],
    ['meta', { name: 'theme-color', content: '#0f0f0e' }],
    ['meta', { property: 'og:type', content: 'website' }],
    ['meta', { property: 'og:site_name', content: 'ObsSplat · LatrixLabs' }],
    ['meta', { property: 'og:image', content: ogImageUrl }],
    ['meta', { property: 'og:image:width', content: '1280' }],
    ['meta', { property: 'og:image:height', content: '630' }],
    ['meta', { property: 'og:image:type', content: 'image/png' }],
    ['meta', { name: 'twitter:card', content: 'summary_large_image' }],
    ['meta', { name: 'twitter:image', content: ogImageUrl }],
    ...(id === 'dev' ? [['meta', { name: 'robots', content: 'noindex' }] satisfies HeadConfig] : []),
  ],

  // Every copy of a page names the latest release's copy as the canonical one, and sets page-level OG/Twitter metadata.
  transformHead: ({ pageData }) => {
    if (pageData.isNotFound) return
    const path = pageData.relativePath.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '')
    const canonical = `${siteOrigin}${siteRoot}${path}`
    const pageUrl = `${siteOrigin}${base}${path}`
    const pageTitle = pageData.title
      ? pageData.title.includes('ObsSplat')
        ? pageData.title
        : `${pageData.title} · ObsSplat`
      : 'ObsSplat Documentation'
    const pageDesc = pageData.description || description
    return [
      ['link', { rel: 'canonical', href: canonical }],
      ['meta', { property: 'og:title', content: pageTitle }],
      ['meta', { property: 'og:description', content: pageDesc }],
      ['meta', { property: 'og:url', content: pageUrl }],
      ['meta', { name: 'twitter:title', content: pageTitle }],
      ['meta', { name: 'twitter:description', content: pageDesc }],
    ]
  },

  markdown: {
    math: true,
    theme: { light: 'github-light', dark: 'github-dark' },
    container: {
      noteLabel: 'Note',
      tipLabel: 'Tip',
      importantLabel: 'Important',
      warningLabel: 'Warning',
      cautionLabel: 'Caution',
    },
    config: (md) => md.use(mermaidFence).use(tableWrapper),
  },

  // Mermaid is code-split and only loaded on pages that contain a diagram.
  vite: { build: { chunkSizeWarningLimit: 1500 } },

  themeConfig: {
    logo: {
      light: '/latrixlabs-wordmark-dark.svg',
      dark: '/latrixlabs-wordmark-light.svg',
      alt: 'LatrixLabs',
    },
    siteTitle: 'ObsSplat',

    build,
    nav: [
      {
        component: 'VersionSwitcher',
        props: {
          links: [
            { text: 'Changelog', link: `${repo}/blob/main/CHANGELOG.md` },
            { text: 'Releases', link: `${repo}/releases` },
          ],
        },
      },
      { text: 'LatrixLabs', link: 'https://latrixlabs.com' },
    ],

    sidebar,
    outline: { level: [2, 3], label: 'On this page' },
    docFooter: { prev: 'Previous', next: 'Next' },
    socialLinks: [{ icon: 'github', link: repo }],
    search: { provider: 'local', options: { detailedView: true } },
    externalLinkIcon: true,
  },
})
