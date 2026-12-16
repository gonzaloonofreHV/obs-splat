import { computed, onMounted, ref } from 'vue'
import { useData, useRoute } from 'vitepress'
import { buildPath, siteRoot, type DocsBuild, type VersionManifest } from '../versions'

export interface VersionEntry {
  label: string
  note?: string
  href: string
  current: boolean
}

// versions.json is fetched once per visit and shared by every component that needs it.
const manifest = ref<VersionManifest | null>(null)
let request: Promise<unknown> | undefined

export function useVersions() {
  const { theme, site } = useData()
  const route = useRoute()
  const build = theme.value.build as DocsBuild

  onMounted(() => {
    if (import.meta.env.DEV) return // the dev server serves a single build
    request ??= fetch(`${siteRoot}versions.json`)
      .then((r) => (r.ok ? r.json() : null))
      .then((m) => (manifest.value = m))
      .catch(() => {})
  })

  const label = build.id === 'dev' ? 'dev' : `v${build.release}`

  // Without a manifest (local builds, the dev server) the build only knows itself.
  const entries = computed<VersionEntry[]>(() => {
    const m = manifest.value
    if (!m) return [{ label, href: site.value.base, current: true }]
    const list: VersionEntry[] = m.versions.map((v) => ({
      label: `v${v.release}`,
      note: v.id === m.latest ? 'latest' : undefined,
      href: buildPath(v.id === m.latest ? 'latest' : v.id),
      current: v.id === (build.id === 'latest' ? m.latest : build.id),
    }))
    if (m.dev) list.push({ label: 'dev', note: 'unreleased', href: buildPath('dev'), current: build.id === 'dev' })
    return list
  })

  // A pinned copy only learns from the manifest that a newer release line has replaced it.
  const status = computed<'dev' | 'outdated' | undefined>(() => {
    if (build.id === 'dev') return 'dev'
    const m = manifest.value
    return m && build.id !== 'latest' && build.id !== m.latest ? 'outdated' : undefined
  })

  // Open the page being read in another copy of the site, or that copy's front page when
  // the page does not exist there.
  async function open(href: string, event?: MouseEvent) {
    if (event && (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey)) return
    event?.preventDefault()
    const base = site.value.base
    const page = route.path.startsWith(base) ? route.path.slice(base.length).replace(/(index)?\.html$/, '') : ''
    let target = href
    if (page) {
      const found = await fetch(href + page, { method: 'HEAD' }).then((r) => r.ok, () => false)
      if (found) target = href + page
    }
    window.location.assign(target)
  }

  return { build, label, entries, status, open }
}
