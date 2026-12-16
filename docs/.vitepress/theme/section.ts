import { computed } from 'vue'
import { useData, useRoute } from 'vitepress'
import { sections, type DocPage, type DocSection } from '../sections'

export interface Location {
  section: DocSection
  parent?: DocPage
}

// Where the current page sits in the documentation tree (sections.ts).
export function useLocation() {
  const route = useRoute()
  const { site } = useData()
  return computed<Location | undefined>(() => {
    const base = site.value.base
    let path = route.path.startsWith(base) ? '/' + route.path.slice(base.length) : route.path
    path = path.replace(/(index)?\.html$/, '').replace(/(.)\/$/, '$1')
    if (path === '/') return { section: sections[0] }
    const same = (link: string) => link.replace(/(.)\/$/, '$1') === path
    for (const section of sections) {
      for (const page of section.items) {
        if (same(page.link)) return { section }
        if (page.items?.some((sub) => same(sub.link))) return { section, parent: page }
      }
    }
    return undefined
  })
}
