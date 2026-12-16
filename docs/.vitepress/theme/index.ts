import { defineComponent, h } from 'vue'
import DefaultTheme from 'vitepress/theme-without-fonts'
import type { Theme } from 'vitepress'

import '@fontsource-variable/geist'
import '@fontsource-variable/geist-mono'
import './style.css'

import ArchitectureDiagram from './components/ArchitectureDiagram.vue'
import BenchChart from './components/BenchChart.vue'
import Breadcrumb from './components/Breadcrumb.vue'
import CopyPage from './components/CopyPage.vue'
import DocSections from './components/DocSections.vue'
import HomeHero from './components/HomeHero.vue'
import ImageLightbox from './components/ImageLightbox.vue'
import Mermaid from './components/Mermaid.vue'
import ModelFigure from './components/ModelFigure.vue'
import PageCards from './components/PageCards.vue'
import RankChart from './components/RankChart.vue'
import SiteFooter from './components/SiteFooter.vue'
import VersionNotice from './components/VersionNotice.vue'
import VersionSwitcher from './components/VersionSwitcher.vue'
import { useLocation } from './section'

// The whole layout carries the accent colour of the section the current page belongs to.
const Layout = defineComponent({
  setup() {
    const location = useLocation()
    return () =>
      h('div', { class: ['lx-root', location.value && `lx-tone-${location.value.section.tone}`] }, [
        h(DefaultTheme.Layout, null, {
          'doc-before': () => [h(VersionNotice), h('div', { class: 'lx-doc-top' }, [h(Breadcrumb), h(CopyPage)])],
          'layout-bottom': () => [h(SiteFooter), h(ImageLightbox)],
        }),
      ])
  },
})

export default {
  extends: DefaultTheme,
  Layout,
  enhanceApp({ app }) {
    app.component('HomeHero', HomeHero)
    app.component('ArchitectureDiagram', ArchitectureDiagram)
    app.component('DocSections', DocSections)
    app.component('Mermaid', Mermaid)
    app.component('ModelFigure', ModelFigure)
    app.component('BenchChart', BenchChart)
    app.component('RankChart', RankChart)
    app.component('PageCards', PageCards)
    app.component('VersionSwitcher', VersionSwitcher)
  },
} satisfies Theme
