<script setup lang="ts">
import { withBase } from 'vitepress'
import { useSidebar } from 'vitepress/theme-without-fonts'

const { hasSidebar } = useSidebar()
const repo = 'https://github.com/latrixlabs/obs-splat'
const year = new Date().getFullYear()

const columns = [
  {
    title: 'ObsSplat',
    links: [
      { text: 'Quick Start', href: withBase('/quick-start-guide') },
      { text: 'Model Architecture', href: withBase('/architecture/overview') },
      { text: 'Python API', href: withBase('/reference/python-api') },
      { text: 'Changelog', href: `${repo}/blob/main/CHANGELOG.md` },
      { text: 'GitHub', href: repo },
    ],
  },
  {
    title: 'LatrixLabs',
    links: [
      { text: 'Home', href: 'https://latrixlabs.com' },
      { text: 'Company', href: 'https://latrixlabs.com/company' },
      { text: 'Contact', href: 'https://latrixlabs.com/contact' },
    ],
  },
]
</script>

<template>
  <footer class="lx-footer" :class="{ 'has-sidebar': hasSidebar }">
    <div class="lx-footer__inner">
      <div class="lx-footer__brand">
        <a href="https://latrixlabs.com" aria-label="LatrixLabs">
          <img class="only-light" :src="withBase('/latrixlabs-wordmark-dark.svg')" alt="LatrixLabs" />
          <img class="only-dark" :src="withBase('/latrixlabs-wordmark-light.svg')" alt="LatrixLabs" />
        </a>
        <p>Frontier intelligence, built for the edge.</p>
      </div>
      <nav v-for="col in columns" :key="col.title" class="lx-footer__col" :aria-label="col.title">
        <h3>{{ col.title }}</h3>
        <ul>
          <li v-for="link in col.links" :key="link.text">
            <a :href="link.href">{{ link.text }}</a>
          </li>
        </ul>
      </nav>
    </div>
    <div class="lx-footer__legal">
      <span>© {{ year }} LatrixLabs.</span>
      <span>ObsSplat is licensed under <a :href="`${repo}/blob/main/LICENSE`">Apache-2.0</a>.</span>
    </div>
  </footer>
</template>

<style scoped>
.lx-footer {
  position: relative;
  border-top: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  padding: 48px 24px 32px;
}

@media (min-width: 960px) {
  .lx-footer {
    padding: 56px 32px 32px;
  }

  .lx-footer.has-sidebar {
    padding-left: calc(var(--vp-sidebar-width) + 32px);
  }
}

@media (min-width: 1440px) {
  .lx-footer.has-sidebar {
    padding-left: calc((100vw - var(--vp-layout-max-width)) / 2 + var(--vp-sidebar-width) + 32px);
    padding-right: calc((100vw - var(--vp-layout-max-width)) / 2 + 32px);
  }
}

.lx-footer__inner {
  display: grid;
  grid-template-columns: 1fr;
  gap: 32px;
}

@media (min-width: 768px) {
  .lx-footer__inner {
    grid-template-columns: 2fr 1fr 1fr;
  }
}

.lx-footer__brand img {
  height: 20px;
  width: auto;
}

.lx-footer__brand p {
  margin: 14px 0 0;
  max-width: 34ch;
  font-size: 14px;
  line-height: 1.5;
  color: var(--vp-c-text-2);
}

.lx-footer__col h3 {
  margin: 0 0 14px;
  font-size: 13px;
  font-weight: 600;
  letter-spacing: -0.005em;
  color: var(--vp-c-text-1);
}

.lx-footer__col ul {
  margin: 0;
  padding: 0;
  list-style: none;
}

.lx-footer__col li + li {
  margin-top: 10px;
}

.lx-footer a {
  font-size: 14px;
  color: var(--vp-c-text-2);
  transition: color 0.2s;
}

.lx-footer a:hover {
  color: var(--vp-c-text-1);
}

.lx-footer__legal {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px 24px;
  margin-top: 40px;
  padding-top: 20px;
  border-top: 1px solid var(--vp-c-divider);
  font-size: 13px;
  color: var(--vp-c-text-3);
}

.lx-footer__legal a {
  font-size: 13px;
  color: var(--vp-c-text-2);
  text-decoration: underline;
  text-underline-offset: 2px;
}

.only-dark {
  display: none;
}

.dark .only-light {
  display: none;
}

.dark .only-dark {
  display: inline;
}
</style>
