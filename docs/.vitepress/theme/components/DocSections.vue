<script setup lang="ts">
import { withBase } from 'vitepress'
import { sections } from '../../sections'
</script>

<template>
  <div class="lx-sections">
    <nav v-for="section in sections" :key="section.title" class="lx-section" :aria-label="section.title">
      <h3>{{ section.title }}</h3>
      <ul>
        <li v-for="page in section.items" :key="page.link">
          <a :href="withBase(page.link)">{{ page.text }}</a>
        </li>
      </ul>
    </nav>
  </div>
</template>

<style scoped>
.lx-sections {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  gap: 32px 24px;
  margin: 24px 0 8px;
}

.lx-section {
  padding-top: 16px;
  border-top: 1px solid var(--vp-c-divider);
}

.lx-section h3 {
  margin: 0 0 10px;
  font-size: 15px;
  line-height: 24px;
  font-weight: 600;
  letter-spacing: -0.01em;
}

.lx-section ul {
  margin: 0;
  padding: 0;
  list-style: none;
}

.lx-section li {
  margin: 0;
}

.lx-section a {
  display: block;
  padding: 4px 0;
  font-size: 14px;
  font-weight: 450;
  line-height: 22px;
  color: var(--vp-c-text-2);
  text-decoration: none;
  transition: color 0.2s;
}

.lx-section a:hover {
  color: var(--vp-c-brand-1);
}
</style>
