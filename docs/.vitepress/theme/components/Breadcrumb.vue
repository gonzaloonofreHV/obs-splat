<script setup lang="ts">
import { withBase } from 'vitepress'
import { useLocation } from '../section'

const location = useLocation()
</script>

<template>
  <nav v-if="location" class="lx-crumbs" aria-label="Breadcrumb">
    <span>{{ location.section.title }}</span>
    <template v-if="location.parent">
      <i aria-hidden="true">/</i>
      <a :href="withBase(location.parent.link)">{{ location.parent.text }}</a>
    </template>
  </nav>
</template>

<style scoped>
.lx-crumbs {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  line-height: 20px;
  color: var(--vp-c-text-2);
}

.lx-crumbs i {
  font-style: normal;
  color: var(--vp-c-text-3);
}

.lx-crumbs a {
  color: var(--vp-c-text-2);
  transition: color 0.2s;
}

.lx-crumbs a:hover {
  color: var(--vp-c-text-1);
}
</style>
