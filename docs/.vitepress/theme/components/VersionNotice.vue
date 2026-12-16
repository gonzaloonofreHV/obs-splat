<script setup lang="ts">
import { siteRoot } from '../../versions'
import { useVersions } from '../versions'

const { build, status, open } = useVersions()
</script>

<template>
  <p v-if="status" class="lx-version-notice">
    <span v-if="status === 'dev'">This documentation follows the main branch and may describe unreleased changes.</span>
    <span v-else>This documentation is for v{{ build.release }}, an older release.</span>
    <a :href="siteRoot" target="_self" @click="open(siteRoot, $event)">Go to the latest release</a>
  </p>
</template>

<style scoped>
.lx-version-notice {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 12px;
  margin: 0 0 24px;
  padding: 10px 14px;
  border: 1px solid var(--vp-c-border);
  border-radius: var(--lx-radius);
  background-color: var(--vp-c-bg-soft);
  font-size: 14px;
  line-height: 22px;
  color: var(--vp-c-text-2);
}

.lx-version-notice a {
  color: var(--vp-c-text-1);
  font-weight: 500;
  text-decoration: underline;
  text-decoration-color: var(--vp-c-border);
  text-underline-offset: 3px;
  transition: text-decoration-color 0.2s;
}

.lx-version-notice a:hover {
  text-decoration-color: currentColor;
}
</style>
