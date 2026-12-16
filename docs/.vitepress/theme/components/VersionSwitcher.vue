<script setup lang="ts">
import { ref } from 'vue'
import type { DefaultTheme } from 'vitepress'
import VPFlyout from 'vitepress/dist/client/theme-default/components/VPFlyout.vue'
import VPLink from 'vitepress/dist/client/theme-default/components/VPLink.vue'
import { useVersions } from '../versions'

// Registered as a nav item (config.mts); VitePress passes `screenMenu` when it renders
// the item in the mobile menu instead of the bar.
defineProps<{ links: DefaultTheme.NavItemWithLink[]; screenMenu?: boolean }>()

const { label, entries, open } = useVersions()
const expanded = ref(false)
</script>

<template>
  <!-- target="_self" keeps the VitePress router from handling these links: every version
       is a separate build. -->
  <div v-if="screenMenu" class="lx-versions-screen" :class="{ open: expanded }">
    <button class="toggle" aria-controls="lx-versions-screen" :aria-expanded="expanded" @click="expanded = !expanded">
      <span>{{ label }}</span>
      <span class="vpi-plus icon" />
    </button>
    <div id="lx-versions-screen" class="items">
      <a
        v-for="v in entries"
        :key="v.href"
        :href="v.href"
        target="_self"
        :aria-current="v.current ? 'true' : undefined"
        @click="open(v.href, $event)"
      >
        {{ v.label }}<small v-if="v.note">{{ v.note }}</small>
      </a>
      <VPLink v-for="l in links" :key="l.link" :href="l.link">{{ l.text }}</VPLink>
    </div>
  </div>

  <VPFlyout v-else class="VPNavBarMenuGroup lx-versions" :button="label" label="Documentation version">
    <a
      v-for="v in entries"
      :key="v.href"
      class="link"
      :href="v.href"
      target="_self"
      :aria-current="v.current ? 'true' : undefined"
      @click="open(v.href, $event)"
    >
      <span>{{ v.label }}</span><small v-if="v.note">{{ v.note }}</small>
    </a>
    <hr />
    <VPLink v-for="l in links" :key="l.link" class="link" :href="l.link">{{ l.text }}</VPLink>
  </VPFlyout>
</template>

<style scoped>
/* Layout and the current-version weight of .link come from the flyout rules in style.css. */
.link {
  font-size: 14px;
  color: var(--vp-c-text-1);
  white-space: nowrap;
  transition: background-color 0.25s;
}

small {
  font-size: 13px;
  font-weight: 400;
  color: var(--vp-c-text-2);
}

hr {
  margin: 4px 0;
  border: 0;
  border-top: 1px solid var(--vp-c-divider);
}

/* Mobile menu: same row and expand behaviour as the default theme's menu groups. */
.lx-versions-screen {
  border-bottom: 1px solid var(--vp-c-divider);
  height: 48px;
  overflow: hidden;
}

.lx-versions-screen.open {
  height: auto;
  padding-bottom: 10px;
}

.lx-versions-screen:not(.open) .items {
  visibility: hidden;
}

.toggle {
  display: flex;
  justify-content: space-between;
  align-items: center;
  width: 100%;
  padding: 12px 4px 11px 0;
  line-height: 24px;
  font-size: 14px;
  font-weight: 500;
  color: var(--vp-c-text-1);
}

.icon {
  transition: transform 0.25s;
}

.open .icon {
  transform: rotate(45deg);
}

.items a {
  display: block;
  margin-left: 12px;
  line-height: 32px;
  font-size: 14px;
  color: var(--vp-c-text-1);
}

.items a[aria-current] {
  font-weight: 600;
}

.items small {
  margin-left: 8px;
}
</style>
