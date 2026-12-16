<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue'

// Click any figure in the page body to view it at full size.
const dialog = ref<HTMLDialogElement>()
const src = ref('')
const alt = ref('')

function onClick(event: MouseEvent): void {
  const img = (event.target as HTMLElement).closest?.('.vp-doc img') as HTMLImageElement | null
  if (!img || img.closest('a')) return
  src.value = img.currentSrc || img.src
  alt.value = img.alt
  dialog.value?.showModal()
}

onMounted(() => document.addEventListener('click', onClick))
onBeforeUnmount(() => document.removeEventListener('click', onClick))
</script>

<template>
  <dialog ref="dialog" class="lx-lightbox" @click="dialog?.close()">
    <figure>
      <img :src="src" :alt="alt" />
      <figcaption v-if="alt">{{ alt }}</figcaption>
    </figure>
    <button type="button" aria-label="Close">
      <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" /></svg>
    </button>
  </dialog>
</template>

<style scoped>
.lx-lightbox {
  width: 100vw;
  max-width: 100vw;
  height: 100vh;
  max-height: 100vh;
  margin: 0;
  padding: 48px 24px 24px;
  border: 0;
  background: transparent;
  cursor: zoom-out;
}

.lx-lightbox::backdrop {
  background: rgba(0, 0, 0, 0.8);
}

.lx-lightbox[open] {
  display: flex;
  align-items: center;
  justify-content: center;
}

figure {
  max-width: 100%;
  max-height: 100%;
  margin: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
}

img {
  max-width: 100%;
  max-height: calc(100vh - 120px);
  border-radius: var(--lx-radius);
  background: #ffffff;
}

figcaption {
  margin-top: 12px;
  font-size: 13px;
  color: rgba(255, 255, 255, 0.8);
}

button {
  position: fixed;
  top: 12px;
  right: 16px;
  display: grid;
  place-items: center;
  width: 36px;
  height: 36px;
  border-radius: var(--lx-radius);
  color: #ffffff;
  outline: none;
}

button:focus-visible {
  background: rgba(255, 255, 255, 0.16);
}

button svg {
  fill: none;
  stroke: currentColor;
  stroke-width: 2;
  stroke-linecap: round;
}
</style>
