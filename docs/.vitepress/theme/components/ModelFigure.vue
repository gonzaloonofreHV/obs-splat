<script setup lang="ts">
import { ref } from 'vue'
import ModelFigureSvg from './ModelFigureSvg.vue'

// The overview figure of the Model Architecture page, and the same figure enlarged on click.
const dialog = ref<HTMLDialogElement>()
</script>

<template>
  <figure class="lx-model-figure">
    <button type="button" class="lx-model-figure__open" aria-label="Enlarge the figure" @click="dialog?.showModal()">
      <ModelFigureSvg />
    </button>
    <figcaption>
      <b>Figure 1.</b> ObsSplat on two frames of a real clip, with the released weights. Once per input frame,
      RAFT estimates the flow in both directions, the encoder computes aligned features and the motion head gives
      every pixel a trajectory and a weight. For each output instant <i>t</i> + <i>τ</i> (here <i>τ</i> = 0.5), the
      two neighboring frames splat their observations onto the ×4 grid (shown: frame <i>t</i> alone, with gaps where
      it is occluded), set fusion forms an RGB base <i>B</i>, and the decoder adds a residual <i>R</i>. Frames from
      <i>Tears of Steel</i> (CC BY 3.0, Blender Foundation, mango.blender.org).
    </figcaption>
    <dialog ref="dialog" class="lx-model-figure__dialog" @click="dialog?.close()">
      <div class="lx-model-figure__sheet">
        <ModelFigureSvg />
      </div>
    </dialog>
  </figure>
</template>

<style scoped>
.lx-model-figure {
  margin: 28px 0 32px;
}

.lx-model-figure__open {
  display: block;
  width: 100%;
  padding: 0;
  border: 0;
  background: none;
  cursor: zoom-in;
}

figcaption {
  margin-top: 16px;
  font-size: 14px;
  line-height: 1.6;
  color: var(--vp-c-text-2);
}

figcaption b {
  color: var(--vp-c-text-1);
  font-weight: 600;
}

.lx-model-figure__dialog {
  width: 100vw;
  max-width: 100vw;
  height: 100vh;
  max-height: 100vh;
  margin: 0;
  padding: 24px;
  border: 0;
  background: transparent;
  cursor: zoom-out;
}

.lx-model-figure__dialog[open] {
  display: flex;
  align-items: center;
  justify-content: center;
}

.lx-model-figure__dialog::backdrop {
  background: rgba(0, 0, 0, 0.8);
}

.lx-model-figure__sheet {
  width: min(100%, 1400px);
  padding: 48px 40px 40px;
  border-radius: var(--lx-radius);
  background: var(--vp-c-bg);
}
</style>
