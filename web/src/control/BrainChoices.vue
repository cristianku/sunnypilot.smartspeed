<script setup lang="ts">
// The choices of the brain's training (brain-choices.ts) in one short row, in Train › Brain above its flow (which follows
// them) and in its step of Train › Pipeline: the heads only the training has and the map's limit as an input (#85) as
// switches that light up when on, the
// picture's features as Mean or Grid, the number in force as a Bell or on its Class (#104), the encoder Frozen or with its
// Last stage tuned (#165), its seeds as Three or One, and
// its drives (every dashcam drive or those of an
// earlier brain run, runs: BrainLabels.same_drives; no choice while there is none); at its end Save as default and All
// to default (#161), shown only when they would change something.
import {BALANCE_OPTIONS, ENCODER_OPTIONS, KEEP_OPTIONS, NUMBER_PATH_OPTIONS, POOL_OPTIONS, SEEDS_OPTIONS, SPEED_TOLERANCE_PCT, STAND_OPTIONS,
  type BrainChoice} from './brain-choices';
import type {BrainRouteRun} from '../common/panel-types';
import Segmented from './Segmented.vue';

const props = defineProps<{choices: BrainChoice; id: string; runs?: readonly BrainRouteRun[]}>();
type Switch = 'works' | 'road' | 'types' | 'applicability' | 'map' | 'futureSpeed' | 'speedTolerance';
const SWITCHES: {key: Switch; label: string; title: string}[] = [
  {key: 'works', label: 'Roadworks', title: 'The brain also learns the roadworks on the road, a head only the training has'},
  {key: 'road', label: 'Road conditions', title: 'The brain also learns the events and kinds of road you mark in Speed Review, including junction passages and people or vehicles crossing our path. Off: none of these marks are used.'},
  {key: 'types', label: 'Road type (map)', title: 'The brain also learns the road type of the map (motorway, rural, town…), corrected in Speed review; only the seconds that have one count'},
  {key: 'applicability', label: 'Applicability', title: 'The brain also learns whose road a speed sign is of, ours or another, from the boxes you reviewed in Sign review: a head only the training has for now, measured only against your reviews. Off: no such head'},
  {key: 'futureSpeed', label: 'Predict speed changes (2 s / 4 s)', title: 'In training, learn how much your speed changes in 2 and 4 seconds. The car still receives only the set speed for now.'},
  {key: 'speedTolerance', label: `Speed tolerance (${SPEED_TOLERANCE_PCT}%)`, title: 'Only the symmetric percentage error outside the band counts for moving speeds. Standstill still means 0.'},
  // An input, not a head: off unless turned on (#85). The one brain that reads the map.
  {key: 'map', label: 'Map’s limit', title: 'The limit the comma’s map had goes into the brain as one more input (80 % of your drives’ time has one). Off: the brain never reads the map, as until now. On the car such a brain reads the map’s limit too'},
];
function flip(key: Switch): void {
  props.choices[key] = props.choices[key] === 'on' ? 'off' : 'on';
}
</script>

<template>
  <div class="bc" :id="id + '-choices'" role="group" aria-label="What the next training of the brain learns">
    <button v-for="item in SWITCHES" :key="item.key" type="button" class="bc-switch" :aria-pressed="choices[item.key] === 'on'"
            :title="item.title" @click="flip(item.key)">{{ item.label }}</button>
    <span class="bc-pick" :title="choices.note"><span>Features</span>
      <Segmented v-model="choices.pool" :options="POOL_OPTIONS" label="The picture’s features: Grid keeps where things are, Mean only what is in it"/></span>
    <span class="bc-pick" :title="choices.numberNote"><span>Number</span>
      <Segmented v-model="choices.numberPath" :options="NUMBER_PATH_OPTIONS" label="The number in force: Bell, as a bell around it; Class, on its class alone"/></span>
    <span class="bc-pick" title="Best on validation keeps the epoch with the lowest relative speed error averaged by place. If all answers are below 10 km/h, it uses km/h error instead."><span>Keep</span>
      <Segmented v-model="choices.keep" :options="KEEP_OPTIONS" label="Keep: best on validation or last epoch"/></span>
    <span class="bc-pick" title="Give rare combinations of sign state, road type and lead car more weight in the speed loss."><span>Balance</span>
      <Segmented v-model="choices.balance" :options="BALANCE_OPTIONS" label="Balance: off or by situation"/></span>
    <span class="bc-pick" :title="choices.standNote"><span>Stand still</span>
      <Segmented v-model="choices.stand" :options="STAND_OPTIONS" label="Stand still: off, or 0 km/h where the car stood"/></span>
    <span class="bc-pick" :title="choices.encoderNote"><span>Encoder</span>
      <Segmented v-model="choices.encoder" :options="ENCODER_OPTIONS" label="The picture encoder: frozen, or its last stage learns too"/></span>
    <span class="bc-pick" :title="choices.seedsNote"><span>Seeds</span>
      <Segmented v-model="choices.seeds" :options="SEEDS_OPTIONS" label="The seeds: seed 0 alone, or three to compare in Models"/></span>
    <label class="bc-pick" title="Epochs per seed for this run (1–200). Leave empty to use Brain › Settings."><span>Epochs</span>
      <input class="bc-epochs" :id="id + '-epochs'" type="text" inputmode="numeric" v-model.trim="choices.epochs"
             :placeholder="choices.savedEpochs?.toString() ?? 'Default'" :aria-invalid="Boolean(choices.invalid)"/>
    </label>
    <label v-if="runs?.length" class="bc-pick" :title="choices.drivesNote"><span>Drives</span>
      <select v-model="choices.routesFrom" :id="id + '-drives'">
        <option value="">Dashcam drives and automatic interventions</option>
        <option v-for="run in runs" :key="run.run" :value="run.run">Same drives as {{ run.run }} ({{ run.drives }})</option>
      </select></label>
    <!-- #161: the choices the page opens with, as the Settings below are kept for the next training. -->
    <span v-if="choices.unsaved || choices.custom" class="bc-pick">
      <button v-if="choices.unsaved" type="button" class="link-button" :id="id + '-save-default'" :disabled="choices.saving"
              :title="'Open Train › Brain with these choices from now on. ' + choices.savedNote" @click="choices.saveDefault()">Save as default</button>
      <button v-if="choices.custom" type="button" class="link-button" :id="id + '-all-default'" :disabled="choices.saving"
              title="Back to the built-in choices, on screen and saved" @click="choices.allToDefault()">All to default</button></span>
  </div>
</template>
