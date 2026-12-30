<script setup lang="ts">
import {computed, ref, watch} from 'vue';
import {api, messageOf} from '../common/api';
import {isoWhen, plural} from '../common/format';
import type {ActionOptions, ActionState, Job, PanelStatus} from '../common/panel-types';
import PickerSheet, {type PickerOption} from '../components/PickerSheet.vue';
import {readLocal, writeLocal} from '../review/dom';
import ActionList from './ActionList.vue';
import JobProgress from './JobProgress.vue';
import Segmented from './Segmented.vue';
import {JOB_STATE, startedWhen} from './jobs';

type Task = 'tune' | 'distill';
type Action = 'prepare_big_model' | 'train_big_model';
interface Brain {
  key: string; in_use: boolean; speeds: string | null; segments: number;
}
interface Result {
  key: string; title: string; task: Task; steps: number; loss: number; finished: string; source: string; batch: number;
  brain: string; speeds: string; student_base: string;
}
interface Inventory {
  sources: (PickerOption & {url: string})[];
  students: PickerOption[];
  brains: Brain[];
  segments: number;
  runs: Result[];
}
const props = defineProps<{status: PanelStatus | null; job: Job | null}>();
const emit = defineEmits<{run: [name: Action, state: ActionState, options: ActionOptions]; stop: [job: Job]; details: [job: Job]}>();
const tasks = [{key: 'tune', label: 'Fine-tune'}, {key: 'distill', label: 'Distill'}] as const;
const batches = ['1', '2', '4', '8'].map(key => ({key, label: key}));
const task = ref<Task>('tune');
const batch = ref('4');
const steps = ref('1000');
const storageKey = 'nnslr-big-model-checkpoint';
const selected = ref(readLocal(storageKey, ''));
const student = ref(readLocal('nnslr-big-model-student', ''));
const brain = ref('');
const inventory = ref<Inventory | null>(null);
const teacher = computed(() => inventory.value?.brains.find(item => item.key === brain.value));
const brains = computed(() => (inventory.value?.brains ?? []).map(item => ({
  key: item.key, title: item.key, badge: item.in_use ? 'In use' : undefined,
  sub: item.speeds ? `Speeds ready · ${plural(item.segments, 'segment')}` : 'Speeds not prepared yet',
})));
const error = ref('');
const running = computed(() => props.job?.state === 'running');
const sourceUrl = computed(() => inventory.value?.sources.find(row => row.key === selected.value)?.url);
function studentName(base: string): string {
  return inventory.value?.students.find(row => row.key === base)?.title.split(/ · | \(/)[0] ?? 'ConvNeXt Pico';
}
const chosenBase = computed(() => inventory.value?.runs.find(run => run.key === student.value)?.student_base ?? student.value);
const small = computed(() => chosenBase.value !== 'fresh');
function previous(kind: Task): PickerOption[] {
  return (inventory.value?.runs ?? []).filter(run => run.task === kind).map(run => ({
    key: run.key, title: (kind === 'tune' ? run.title.split(' · ')[0] : studentName(run.student_base)) + ' · ' + isoWhen(run.finished),
    sub: (kind === 'distill' ? `From ${run.title.split(' · ')[0]} · ` : '') + plural(run.steps, 'step') + ' · ' + run.brain,
    badge: kind === 'tune' ? 'Fine-tuned' : 'Student',
  }));
}
const models = computed(() => [...previous('tune'), ...(inventory.value?.sources ?? [])]);
const students = computed(() => [
  ...(inventory.value?.students ?? []).map(row => ({
    ...row, short: studentName(row.key), badge: 'comma.ai', sub: 'Original Small Model · ONNX',
  })),
  {key: 'fresh', title: 'New student', sub: 'ConvNeXt Pico · ImageNet'},
  ...previous('distill'),
]);
watch(selected, key => writeLocal(storageKey, key));
watch(student, key => writeLocal('nnslr-big-model-student', key));
async function load(): Promise<void> {
  error.value = '';
  try {
    const loaded = await api<Inventory>('/api/panel/big-model');
    if (!loaded.brains || !loaded.students) throw new Error('Reload after the Smart Speed service update.');
    inventory.value = loaded;
    if (!brain.value) brain.value = loaded.brains[0]?.key ?? '';
    if (brain.value && !teacher.value) {
      brain.value = '';
      error.value = 'The selected Brain is no longer available. Reload to choose another.';
    }
    if (!selected.value) selected.value = inventory.value.sources[0]!.key;
    if (!models.value.some(row => row.key === selected.value)) {
      selected.value = '';
      error.value = 'The selected model is no longer available. Reload to choose another.';
    }
    if (!student.value) student.value = students.value[0]!.key;
    if (!students.value.some(row => row.key === student.value)) {
      student.value = '';
      error.value = 'The selected student is no longer available. Reload to choose another.';
    }
  } catch (e) {
    error.value = messageOf(e);
  }
}
watch(running, active => { if (!active) void load(); }, {immediate: true});

const invalid = computed(() => !/^[1-9]\d{0,5}$/.test(steps.value) || Number(steps.value) > 100000);
const actions = computed(() => {
  const state = props.status?.actions.train_big_model;
  const prepare = props.status?.actions.prepare_big_model;
  if (!state || !prepare || !props.status) return null;
  const missing = !teacher.value ? 'Train Smart Speed in the Brain tab first' : !inventory.value?.segments
    ? 'Read the logs and localize dashcam drives with both camera recordings first' : '';
  const preparation = missing || prepare.reason;
  const reason = missing || (!teacher.value?.speeds ? 'Prepare Smart Speed targets first' :
    invalid.value ? 'Choose 1 to 100,000 steps' : state.reason);
  const model = models.value.find(row => row.key === selected.value)?.title;
  const label = task.value === 'tune' ? `Fine-tune ${model}` : `Distill ${studentName(chosenBase.value)} from ${model}`;
  return {...props.status.actions, train_big_model: {label, allowed: state.allowed && !reason, reason},
    prepare_big_model: {...prepare, reason: preparation, allowed: prepare.allowed && !preparation}};
});
function start(state: ActionState): void {
  if (!teacher.value?.speeds || !state.allowed) return;
  emit('run', 'train_big_model', state, {big_brain: brain.value, big_speeds: teacher.value.speeds,
    big_source: selected.value, big_task: task.value, big_steps: steps.value,
    big_batch: batch.value, big_student: task.value === 'distill' ? student.value : 'fresh'});
}
function prepare(state: ActionState): void {
  if (teacher.value && state.allowed) emit('run', 'prepare_big_model', state, {big_brain: brain.value});
}
function useResult(run: Result): void {
  brain.value = run.brain;
  task.value = run.task;
  selected.value = run.task === 'tune' ? run.key : run.source;
  if (run.task === 'distill') student.value = run.key;
  batch.value = String(run.batch);
  steps.value = String(run.steps);
}
</script>

<template>
  <section class="card role-card train-section" id="train-big-model" data-role="big-model">
    <p class="role-what">Train Smart Speed in Brain first. Its chosen speeds teach the driving model when to accelerate or slow down.</p>
    <div class="train-slot">
      <JobProgress v-if="job && (running || job.state === 'failed')" :job="job"
                   @details="emit('details', $event)" @stop="emit('stop', $event)"/>
      <template v-if="!running">
        <p v-if="error" class="latest-none">{{ error }} <button class="link-button" @click="load">Try again</button></p>
        <p v-else-if="!inventory" class="latest-none">Checking models and dashcam drives…</p>
        <template v-else>
          <p v-if="!brains.length" class="latest-none">No trained Smart Speed Brain available. Choose Brain above to train one.</p>
          <div v-else class="cls-start">
            <PickerSheet v-model="brain" :options="brains" label="Smart Speed · speed teacher" id="train-big-model-brain"/>
            <PickerSheet v-model="selected" :options="models" :label="task === 'tune' ? 'Start from' : 'Driving teacher'" id="train-big-model-start"/>
          </div>
          <template v-if="teacher">
          <div class="seg-row"><Segmented v-model="task" :options="tasks" label="Training method"/>
            <label class="bc-pick"><span>Steps</span>
              <input id="train-big-model-steps" class="bc-epochs" type="text" inputmode="numeric" v-model.trim="steps"
                     :aria-invalid="invalid"/></label>
            <span class="bc-pick"><span>Batch size</span><Segmented v-model="batch" :options="batches" label="Batch size"/></span>
          </div>
          <div v-if="task === 'distill'" class="cls-start">
            <PickerSheet v-model="student" :options="students" label="Student · start from" id="train-big-model-student"/>
          </div>
          <p class="ts-from">Smart Speed at 4 Hz · 9 steps at 5 Hz from both cameras.
            <button v-if="teacher.speeds && actions" class="link-button" :disabled="!actions.prepare_big_model.allowed"
                    :title="actions.prepare_big_model.reason || 'Replay this Brain again'"
                    @click="prepare(actions.prepare_big_model)">Refresh speeds</button>
          </p>
          <ActionList v-if="!teacher.speeds" :actions="actions" :items="[['prepare_big_model',
            `Replay this Brain on its drives from the ${plural(inventory.segments, 'localized dashcam segment')}.`]]"
                      @run="(_, state) => prepare(state)"/>
          <ActionList v-else :actions="actions" :items="[['train_big_model', task === 'tune'
            ? 'Follow Smart Speed with vision frozen. Save a new ONNX.' : small
              ? 'Train the Small Model’s vision and driving policies. Save a new ONNX.'
              : 'Learn from Smart Speed and the driving teacher. Save PyTorch weights.']]"
            @run="(_, state) => start(state)"/>
          </template>
          <p v-if="job && job.state !== 'failed'" class="last-line">Last: {{ job.label }} · {{ startedWhen(job) }} · {{ JOB_STATE[job.state][0] }} ·
            <button class="link-button" @click="emit('details', job)">Details</button></p>
          <a v-if="sourceUrl" class="latest-row latest-link" :href="sourceUrl" target="_blank" rel="noopener noreferrer">
            <span class="latest-what latest-name">View ONNX on Hugging Face</span><span class="latest-chev" aria-hidden="true">↗</span>
          </a>
          <details v-if="inventory.runs.length" class="latest-row">
            <summary><span class="latest-what latest-name">Finished runs · {{ inventory.runs.length }}</span>
              <span class="latest-chev" aria-hidden="true">›</span></summary>
            <ul class="model-list">
              <li v-for="run in inventory.runs" :key="run.key" class="model-head">
                <span class="latest-what"><span class="latest-name">{{ run.task === 'tune' ? 'Fine-tuned' : `${studentName(run.student_base)} from` }} {{ run.title.split(' · ')[0] }}</span>
                  <span class="latest-text">{{ isoWhen(run.finished) }} · {{ run.brain }} · {{ plural(run.steps, 'step') }} · batch {{ run.batch }} · last loss {{ run.loss.toPrecision(4) }}</span></span>
                <button class="btn small" :disabled="!inventory.brains.some(b => b.key === run.brain && b.speeds === run.speeds)
                  || (run.task === 'distill' && !models.some(m => m.key === run.source))"
                        @click="useResult(run)">Use weights</button>
              </li>
            </ul>
          </details>
        </template>
      </template>
    </div>
  </section>
</template>
