<script setup lang="ts">
import {computed, ref, shallowRef, useTemplateRef, watch} from 'vue';
import {api, ApiError, messageOf, post} from '../common/api';
import type {ActionName, ActionState, Job, PanelStatus} from '../common/panel-types';
import {plural} from '../common/format';
import {toast} from '../composables/toast';
import SpeedReviewDrive from './SpeedReviewDrive.vue';
import JobProgress from './JobProgress.vue';
import Segmented from './Segmented.vue';
import {clockOf, valueAt, type Series} from './drive-review';
import {jobOf} from './jobs';
import {MIN_BLOCK_NS, speedAt, speedIndex, type SpeedPoint, type SpeedRow} from './speed-review';
import {driveInterventionScope, goTo, tabDrive, tabIntervention} from './tabs';

type Choice = 'driver' | 'block' | 'skip' | 'auto';
interface Clip {
  event: string; route: string; kind: 'gas' | 'brake' | 'cancel'; at_ns: number; second: number; source: 'openpilot' | 'cruise';
  decision: Choice | 'pending'; start_ns: number | null; end_ns: number | null; kph: number | null;
  reviewer: string | null; revision: number; active: number;
}
interface Detail {
  span: [number, number]; revision: number; speed: SpeedPoint[]; owners: Series;
  vision: SpeedPoint[]; cruise: SpeedPoint[]; engaged?: Series; pre_roll_ns: number; post_roll_ns: number;
  automatic: Record<string, [number, number]>;
}
const props = defineProps<{readOnly: boolean; status?: PanelStatus | null; drives?: SpeedRow[]; driveQueue?: string}>();
const emit = defineEmits<{run: [name: ActionName, state: ActionState]; stop: [job: Job]; details: [job: Job]}>();
const labels = {gas: 'Accelerator', brake: 'Brake', cancel: 'Cancel'};
const decisions = {auto: 'Your speed · automatic', pending: 'No automatic target', driver: 'Adjusted interval', block: 'Speed block', skip: 'Excluded'};
const groups = [{key: 'all', label: 'All'}, {key: 'edited', label: 'Edited'}, {key: 'excluded', label: 'Excluded'}] as const;
const group = ref<'all' | 'edited' | 'excluded'>('all');
const edited = (c: Clip) => c.decision === 'driver' || c.decision === 'block';
const interval = (c: Clip) => c.start_ns === null || c.end_ns === null ? ''
  : `${clockOf(c.second + (c.start_ns - c.at_ns) / 1e9)}–${clockOf(c.second + (c.end_ns - c.at_ns) / 1e9)} · ${+((c.end_ns - c.start_ns) / 1e9).toFixed(1)} s`;
const clips = shallowRef<Clip[] | null>(null);
const error = ref('');
type Scope = 'all' | 'eligible' | 'not_scanned' | 'historical' | 'undated' | 'dashcam';
const scope = ref<Scope>('all');
const scopeNotes: Partial<Record<Scope, string>> = {
  historical: 'This drive was recorded before intervention review started. Only new assisted drives are reviewed.',
  undated: 'There is no GPS recording date for this drive yet.',
  not_scanned: 'Read the drive logs to check for interventions.',
  dashcam: 'This was a dashcam drive. Interventions are reviewed on assisted drives.',
};
const queueRoute = computed(() => props.driveQueue ?? (driveInterventionScope.value ? tabDrive.value : null));
let request = 0;
async function loadQueue(): Promise<void> {
  const id = ++request, route = queueRoute.value;
  try {
    const url = '/api/speed-review/interventions' + (route ? '?' + new URLSearchParams({drive: route}) : '');
    const answer = await api<{scope?: Scope; events: Clip[]}>(url);
    if (id !== request) return;
    if (!Array.isArray(answer.events)) throw new Error('Could not read the intervention list.');
    // A running server from before the drive filter returns the global queue. Never open another drive's clip here.
    clips.value = route ? answer.events.filter(c => c.route === route) : answer.events;
    scope.value = route && (!answer.scope || answer.scope === 'all') ? 'eligible' : answer.scope ?? 'all';
    error.value = '';
  } catch (e) { if (id === request) error.value = messageOf(e); }
}
watch(queueRoute, () => { clips.value = null; error.value = ''; void loadQueue(); }, {immediate: true});
const job = computed(() => jobOf(props.status ?? null, ['interventions']));
const action = computed(() => props.status?.actions.interventions);
watch(() => job.value && job.value.id + ':' + job.value.state, () => {
  // A short search may already be finished on the first status update after clicking Find.
  if (job.value && job.value.state !== 'running') void loadQueue();
});
const labelByRoute = computed(() => new Map((props.drives ?? []).map(d => [d.route, [d.when, d.title].filter(Boolean).join(' · ')])));
const filtered = computed(() => (clips.value ?? []).filter(c => group.value === 'all'
  || (group.value === 'edited' ? edited(c) : c.decision === 'skip')));
const selected = computed(() => (clips.value ?? []).filter(c => c.start_ns !== null && c.end_ns !== null));
const selectedSeconds = computed(() => Math.round(selected.value.reduce((n,c) => n + c.end_ns! - c.start_ns!, 0) / 1e9));
const batch = props.driveQueue ? 12 : 60;
const limit = ref(batch);
watch(group, () => { limit.value = batch; });
const clip = computed(() => clips.value?.find(c => c.route === tabDrive.value && c.event === tabIntervention.value) ?? null);
const allDrivesUrl = '/speed-review?intervention=queue';
const queueUrl = computed(() => queueRoute.value ? '/speed-review?' + new URLSearchParams({drive: queueRoute.value, intervention: 'queue'}) : allDrivesUrl);
const href = (c: Clip) => '/speed-review?' + new URLSearchParams({drive: c.route, intervention: c.event,
  ...(queueRoute.value ? {scope: 'drive'} : {})});
function next(): void {
  const rows = clips.value ?? [];
  const index = clip.value ? rows.indexOf(clip.value) : -1;
  const other = rows[index + 1];
  if (other) goTo('speedreview', '', other.route, other.event, !!queueRoute.value);
  else goTo('speedreview', '', queueRoute.value, 'queue');
}

const player = useTemplateRef<InstanceType<typeof SpeedReviewDrive>>('player');
const detail = shallowRef<Detail | null>(null);
const detailError = ref('');
const playerT0 = ref<number | null>(null);
const at = ref(0);
const ns = computed(() => Math.round((playerT0.value ?? 0) + at.value * 1e9));
const second = (t: number) => (t - (detail.value?.span[0] ?? 0)) / 1e9;
let generation = 0;
async function loadDrive(route: string | null): Promise<void> {
  const id = ++generation;
  detail.value = null;
  detailError.value = '';
  if (!route) return;
  try {
    const data = await api<Detail>('/api/speed-review/drives/' + encodeURIComponent(route) + '/interventions');
    if (!Array.isArray(data.span)) throw new Error('Could not read the recorded speeds.');
    if (generation === id) detail.value = data;
  } catch (e) { if (generation === id) detailError.value = messageOf(e); }
}
watch(() => clip.value?.route ?? null, route => { playerT0.value = null; at.value = 0; void loadDrive(route); }, {immediate: true});
const contextFrom = computed(() => clip.value && detail.value
  ? Math.max(0, Math.min(clip.value.second - detail.value.pre_roll_ns / 1e9, second(clip.value.start_ns ?? clip.value.at_ns))) : 0);
const automatic = computed(() => clip.value && detail.value?.automatic?.[clip.value.event]);
const playRange = computed(() => clip.value && detail.value
  ? [contextFrom.value, Math.min(second(detail.value.span[1]), Math.max(clip.value.second + detail.value.post_roll_ns / 1e9,
      second(clip.value.end_ns ?? clip.value.at_ns), second(automatic.value?.[1] ?? clip.value.at_ns)))] as const : null);
function follow(cursor: number, t0: number): void {
  playerT0.value = t0;
  at.value = cursor;
}
function syncRevision(revision: number): void {
  if (detail.value) detail.value = {...detail.value, revision};
}
const start = ref<number | null>(null);
const end = ref<number | null>(null);
const kph = ref<number | null>(null);
const correcting = ref(false);
const busy = ref(false);
const issue = ref('');
const writing = computed(() => !!detail.value && !props.readOnly && !busy.value);
const changed = computed(() => start.value !== clip.value?.start_ns || end.value !== clip.value?.end_ns);
const valid = computed(() => start.value !== null && end.value !== null && (!changed.value || end.value - start.value >= MIN_BLOCK_NS));
const dashboard = computed(() => speedAt(detail.value?.speed ?? [], ns.value));
const recorded = computed(() => speedAt(detail.value?.vision ?? [], ns.value));
const cruise = computed(() => speedAt(detail.value?.cruise ?? [], ns.value));
const owner = computed(() => valueAt(detail.value?.owners, ns.value));
const answer = computed(() => {
  const c = clip.value;
  if (!c || c.start_ns === null || c.end_ns === null || ns.value < c.start_ns || ns.value >= c.end_ns) return null;
  return c.decision === 'block' ? c.kph : owner.value === 'driver' ? dashboard.value : null;
});
// What the intervention did, from the logs: openpilot still engaged a second later is an override; otherwise it
// disengaged. "back" is when the machine holds the speed again (override) or openpilot is engaged again.
const effect = computed(() => {
  const c = clip.value, d = detail.value;
  if (!c || !d || !d.engaged) return null;
  const later = (series: Series, ok: (v: unknown) => boolean) => series.find(([t, v]) => t > c.at_ns && ok(v))?.[0] ?? null;
  const engaged = valueAt(d.engaged, c.at_ns + 1e9);
  if (engaged === undefined || engaged === null) return {type: 'unknown', back: null};
  if (engaged === true) {
    const handover = automatic.value?.[0];
    const back = handover === undefined ? null : d.owners.find(([t, v]) => t > handover && (v === 'openpilot' || v === 'cruise'))?.[0] ?? null;
    return {type: 'override', back};
  }
  return {type: 'disengage', back: later(d.engaged, v => v === true)};
});
const how = {gas: 'You pressed the accelerator', brake: 'You pressed the brake', cancel: 'You cancelled with the button'};
const effectText = computed(() => {
  const e = effect.value, c = clip.value;
  if (!e || !c) return '';
  const after = (t: number | null, what: string) => t === null ? 'No return to assisted driving recorded'
    : `${what} after ${Math.round((t - c.at_ns) / 1e9)} s (${clockOf(second(t))})`;
  if (e.type === 'override') return `Openpilot stayed engaged. ${after(e.back, 'It took the speed back')}.`;
  if (e.type === 'disengage') return `Openpilot disengaged. ${after(e.back, 'Engaged again')}.`;
  return `${how[c.kind]}. The log does not say whether openpilot stayed engaged.`;
});
const typeName = computed(() => labels[clip.value?.kind ?? 'gas'] + (effect.value?.type === 'override' ? ' · override'
  : effect.value?.type === 'disengage' ? ' · disengaged' : ''));
const ownerName = computed(() => owner.value === 'driver' ? 'Driver' : owner.value === 'openpilot' ? 'openpilot'
  : owner.value === 'cruise' ? 'Cruise' : 'Unknown');
const humanInterval = computed(() => {
  if (!detail.value || !valid.value || start.value === null || end.value === null) return false;
  const {owners, speed} = detail.value;
  return valueAt(owners, start.value) === 'driver' && speedAt(speed, start.value) !== null
    && !owners.some(([t,v]) => t > start.value! && t < end.value! && v !== 'driver')
    && !speed.some(([t,v]) => t > start.value! && t < end.value! && v === null);
});
watch([() => clip.value?.event, () => clip.value?.revision, () => tabDrive.value], () => {
  start.value = clip.value?.start_ns ?? null;
  end.value = clip.value?.end_ns ?? null;
  correcting.value = clip.value?.decision === 'block';
  kph.value = clip.value?.kph ?? null;
  issue.value = '';
}, {immediate: true});
let positioned = '';
watch([clip, detail, playerT0, player], () => {
  const c = clip.value, d = detail.value;
  if (!c || !d || playerT0.value !== d.span[0] || !player.value) { positioned = ''; return; }
  const key = c.route + '/' + c.event;
  if (positioned !== key) {
    positioned = key;
    player.value.pause();
    player.value.seek(contextFrom.value);
  }
}, {flush: 'post'});
function mark(which: 'start' | 'end'): void {
  if (!detail.value || playerT0.value !== detail.value.span[0]) return;
  player.value?.pause();
  const t = Math.min(detail.value.span[1], Math.max(detail.value.span[0], ns.value));
  if (which === 'start') start.value = t;
  else end.value = t;
  issue.value = '';
}
async function save(choice: Choice): Promise<void> {
  const c = clip.value, d = detail.value;
  if (!c || !d || !writing.value || ((choice === 'driver' || choice === 'block') && !valid.value)) return;
  busy.value = true;
  issue.value = '';
  const start_ns = choice === 'skip' ? null : start.value, end_ns = choice === 'skip' ? null : end.value;
  const speed = choice === 'block' ? kph.value : null;
  try {
    const answer = await post<{revision: number}>('/api/speed-review/drives/' + c.route + '/interventions', {
      event: c.event, decision: choice, start_ns, end_ns, kph: speed, base_revision: d.revision, event_revision: c.revision,
    });
    await loadQueue();
    if (tabDrive.value === c.route) detail.value = {...d, revision: answer.revision};
    toast(choice === 'skip' ? 'Excluded.' : choice === 'auto' ? 'Automatic interval restored.' : 'Correction saved.');
    if (tabDrive.value === c.route && tabIntervention.value === c.event) {
      await player.value?.read();
    }
  } catch (e) {
    if (e instanceof ApiError && e.status === 409) {
      await Promise.all([loadQueue(), loadDrive(tabDrive.value), player.value?.read()]);
    }
    issue.value = messageOf(e);
  } finally { busy.value = false; }
}

// Step curves break across missing log signals. Never substitute cruise for a missing vision proposal.
const curves = computed(() => ({speed: detail.value?.speed ?? [], vision: detail.value?.vision ?? [], cruise: detail.value?.cruise ?? []}));
const scale = computed(() => Object.values(curves.value).reduce((n, points) => points.reduce((m,p) => Math.max(m,p[1] ?? 0),n),50));
function path(points: SpeedPoint[], from: number, to: number, x: (v: number) => number, height: number): string {
  const t0 = detail.value?.span[0] ?? 0;
  let line = '', open = false;
  for (let i = Math.max(0, speedIndex(points, t0 + from * 1e9)); i < points.length; i++) {
    const [t, v] = points[i]!, time = second(t);
    if (time > to) break;
    const px = x(Math.max(from, time)).toFixed(1);
    if (open) line += 'H' + px;
    if (v !== null) {
      line += (open ? 'V' : 'M' + px + ',') + (height - 4 - (height - 22) * v / scale.value).toFixed(1);
    }
    open = v !== null;
  }
  return open ? line + 'H' + x(to).toFixed(1) : line;
}
</script>

<template>
  <section v-if="driveQueue || !tabDrive" :class="driveQueue ? 'iv-drive' : 'card sr-drives'" :aria-labelledby="driveQueue ? 'sr-card-title' : 'iv-title'">
    <div class="ds-head"><h3 v-if="driveQueue" id="sr-card-title">Interventions on this drive</h3><h2 v-else id="iv-title">Manual interventions</h2>
      <a v-if="driveQueue" class="link-button" :href="allDrivesUrl">All drives ›</a>
      <button v-else type="button" class="btn small" :disabled="!action?.allowed || readOnly || job?.state === 'running'"
              :title="action?.reason || 'Find pedal overrides and cancellations in the scanned logs'"
              @click="action && emit('run', 'interventions', action)">Find interventions</button></div>
    <JobProgress v-if="job && job.state !== 'ok'" :job="job" @details="emit('details', $event)" @stop="emit('stop', $event)"/>
    <p v-else-if="job" class="import-last">Search complete · <button class="link-button" @click="emit('details', job)">Details</button></p>
    <div v-if="!driveQueue || scope === 'eligible'" class="sr-cars"><Segmented v-model="group" :options="groups" label="Intervention status"/></div>
    <p v-if="selected.length" class="dr-hint">{{ plural(selected.length, 'clip') }} · {{ selectedSeconds }} s selected before the place split. Your speed is included automatically.</p>
    <p v-if="error" class="empty">{{ error }} <button class="link-button" @click="loadQueue">Try again</button></p>
    <p v-else-if="clips === null" class="empty">Loading interventions…</p>
    <p v-else-if="scopeNotes[scope]" class="dr-hint">{{ scopeNotes[scope] }}</p>
    <p v-else-if="!filtered.length" class="empty">{{ group === 'edited' ? 'No corrections.' : group === 'excluded' ? 'No exclusions.'
      : driveQueue ? 'No interventions on this drive.' : 'No interventions found on eligible assisted drives.' }}</p>
    <template v-else><p class="dr-hint">{{ plural(filtered.length, 'intervention') }}</p><ul class="rt-list">
      <li v-for="c in filtered.slice(0,limit)" :key="c.route+c.event" class="rt-drive">
        <a class="rt-open" :href="href(c)"><div class="rt-name"><strong>{{ labels[c.kind] }} · {{ clockOf(c.second) }}</strong>
           <span v-if="!driveQueue">{{ labelByRoute.get(c.route) || c.route }}</span></div>
          <p class="dr-drive-state">{{ c.source === 'openpilot' ? 'openpilot longitudinal' : 'Cruise' }} · {{ decisions[c.decision] }}
            <template v-if="interval(c)"> · {{ interval(c) }}</template></p>
          <span class="data-chev rt-go" aria-hidden="true">›</span></a></li></ul>
       <button v-if="filtered.length > limit" type="button" class="btn small" @click="limit += batch">Show more</button></template>
  </section>
  <section v-else-if="!clip || detailError" class="card">
    <a class="link-button" :href="queueUrl">‹ Interventions</a>
    <p>{{ detailError || error || (clips === null ? 'Loading…' : 'This intervention is no longer in the queue.') }}</p>
  </section>
  <SpeedReviewDrive v-else :key="clip.route + clip.event" ref="player" :route="clip.route" :read-only="readOnly"
                    :intervention="clip.event" :queue-route="queueRoute" :intervention-answer="answer" :play-range="playRange"
                    @time="follow" @revision="syncRevision">
    <template #intervention-lane="{from,to,x,w,width,plot}"><g v-if="detail && playRange">
        <rect v-if="playRange[1]>from && contextFrom<to" class="sr-held" :x="x(Math.max(from,contextFrom))" y="1"
              :width="w(Math.max(from,contextFrom),Math.min(to,playRange[1]))" :height="plot-1"/>
        <rect v-if="clip.start_ns !== null && clip.end_ns !== null && second(clip.end_ns)>from && second(clip.start_ns)<to"
              :x="x(Math.max(from,second(clip.start_ns)))" y="1" :height="plot-1" fill="#34c759" fill-opacity=".35"
              :width="w(Math.max(from,second(clip.start_ns)),Math.min(to,second(clip.end_ns)))"/>
        <rect v-if="valid && changed && start !== null && end !== null && second(end)>from && second(start)<to"
              :x="x(Math.max(from,second(start)))" y="1" :width="w(Math.max(from,second(start)),Math.min(to,second(end)))"
              :height="plot-1" class="sr-block-new"/>
        <path v-for="(points, key) in curves" :key="key" :class="['rg-line','iv-'+key]" :d="path(points,from,to,x,plot)"/>
        <line v-if="second(clip.at_ns)>=from && second(clip.at_ns)<=to" stroke="#ff9500" stroke-width="3" y1="0" :y2="plot"
              :x1="x(second(clip.at_ns))" :x2="x(second(clip.at_ns))"/>
        <text v-if="second(clip.at_ns)>=from && second(clip.at_ns)<=to" :x="Math.min(width-140,x(second(clip.at_ns))+4)" y="12" font-size="11"
              fill="currentColor">{{ typeName }}</text>
        <template v-if="effect?.back && second(effect.back)>=from && second(effect.back)<=to">
          <line class="sr-block-start" y1="0" :y2="plot" opacity="0.45" :x1="x(second(effect.back))" :x2="x(second(effect.back))"/>
          <text :x="Math.min(width-80,x(second(effect.back))+4)" :y="plot-3" font-size="10" fill="currentColor" opacity="0.7">
            {{ effect.type === 'override' ? 'openpilot back' : 'engaged again' }}</text></template>
      </g></template>
    <template #intervention-side>
      <h3 id="iv-event">{{ typeName }} · {{ clockOf(clip.second) }}</h3>
      <p class="dr-hint"><strong>{{ decisions[clip.decision] }}</strong> {{ interval(clip) }}
        <template v-if="clip.kph !== null"> · {{ clip.kph }} km/h</template></p>
      <p class="dr-hint">Grey: context · Orange: intervention · Green: selected for the brain</p>
      <p v-if="effectText" class="dr-hint">{{ effectText }}</p>
      <p v-if="edited(clip) || clip.decision === 'skip'" class="dr-hint">Edited by {{ clip.reviewer }}.
        <template v-if="!clip.active">Not found in the latest scan; your review is kept.</template></p>
      <div class="iv-values"><span>Your speed <b>{{ dashboard ?? '–' }}</b></span>
        <span>Vision proposal <b>{{ recorded ?? '–' }}</b></span><span>Cruise set <b>{{ cruise ?? '–' }}</b></span></div>
      <p class="dr-hint">km/h · Speed controlled by: {{ ownerName }}</p>
      <div class="sr-tools"><button class="link-button" @click="player?.seek(clip.second)">Go to intervention</button>
        <button class="link-button" :disabled="busy" @click="next">Next intervention ›</button></div>
      <div class="sr-tools">
        <button v-if="clip.decision !== 'skip'" type="button" class="btn small" :disabled="!writing" @click="save('skip')">Exclude clip</button>
        <button v-if="clip.active && automatic && clip.decision !== 'auto'" type="button" class="btn small" :disabled="!writing" @click="save('auto')">Restore automatic</button>
      </div>
      <details v-if="!readOnly" class="dr-more"><summary>Edit interval or speed</summary>
      <div class="sr-new">
        <div class="sr-tools"><button class="btn small" :disabled="!writing" @click="mark('start')">From here · {{ start === null ? '–' : clockOf(second(start)) }}</button>
          <button class="btn small" :disabled="!writing" @click="mark('end')">To here · {{ end === null ? '–' : clockOf(second(end)) }}</button></div>
        <p v-if="start !== null && end !== null && !valid" class="dr-hint">Choose an end at least one second after the start.</p>
        <p v-else-if="valid && !humanInterval" class="dr-hint">Part of this interval is machine-controlled or unknown. Adjust it or set a speed block.</p>
        <button v-if="changed || clip.decision === 'block'" type="button" class="btn primary" :disabled="!writing || !humanInterval" @click="save('driver')">Use my speed</button>
        <button v-if="!correcting" type="button" class="btn small" :disabled="!writing || !valid"
                @click="correcting = true; kph = dashboard">Correct with a block</button>
        <label v-else>Block speed (km/h)
          <input v-model.number="kph" class="sr-kph-value" type="number" min="1" max="200" step="1" :disabled="!writing">
          <button type="button" class="btn" :disabled="!writing || !valid || !Number.isInteger(kph) || !kph || kph<1 || kph>200"
                  @click="save('block')">Save speed block</button></label>
      </div></details>
      <p v-if="issue" role="alert" class="dr-hint">{{ issue }}</p>
    </template>
  </SpeedReviewDrive>
</template>
