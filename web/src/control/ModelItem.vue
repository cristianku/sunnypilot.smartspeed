<script setup lang="ts">
// One trained version of a role: its run, what it is and when its weights were saved, the headline numbers that judge
// that role side by side (MetricTiles: the cutter: the speed signs and every sign found at a low score, as on Evaluate,
// then by width, boxes per frame, time per frame; the
// classifier: the speed signs and every sign read right on the test, and for the classifier with “not a sign” the “not a sign” crops it rejects and
// the chain end to end at the cutter's score, the speed signs found and read right and the false boxes per frame that
// survive it; the decider: the "Another" road found, on validation and test; the brain: the test frames it says right),
// the button that puts it in use and the link to its run on Evaluate. “Use this one” only on a version the server lets be chosen (version.selectable: finished,
// and for the cutter a SignNet at the car's band; an old Detector is kept to compare), else why not in a small note.
// A SignNet (the cutter the comma runs) has its own details and, next to “Use this one”, “Try on the comma now”
// (scripts/try_on_comma.sh: copied straight onto the comma until its next software update). The car gets the networks
// in use with Publish, on the Publish tab (CarPublishSection.vue).
// “On the car”: one of the networks the comma downloads; “Trying on the comma”: the one copied there now.
import {computed} from 'vue';
import {isoWhen, thousands} from '../common/format';
import type {BrainSituationErrors, DeciderNumbers, ModelVersion} from '../common/panel-types';
import {PARTITION_LABEL, pct} from './evaluate';
import {ROLE_TEXT, brainBand, epochText, evaluateHref, metricsOf, openRun, perFrame, sizeText, type CarState, type Metric} from './models';
import MetricTiles from './MetricTiles.vue';

const props = defineProps<{version: ModelVersion; roleLabel: string; score: number; readOnly: boolean; busy: string | null;
  car?: CarState | null}>();
const emit = defineEmits<{use: [version: ModelVersion]; try: [version: ModelVersion]; replay: [version: ModelVersion]}>();

const cutter = computed(() => props.version.role === 'cutter' ? props.version : null);
const signnet = computed(() => cutter.value?.kind === 'signnet');
/** A SignNet the comma can run (its band and grid): only it can be tried on or published to the car. */
const forCar = computed(() => signnet.value && cutter.value?.fits_the_car !== false);
const classifier = computed(() => props.version.role === 'classifier' ? props.version : null);
const decider = computed(() => props.version.role === 'decider' ? props.version : null);
const brain = computed(() => props.version.role === 'brain' ? props.version : null);
/** The situation measure on test: of its training (since 18 Nov 2026), else of its replay (Models › brain › Replay). */
const situation = computed(() => brain.value?.situation?.test ?? brain.value?.replay?.test?.situation ?? null);
const replayTest = computed(() => brain.value?.replay?.test ?? null);
const relativeError = computed(() => situation.value?.mean_relative_error_by_place_pct ?? replayTest.value?.situation.mean_relative_error_by_place_pct);
const lowSpeedError = computed(() => situation.value?.low_speed_mean_error_kph ?? replayTest.value?.situation.low_speed_mean_error_kph);
/** Around the entries of ramps and merges on test: the brain's speed minus yours, in km/h. */
function entryText(kind: string): string {
  const found = situation.value?.entries?.[kind];
  if (!found) return '';
  const sign = (value: number | null | undefined): string => value == null ? '–' : (value > 0 ? '+' : '') + value.toFixed(1);
  return `${found.entries} entries: ${sign(found.before)} before, ${sign(found['first 10 s'])} first 10 s, ${sign(found.after)} after`;
}
function situationError(found: BrainSituationErrors | null | undefined): string {
  if (!found) return '–';
  const typed = found.type_baseline_mean_error_kph == null ? '' : `, ${found.type_baseline_mean_error_kph.toFixed(1)} by road type`;
  return `${found.mean_error_kph.toFixed(1)} vs ${found.baseline_mean_error_kph.toFixed(1)}${typed} km/h`;
}
/** Whose road a sign is of (#89, #90), of a brain measured on it: on each partition with a reviewed sign, how many signs
 * of another road its head finds, and how many of ours it calls another's. Only against the reviews. */
const anotherRoad = computed(() => {
  const found = brain.value?.applicability;
  if (!found) return null;
  const parts = ([['test', found.test], ['validation', found.validation]] as const)
    .filter(([, numbers]) => numbers && (numbers.ours ?? 0) + (numbers.another ?? 0) > 0);
  if (!parts.length) return null;
  const head = found.learned ? parts.filter(([, numbers]) => numbers!.head)
    .map(([name, numbers]) => `${name} ${numbers!.head!.found ?? 0} of ${numbers!.another ?? 0}, ${numbers!.head!.wrong ?? 0} wrong`)
    .join(' · ') : '';
  return {head, signs: parts.map(([name, numbers]) => `${name} ${(numbers!.ours ?? 0) + (numbers!.another ?? 0)}`).join(', ')};
});
/** The earlier run a SignNet, an applicability variant or a brain went on from (Train › Start from). */
const networkStart = computed(() => props.version.role === 'cutter' || props.version.role === 'decider'
  || props.version.role === 'brain' ? props.version.start ?? null : null);
/** What follows “Went on from …” when the start, or a network before it, learnt on another split. A SignNet and an
 * applicability variant (#104): the validation rows those networks trained on, which may flatter it, and where its best
 * epoch was chosen; a run trained before they were counted only says there may be some. The test areas are pinned: the
 * test has none, unless its training counted some. A lineage that could not be followed to its end is said whether an
 * ancestor of another split is known or not: nothing was counted then, on the validation or on the test. A brain: its
 * test may hold frames the start saw. */
const startWarning = computed((): string => {
  const another = networkStart.value?.another_split === true;
  const version = cutter.value ?? decider.value;
  if (!version) return another ? ': trained on another split, so this test is not fair' : '';
  const lineage = version.lineage ?? null;
  const unit = lineage?.counted ?? (cutter.value ? 'frames' : 'rows');
  const unknown = lineage !== null && !lineage.complete;
  if (!another) {
    return unknown ? '. Its lineage is not known in full: its validation may hold ' + unit
      + ' an earlier network trained on; the test should not, its areas are pinned' : '';
  }
  const counts = lineage?.validation ?? null;
  if (!counts) {
    return '. A network it descends from learnt on another split: its validation may hold ' + unit
      + ' that network trained on, which would flatter it; the test ' + (unknown
        ? 'should not, its areas are pinned (its lineage is not known in full)' : 'does not, its areas are pinned');
  }
  const onTest = lineage?.test?.trained_on ?? 0;
  if (!counts.trained_on) {
    return '. A network it descends from learnt on another split, but none of its validation ' + unit + ' were train '
      + unit + ' for it; ' + (onTest > 0 ? thousands(onTest) + ' of its test ' + unit + ' were, so this test is not fair'
        : 'none of its test ' + unit + ' were either');
  }
  return '. ' + thousands(counts.trained_on) + ' of its ' + thousands(counts.all ?? 0) + ' validation ' + unit
    + ' were train ' + unit + ' for a network it descends from, and may flatter it: its best epoch was chosen on '
    + (lineage?.best_epoch_on === 'clean_validation' ? 'the other ' + thousands(counts.clean ?? 0)
      : 'them all' + (lineage?.why ? ' (' + lineage.why + ')' : '')) + '; '
    + (onTest > 0 ? thousands(onTest) + ' of its test ' + unit + ' were as well, so this test is not fair'
      : 'none of its test ' + unit + ' were');
});
/** The cutter's numbers: on the test, else on validation (a size compared before its test was measured). */
const cut = computed(() => cutter.value?.test ?? cutter.value?.validation ?? null);
const cutterMetrics = computed((): Metric[] => cutter.value ? metricsOf(cutter.value) : []);
const cutterCaption = computed(() => cut.value === null ? ''
  : 'Found on the ' + (PARTITION_LABEL[cut.value.partition] ?? cut.value.partition).toLowerCase() + ' at score ' + (cut.value.score_threshold ?? '–')
    + (signnet.value ? ', as the car reads them (its best ' + (cut.value.car?.max_boxes ?? 5) + ' boxes of each frame of score '
      + (cut.value.car?.score_threshold ?? 0.3) + ' or more)' : '')
    + ', and in the ' + (cut.value.budget?.boxes ?? 5) + ' best boxes of each frame at any score'
    + (signnet.value && cut.value.car_centre ? '. As the car reads them, a box counts when it sits on the sign (its centre on '
      + 'it, half to twice its size); in small, the strict count at IoU 0.5' : ''));
const evaluated = computed(() => cut.value !== null || (classifier.value?.test ?? null) !== null || (classifier.value?.chain ?? null) !== null
  || decider.value?.validation != null || decider.value?.test != null || brain.value?.test != null);
const epoch = computed(() => epochText(props.version.best_epoch, props.version.epochs_run ?? props.version.epochs));
/** The classifier with “not a sign” (classifier:<run>/classifier); an old reader has none of its numbers. */
const rejects = computed(() => classifier.value?.class_scheme !== undefined);
const chain = computed(() => classifier.value?.chain ?? null);
const oldChain = computed(() => classifier.value?.chain_old_reader ?? null);
const classifierMetrics = computed((): Metric[] => classifier.value ? metricsOf(classifier.value) : []);
/** It can be put in use: the server says so (an older server: finished, and not a SignNet). */
const selectable = computed(() => props.version.selectable ?? (props.version.finished && !signnet.value));
/** Why not, in a few words, in place of the button (nothing on the one in use, nor on one still training: its pill
 * and its line say so). */
const notSelectable = computed((): string => props.version.in_use || selectable.value || !props.version.finished ? ''
  : props.version.not_selectable_reason ?? '');

/** Try on the comma now: on a SignNet neither on the car nor on trial there already. */
const onTrial = computed(() => signnet.value && props.car?.onTrial === props.version.run);
const triable = computed(() => forCar.value && !props.version.on_car && !onTrial.value);
const trying = computed(() => props.car?.trying === props.version.run);
/** Why “Try on the comma now” is off, as its title. */
const tryBlocked = computed((): string => {
  if (props.readOnly) return 'Read-only: the buttons are turned off on this server.';
  if (!props.version.finished) return 'Its training has not finished: its weights may still change.';
  if (props.car?.trying != null) return 'Networks are being copied onto the comma now.';
  if (props.car?.sending != null) return 'The networks are being published to the car now.';
  const state = props.car?.tryState ?? null;
  if (state === null || state === undefined) return 'Trying on the comma is not available on this server.';
  return state.allowed ? '' : state.reason.charAt(0).toUpperCase() + state.reason.slice(1) + '.';
});
const DECIDER_ROWS: {key: keyof DeciderNumbers; label: string; title: string}[] = [
  {key: 'other_road_recall', label: '“Another” found', title: 'Share of the signs for another road it calls “Another” (recall)'},
  {key: 'other_road_precision', label: '“Another” right', title: 'Share of its “Another” answers that are right (precision)'},
  {key: 'macro_f1', label: 'Macro-F1', title: 'Ours, Another and Unclear weighted alike'},
  {key: 'abstain_rate', label: 'Abstains', title: 'Share of the signs it leaves undecided'},
  {key: 'reading_accuracy', label: 'Reading', title: 'Share of the boxes it reads right'},
];
/** A cell of the decider's table; "Another" found on a partition without such a sign is "no case" (its precision
 * there still counts the wrong "Another" answers). */
function deciderCell(numbers: DeciderNumbers | null, key: keyof DeciderNumbers): string {
  if (numbers === null) return '–';
  if (key === 'other_road_recall' && numbers.other_road_support === 0) return 'no case';
  return pct(numbers[key]);
}
const noOtherOnTest = computed(() => decider.value?.test?.other_road_support === 0);

</script>

<template>
  <li class="model" :class="{'in-use': version.in_use}" :data-model="version.id">
    <div class="model-head">
      <div class="model-title">
        <span class="model-name" :title="version.id">{{ version.label }}</span>
        <span class="model-sub">{{ version.trained_at ? isoWhen(version.trained_at) : version.run }} · {{ version.detail }}</span>
      </div>
      <span v-if="version.in_use || version.on_car || onTrial || !version.finished" class="model-pills">
        <span v-if="version.in_use" class="pill ok">In use</span>
        <span v-else-if="!version.finished" class="pill warn">Not finished</span>
        <span v-if="version.on_car" class="pill car">In the branch</span>
        <span v-if="onTrial" class="pill trial">Trying on the comma</span>
      </span>
    </div>

    <template v-if="cutter">
      <template v-if="cut">
        <MetricTiles :metrics="cutterMetrics" :caption="cutterCaption"/>
        <details class="model-more"><summary>Details</summary>
        <ul v-if="cut.widths" class="model-widths" aria-label="Signs found by width in the frame">
          <li v-for="row in cut.widths" :key="row.key" :title="row.found + ' of ' + row.truth + ' signs ' + row.label + ' wide'">
            <span>{{ row.label }}</span><b>{{ row.truth ? pct(row.recall) : '–' }}</b><span>{{ row.found }} of {{ row.truth }}</span>
          </li>
        </ul>
        <dl class="model-facts">
          <div><dt>Boxes per frame</dt><dd>{{ perFrame(cut.boxes_per_frame) }}</dd></div>
          <div><dt>False per frame</dt><dd>{{ perFrame(cut.false_per_frame) }}</dd></div>
          <template v-if="signnet">
          <div><dt title="The top rows of the frame, scaled to this width">Input band</dt><dd>{{ cutter.input_size ? sizeText(cutter.input_size) : '–' }}</dd></div>
          <div><dt title="The step of its output grid, in pixels of the band">Grid step</dt><dd>{{ cutter.stride ? cutter.stride + ' px' : '–' }}</dd></div>
          <div><dt>Weights</dt><dd>{{ cutter.parameters ? thousands(cutter.parameters) : '–' }}</dd></div>
          <div v-if="cutter.train_share"><dt>Training drives</dt><dd>{{ pct(cutter.train_share) }}</dd></div>
          </template>
          <template v-else>
          <div><dt>Time per frame</dt><dd :title="cut.device ?? ''">{{ cut.ms_per_frame === null ? '–' : perFrame(cut.ms_per_frame) + ' ms' }}</dd></div>
          <div><dt>Input</dt><dd>{{ sizeText(cutter.input_size) }}<span v-if="!cutter.input_size_recorded" class="muted"> (default)</span></dd></div>
          <div><dt>Default box</dt><dd>{{ cutter.anchor_min_ratio ?? '–' }}<span v-if="!cutter.anchor_recorded" class="muted"> (default)</span></dd></div>
          </template>
          <div><dt>Best epoch</dt><dd>{{ epoch }}</dd></div>
          <div v-if="cutter.validation_clean" data-clean><dt title="Signs found among its 5 best boxes of each validation frame, the measure that chooses its best epoch: on every frame, then on the frames no network it descends from trained on">Validation</dt><dd>{{
            pct(cutter.validation?.budget?.recall) }} · clean {{ pct(cutter.validation_clean.budget?.recall) }}</dd></div>
          <div><dt>Finds</dt><dd>{{ cutter.families === 'all' ? 'speed and other signs' : 'speed signs' }}<span v-if="!cutter.families_recorded"
            class="muted"> (not recorded)</span></dd></div>
        </dl>
        <p v-if="!cut.at_cutter_score" class="note">At the report’s score {{ cut.score_threshold ?? '–' }}: it was evaluated before the cutter’s {{ score }} was measured.</p>
        <p v-if="cut.human" class="note">Frames a person confirmed: {{ pct(cut.human.recall) }} found ({{ cut.human.found ?? 0 }} of {{ cut.human.truth_boxes ?? 0 }}).</p>
        </details>
      </template>
    </template>

    <template v-else-if="classifier && rejects">
      <template v-if="classifier.test || chain">
        <MetricTiles :metrics="classifierMetrics" :caption="classifier.test ? 'Crops of the test signs; every sign without the kind of an other sign' : ''"/>
        <p v-if="classifier.start?.another_split" class="note warn-text">Started from a classifier trained on another split: it may
          have seen some of these test signs, so its test is not fair.</p>
        <details class="model-more"><summary>Details</summary>
        <dl class="model-facts">
          <div v-if="classifier.start"><dt>Started from</dt><dd>{{
            classifier.start.mapillary_only && classifier.start.run === classifier.run ? 'Its Mapillary stage'
            : classifier.start.run ? classifier.start.run + (classifier.start.mapillary_only ? ' (its Mapillary stage)' : '')
            : 'Another classifier' }}</dd></div>
          <div v-if="classifier.test"><dt>Human-reviewed</dt><dd>{{ pct(classifier.test.human_accuracy) }}<span v-if="classifier.test.human_samples"
            class="muted"> of {{ thousands(classifier.test.human_samples) }}</span></dd></div>
          <div v-if="classifier.test"><dt title="Share of the “not a sign” test crops it answers “not a sign”">“Not a sign” rejected</dt><dd>{{
            pct(classifier.test.rejection_rate) }}<span v-if="classifier.test.not_a_sign_crops" class="muted"> of {{ thousands(classifier.test.not_a_sign_crops) }}</span></dd></div>
          <div v-if="classifier.test"><dt title="Sign crops it throws away as “not a sign”">Signs thrown away</dt><dd>{{
            pct(classifier.test.signs_rejected_rate) }}<span v-if="classifier.test.signs_rejected !== null && classifier.test.signs_rejected !== undefined"
            class="muted"> ({{ thousands(classifier.test.signs_rejected) }})</span></dd></div>
          <div v-if="chain"><dt :title="'Speed signs of the test found by the cutter at score ' + chain.score_threshold + ' and read right by this classifier'">Chain, end to end</dt><dd>{{
            pct(chain.recall) }}<span v-if="chain.truth" class="muted"> ({{ thousands(chain.correct ?? 0) }} of {{ thousands(chain.truth) }})</span></dd></div>
          <div v-if="chain"><dt :title="'False boxes of the cutter at score ' + chain.score_threshold + ' that this classifier lets through, per frame'">Surviving false per frame</dt><dd>{{
            perFrame(chain.surviving_false_per_frame) }}<span class="muted"> of {{ perFrame(chain.false_per_frame) }}</span></dd></div>
          <div><dt title="Mean of the sign crops read right and the “not a sign” crops rejected, on validation: it chose the best epoch">Best validation</dt><dd>{{
            pct(classifier.best_validation_balanced_accuracy ?? classifier.best_validation_accuracy) }}</dd></div>
          <div><dt>Best epoch</dt><dd>{{ epoch }}</dd></div>
          <div><dt>Classes</dt><dd>{{ classifier.classes ?? '–' }}</dd></div>
        </dl>
        <p v-if="chain" class="note">Chain at the cutter’s score {{ chain.score_threshold }}: the cutter alone finds {{ pct(chain.recall_found) }}
          of the speed signs<template v-if="chain.human_recall !== null">; on the frames a person confirmed, {{ pct(chain.human_recall) }} end to end</template>.</p>
        <p v-if="chain && oldChain" class="note">The old reader in the same chain: {{ pct(oldChain.recall) }} end to end, every false box
          let through ({{ perFrame(oldChain.surviving_false_per_frame) }} per frame).</p>
        <p v-if="classifier.test?.family_accuracy != null" class="note">Every sign with the kind of an other sign counted too:
          {{ pct(classifier.test.accuracy) }} right.</p>
        </details>
      </template>
    </template>

    <template v-else-if="classifier">
      <template v-if="classifier.test">
        <div class="model-big">
          <strong>{{ pct(classifier.test.accuracy) }}</strong>
          <span>right answers on {{ thousands(classifier.test.samples ?? 0) }} test crops</span>
        </div>
        <details class="model-more"><summary>Details</summary>
        <dl class="model-facts">
          <div><dt>Human-reviewed</dt><dd>{{ pct(classifier.test.human_accuracy) }}<span v-if="classifier.test.human_samples" class="muted"> of {{ thousands(classifier.test.human_samples) }}</span></dd></div>
          <div><dt>Classes</dt><dd>{{ classifier.classes ?? '–' }}</dd></div>
          <div><dt>Best validation</dt><dd>{{ pct(classifier.best_validation_accuracy) }}</dd></div>
          <div><dt>Best epoch</dt><dd>{{ epoch }}</dd></div>
        </dl>
        </details>
      </template>
    </template>

    <template v-else-if="decider">
      <template v-if="decider.validation || decider.test">
        <div class="model-big">
          <strong>{{ pct(decider.validation?.other_road_recall) }}</strong>
          <span>of the “Another” signs found on validation<template v-if="decider.validation?.other_road_support">:
            {{ decider.validation.other_road_found ?? 0 }} of {{ decider.validation.other_road_support }}</template></span>
        </div>
        <details class="model-more"><summary>Details</summary>
        <div class="table-wrap"><table class="model-table">
          <thead><tr><th></th><th class="num">Validation</th><th v-if="decider.validation_clean" class="num"
            title="The validation rows no network it descends from trained on">Clean</th><th class="num">Test</th></tr></thead>
          <tbody>
            <tr v-for="row in DECIDER_ROWS" :key="row.key" :data-metric="row.key">
              <th scope="row" :title="row.title">{{ row.label }}</th>
              <td class="num">{{ deciderCell(decider.validation, row.key) }}</td>
              <td v-if="decider.validation_clean" class="num" data-clean>{{ deciderCell(decider.validation_clean, row.key) }}</td>
              <td class="num">{{ deciderCell(decider.test, row.key) }}</td>
            </tr>
          </tbody>
        </table></div>
        <p v-if="decider.inputs" class="note">Reads: {{ decider.inputs.join(' + ') }} · best epoch {{ epoch }}.</p>
        <p v-if="noOtherOnTest" class="note">The test has no “Another” sign yet: whom a sign applies to is measured on validation only.</p>
        <p v-if="decider.smoke_limit !== null" class="note ds-note">A smoke run on {{ decider.smoke_limit }} frames per partition, not a measure.</p>
        </details>
      </template>
    </template>

    <template v-else-if="brain">
      <template v-if="brain.test">
        <div class="model-big">
          <strong>{{ pct(brain.test.right) }}</strong>
          <span>{{ brainBand(brain.test.tolerance_pct) }} on {{ thousands(brain.test.frames ?? 0) }} test frames</span>
        </div>
        <p v-if="brain.speed_loss?.tolerance_pct != null && (brain.test.tolerance_pct == null || (brain.validation?.frames && brain.validation.tolerance_pct == null))" class="note">
          Replay this version to check accuracy within {{ brain.speed_loss.tolerance_pct }}%. A score stays at ±2 km/h if the replay does not reproduce the original result.</p>
        <details class="model-more"><summary>Details</summary>
        <dl class="model-facts">
          <div><dt>Off on average</dt><dd>{{ brain.test.mean_error_kph?.toFixed(1) ?? '–' }} km/h</dd></div>
          <div v-if="relativeError != null"><dt title="Symmetric percentage error, averaged by place, on answers of at least 10 km/h">Relative error</dt><dd>{{ relativeError.toFixed(1) }}%</dd></div>
          <div v-if="lowSpeedError != null"><dt title="Mean absolute error on moving answers below 10 km/h; stops are counted separately">Low-speed error</dt><dd>{{ lowSpeedError.toFixed(1) }} km/h</dd></div>
          <div><dt>Validation · {{ brainBand(brain.validation?.tolerance_pct) }}</dt><dd>{{ pct(brain.validation?.right) }}</dd></div>
          <div v-if="brain.test.right_2kph != null"><dt>Test · within 2 km/h</dt><dd>{{ pct(brain.test.right_2kph) }}</dd></div>
          <div v-if="brain.validation?.right_2kph != null"><dt>Validation · within 2 km/h</dt><dd>{{ pct(brain.validation.right_2kph) }}</dd></div>
          <div v-if="brain.test_no_map"><dt title="The same test frames with no map at all, as past a border with no map downloaded: what is left of it without the map">Off without the map</dt><dd>{{ brain.test_no_map.mean_error_kph?.toFixed(1) ?? '–' }} km/h</dd></div>
          <template v-if="situation">
            <div><dt title="Mean absolute error on test with no number in force, including after a limit ends, compared with your train median on the same ticks, and with your median for the number and road type">No sign in force</dt><dd>{{ situationError(situation.no_sign) }}</dd></div>
            <div><dt title="Mean absolute error on test with a number in force, compared with your train median for each number on the same ticks, and for the number and road type">With a sign</dt><dd>{{ situationError(situation.with_sign) }}</dd></div>
            <div v-if="situation.after_end_first_10s"><dt title="The first 10 s after a limit ends on test, against the same two medians of yours">After an end</dt><dd>{{ situationError(situation.after_end_first_10s) }}</dd></div>
            <div v-if="entryText('ramp')"><dt title="Around the entries of ramps on test: the brain’s speed minus yours, 10 s before, the first 10 s and the 20 s after">Ramps</dt><dd>{{ entryText('ramp') }} km/h</dd></div>
            <div v-if="entryText('merge')"><dt title="Around the entries of merges on test: the brain’s speed minus yours, 10 s before, the first 10 s and the 20 s after">Merges</dt><dd>{{ entryText('merge') }} km/h</dd></div>
            <div><dt title="Within the same signed limit on test, how much the brain changes speed across road types compared with you. 1 means it makes the full change.">Slows as you did</dt><dd>{{ situation.within_number_slope?.toFixed(2) ?? '–' }}</dd></div>
          </template>
          <template v-if="replayTest">
            <div><dt title="Mean absolute error on test with three ways to read the speed from its answer: the most likely class, the mean, the median">Decoders</dt><dd>{{ Object.entries(replayTest.decoders).map(([name, error]) => name + ' ' + (error?.toFixed(1) ?? '–')).join(' · ') }} km/h</dd></div>
            <div v-if="replayTest.argmax_changed_share != null"><dt title="On the test ticks with a number in force: how often the speed it says changes when the sign is taken away">The sign moves it</dt><dd>{{ pct(replayTest.argmax_changed_share) }} of the ticks with a number</dd></div>
          </template>
          <div v-if="anotherRoad?.head"><dt :title="'Of the speed signs a reviewed box gives to another road (reviewed speed signs it is given: ' + anotherRoad.signs + '): how many its applicability head finds, and how many signs of our road it calls another’s'">Another road, its head</dt><dd>{{ anotherRoad.head }}</dd></div>
          <div><dt title="What it reads each second beside the picture; the map only when map_limit is among them">Inputs</dt><dd>{{ brain.groups?.join(', ') ?? '–' }}</dd></div>
          <div v-if="brain.picture === false || brain.balance"><dt>Comparison</dt><dd>{{ [brain.picture === false ? 'Without picture' : '', brain.balance ? 'Balanced by situation' : ''].filter(Boolean).join(' · ') }}</dd></div>
          <div v-if="brain.encoder === 'last'"><dt title="What of the picture encoder (MobileNetV3, ImageNet) learnt in this training: its last stage, at a tenth of the learning rate">Encoder</dt><dd>Last stage tuned</dd></div>
          <template v-if="brain.future_speed">
            <div v-for="(forecast, seconds) in brain.future_speed.validation" :key="seconds">
              <dt :title="forecast.ticks.toLocaleString() + ' validation ticks · Smooth L1 loss ' + (forecast.loss?.toFixed(3) ?? '–')">Speed change in {{ seconds }} s</dt>
              <dd>{{ forecast.mae_kph?.toFixed(1) ?? '–' }} km/h error
                <template v-if="forecast.zero_change_mae_kph != null"> · {{ forecast.zero_change_mae_kph.toFixed(1) }} if no change predicted</template></dd>
            </div>
          </template>
          <div v-if="brain.stand"><dt title="Trained to say 0 km/h where the car stood (Stand still, #117 step B). On test: of the seconds you stood, how many it said 0; of those you drove, how many it said 0 (a stop where you drove). Publish refuses it until the car’s code reads that 0">Stand still</dt><dd>{{
            brain.stand_measure?.test ? 'Says 0 on ' + (brain.stand_measure.test.stopped_said_0 == null ? '–' : pct(brain.stand_measure.test.stopped_said_0)) + ' of ' + brain.stand_measure.test.stopped + ' s stopped, on '
              + (brain.stand_measure.test.moving_said_0 == null ? '–' : pct(brain.stand_measure.test.moving_said_0)) + ' of ' + brain.stand_measure.test.moving + ' s moving' : 'On' }}</dd></div>
          <div v-if="brain.kept"><dt title="Epoch used for the saved weights and final measures">Kept epoch</dt><dd>{{ brain.kept.epoch + 1 }}<template v-if="brain.kept.validation_relative_error_by_place_pct != null"> · {{ brain.kept.validation_relative_error_by_place_pct.toFixed(1) }}% relative error on validation</template><template v-else-if="brain.kept.validation_error_by_place_kph != null"> · {{ brain.kept.validation_error_by_place_kph.toFixed(1) }} km/h off by place on validation</template></dd></div>
          <div v-if="brain.speed_loss"><dt>Speed loss</dt><dd v-if="brain.speed_loss.tolerance_pct != null">Symmetric error beyond {{ brain.speed_loss.tolerance_pct }}%</dd>
            <dd v-else>Cross-entropy + relative error from {{ brain.speed_loss.relative_min_kph }} km/h</dd></div>
          <div><dt title="How the number of the sign in force reaches the speed it says: as a bell around the number, or on the number’s class alone, as every brain trained before 16 Nov 2026">Number’s path</dt><dd>{{ brain.number_path === 'bell' ? 'A bell around the number' : 'Its class alone' }}</dd></div>
          <div><dt title="Whether the frames it trained on had a limit with a plate of hours">Hours plates</dt><dd>{{ brain.hours ? 'Reads them and their hours' : brain.plates ? 'Reads them' : 'Does not read them' }}</dd></div>
          <div><dt title="Whether the frames it trained on had a limit valid only on a wet road">Wet plates</dt><dd>{{ brain.wet ? 'Reads them' : 'Does not read them' }}</dd></div>
          <div><dt title="The cutter and the classifier that read the signs it learnt from; an applicability network only in a brain trained before 15 Nov 2026, which left out the signs it gave to another road">Signs read by</dt><dd>{{
            brain.sign_networks ? [brain.sign_networks.cutter, brain.sign_networks.classifier, brain.sign_networks.decider].filter(Boolean).join(', ')
              + (brain.sign_networks.decider ? ' (applicability network: the car cannot take this brain)' : '')
            : 'Not recorded' }}</dd></div>
          <div><dt>Seed</dt><dd>{{ brain.seed ?? '–' }}</dd></div>
        </dl>
        </details>
      </template>
    </template>

    <p v-if="networkStart" class="note" :class="{'warn-text': networkStart.another_split || startWarning !== ''}" data-start>Went on from
      {{ networkStart.run ?? 'an earlier run' }}<template v-if="networkStart.epoch !== null">, its epoch {{ networkStart.epoch }}</template>{{
      startWarning }}.</p>
    <p v-if="!evaluated" class="model-wait">{{ version.finished ? 'Not evaluated: no numbers on the test yet.' : 'Still training, or stopped before its end.' }}</p>
    <p v-for="problem in version.problems" :key="problem" class="note ds-note">{{ problem }}.</p>
    <p v-if="notSelectable" class="note model-why-not">{{ notSelectable }}</p>

    <div class="model-actions">
      <a class="flow-link" :href="evaluateHref(version)" @click="openRun($event, version)">Open the run ›</a>
      <span v-if="forCar" class="model-buttons">
        <template v-if="forCar">
          <button v-if="triable" class="btn small" type="button" :disabled="tryBlocked !== ''"
                  :title="tryBlocked || 'Copies it with the classifier in use straight onto the comma, until its next software update.'"
                  :aria-label="'Try ' + version.run + ' · ' + version.label + ' on the comma now'" :data-try="version.run"
                  @click="emit('try', version)">{{ trying ? 'Copying…' : 'Try on the comma now' }}</button>
          <span v-if="version.on_car" class="model-car-note">The comma runs this one.</span>
        </template>
      </span>
    </div>
  </li>
</template>
