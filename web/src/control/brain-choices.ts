// What the next training of the brain learns, kept once for Train › Brain and for its step of Train › Pipeline (the same
// choice in both): its roadworks head, its head of the kinds of road of Speed review (a person or a vehicle crossing our
// path among them since 17 Nov 2026, #112), its head of the road type (the map's,
// changed in Speed review: then only the seconds with one), the picture's features as a grid or as a mean, seed 0 alone
// (the default since 11 Nov 2026) or its three seeds (to compare in Models), three times the time, the map's limit as an
// input (since 14 Nov 2026, #85: off unless turned on), its applicability head (since 15 Nov 2026, #89: whose road a
// speed sign is of, learnt from the boxes of Sign review; the brain is then given every speed sign read), how the number in
// force reaches the speed (since 16 Nov 2026, #104: as a bell around it, or on its class alone as every brain before, to
// compare the two), whether it learns to stand (#117 step B: Stand still, on by default in the panel), what of the picture
// encoder learns (#165: frozen, or its last stage at a tenth of the learning rate), the number of epochs, and
// its drives: every
// dashcam drive, or the same as an earlier brain run (routes_from, its routes.json). The driver's
// inputs (the gas, the brake and the car's speed) are gone since 10 Nov 2026: the brain trained with them followed his speed.
// Its road users head (12 to 17 Nov 2026) is gone too: the crossings are kinds of road marked in Speed review.
// The page opens with the choices saved as defaults (#161, 2 Dec 2026: train_settings.BRAIN_CHOICES, beside the brain's
// Settings); the training still takes the ones on screen.
import {computed, reactive, ref, type Ref} from 'vue';
import {api, messageOf, post} from '../common/api';
import {isoWhen} from '../common/format';
import type {ActionOptions, TrainSettingsPayload} from '../common/panel-types';
import {toast} from '../composables/toast';

export type OnOff = 'on' | 'off';
export const SPEED_TOLERANCE_PCT = 2;
export type BrainPool = 'mean' | 'grid';
export const POOL_OPTIONS: {key: BrainPool; label: string}[] = [{key: 'mean', label: 'Mean'}, {key: 'grid', label: 'Grid'}];
/** How the number in force reaches the speed (brain_net.NUMBER_PATHS, #104): a bell around it, or its class alone. */
export type BrainNumberPath = 'bell' | 'class';
export const NUMBER_PATH_OPTIONS: {key: BrainNumberPath; label: string}[] = [{key: 'bell', label: 'Bell'}, {key: 'class', label: 'Class'}];
export type BrainKeep = 'best' | 'last';
export const KEEP_OPTIONS: {key: BrainKeep; label: string}[] = [{key: 'best', label: 'Best on validation'}, {key: 'last', label: 'Last epoch'}];
export const BALANCE_OPTIONS: {key: OnOff; label: string}[] = [{key: 'off', label: 'Off'}, {key: 'on', label: 'By situation'}];
/** Stand still (#117 step B): off, the table 1..200 of every brain before; on, 0..200 and 0 where the car stood. */
export const STAND_OPTIONS: {key: OnOff; label: string}[] = [{key: 'off', label: 'Off'}, {key: 'on', label: 'On'}];
/** What of the picture encoder learns (#165): frozen, as every brain before 5 Dec 2026, or its last stage. */
export type BrainEncoder = 'frozen' | 'last';
export const ENCODER_OPTIONS: {key: BrainEncoder; label: string}[] = [{key: 'frozen', label: 'Frozen'}, {key: 'last', label: 'Last stage'}];
export type BrainSeeds = 'all' | 'one';
export const SEEDS_OPTIONS: {key: BrainSeeds; label: string}[] = [{key: 'one', label: 'One'}, {key: 'all', label: 'Three'}];

export function useBrainChoices() {
  const works = ref<OnOff>('on');
  const road = ref<OnOff>('on');
  const types = ref<OnOff>('on');
  const pool = ref<BrainPool>('grid');
  /** The number path (#104, 16 Nov 2026): bell, the usual one; class, the path of every brain before, the comparison. */
  const numberPath = ref<BrainNumberPath>('bell');
  const keep = ref<BrainKeep>('best');
  const balance = ref<OnOff>('off');
  /** Stand still (#117 step B): send it explicitly, including Off. */
  const stand = ref<OnOff>('on');
  const encoder = ref<BrainEncoder>('frozen');
  const futureSpeed = ref<OnOff>('off');
  const speedTolerance = ref<OnOff>('off');
  const seeds = ref<BrainSeeds>('one');
  /** Blank uses the number saved in Brain › Settings; an override applies only to the next run or pipeline. */
  const epochs = ref('');
  const savedEpochs = ref<number | null>(null);
  const invalid = computed(() => epochs.value !== '' && (!/^[0-9]{1,3}$/.test(epochs.value)
    || Number(epochs.value) < 1 || Number(epochs.value) > 200) ? 'Enter a whole number of epochs from 1 to 200.' : '');
  /** The map's limit the comma had as one more input of the brain (#85, 14 Nov 2026): off unless turned on, the one
   * choice here that is an input and not a head. */
  const map = ref<OnOff>('off');
  /** Whose road a speed sign is of, as a head of the brain learnt from the reviewed boxes (#89, 15 Nov 2026): on, and the
   * brain is given the boxes of every speed sign read; off, only the signs the applicability network takes. */
  const applicability = ref<OnOff>('on');
  /** The earlier brain run whose drives it takes (BrainLabels.same_drives), '' for every dashcam drive. */
  const routesFrom = ref('');
  /** Each choice by its key on the server (train_settings.BRAIN_CHOICES). */
  const KEYS: Record<string, Ref<string>> = {works, road, types, applicability, map, pool, number_path: numberPath, keep,
    balance, stand, encoder, future_speed: futureSpeed, speed_tolerance: speedTolerance, seeds, routes_from: routesFrom};
  /** The choices saved as defaults, the built-in ones, who saved them and when; whether this panel can save them. */
  const saved = ref<Record<string, string> | null>(null);
  const builtIn = ref<Record<string, string> | null>(null);
  const savedBy = ref<string | null>(null);
  const savedAt = ref<string | null>(null);
  const canSave = ref(false);
  const saving = ref(false);
  const onScreen = (): Record<string, string> => Object.fromEntries(Object.entries(KEYS).map(([key, value]) => [key, value.value]));
  const differs = (from: Record<string, string> | null): boolean =>
    from !== null && Object.entries(onScreen()).some(([key, value]) => key in from && value !== from[key]);
  /** The words of the server, on screen: only those saved apart from the built-in ones, so that nothing saved changes
   * nothing (the picture's features follow the brain it goes on from, TrainTab). */
  function open(choices: Record<string, string>, defaults: Record<string, string>): void {
    for (const [key, value] of Object.entries(KEYS)) {
      if (typeof choices[key] === 'string' && choices[key] !== defaults[key]) value.value = choices[key];
    }
  }
  function take(payload: TrainSettingsPayload, opening: boolean): void {
    const brain = payload.trainings.train_brain;
    canSave.value = payload.can_edit;
    if (!brain?.choices || !brain.choice_defaults) return;
    saved.value = brain.choices;
    builtIn.value = brain.choice_defaults;
    savedBy.value = brain.choices_by ?? null;
    savedAt.value = brain.choices_at ?? null;
    if (opening) open(brain.choices, brain.choice_defaults);
  }
  void api<TrainSettingsPayload>('/api/panel/train-settings').then((payload) => take(payload, true), () => undefined);
  async function store(choices: Record<string, string | null>, done: string): Promise<void> {
    saving.value = true;
    try {
      take(await post<TrainSettingsPayload>('/api/panel/train-settings', {training: 'train_brain', choices}), false);
      toast(done);
    } catch (problem) {
      toast(messageOf(problem), true);
    } finally {
      saving.value = false;
    }
  }
  /** Save as default: the page opens with the choices on screen. */
  function saveDefault(): void {
    void store(onScreen(), 'Saved: Train › Brain opens with these choices');
  }
  /** All to default: the built-in choices, on screen and saved. */
  function allToDefault(): void {
    if (builtIn.value) for (const [key, value] of Object.entries(KEYS)) value.value = builtIn.value[key] ?? value.value;
    void store(Object.fromEntries(Object.keys(KEYS).map((key) => [key, null])), 'Train › Brain opens with the built-in choices again');
  }
  /** Save as default shown when the choices on screen are not the saved ones; All to default when either is not the
   * built-in ones. */
  const unsaved = computed(() => canSave.value && differs(saved.value));
  const custom = computed(() => canSave.value && builtIn.value !== null
    && (differs(builtIn.value) || Object.entries(saved.value ?? {}).some(([key, value]) => value !== builtIn.value![key])));
  const savedNote = computed(() => savedAt.value
    ? 'The choices Train › Brain opens with, saved ' + isoWhen(savedAt.value) + (savedBy.value ? ' by ' + savedBy.value : '') + '.'
    : 'Train › Brain opens with these choices.');
  /** The options of its training (ActionOptions.works, road, types, pool, number_path; seeds only for seed 0 alone, the
   * three when not given). */
  const option = computed((): ActionOptions => ({works: works.value, road: road.value, types: types.value,
    pool: pool.value, number_path: numberPath.value, applicability: applicability.value,
    keep: keep.value, balance: balance.value, stand: stand.value, encoder: encoder.value, future_speed: futureSpeed.value,
    speed_tolerance: speedTolerance.value,
    ...(epochs.value && !invalid.value ? {epochs: String(Number(epochs.value))} : {}),
    ...(map.value === 'on' ? {map: 'on' as const} : {}),
    ...(seeds.value === 'one' ? {seeds: 'one' as const} : {}),
    ...(routesFrom.value ? {routes_from: routesFrom.value} : {})}));
  /** What it learns in words, after the training's own: "", or ", without the roadworks". */
  const words = computed(() => (works.value === 'off' ? ', without the roadworks' : '')
    + (road.value === 'off' ? ', without the kinds of road' : '')
    + (types.value === 'off' ? ', without the road types' : '')
    + (applicability.value === 'off' ? ', without the applicability head' : '')
    + (map.value === 'on' ? ', with the map’s limit as an input' : '')
    + (routesFrom.value ? ', on the drives of ' + routesFrom.value : '')
    + (pool.value === 'mean' ? ', with the picture as a mean' : '')
    + (numberPath.value === 'class' ? ', with the number on its class alone' : '')
    + (keep.value === 'last' ? ', keeping the last epoch' : '')
    + (balance.value === 'on' ? ', balanced by situation' : '')
    + (encoder.value === 'last' ? ', tuning the encoder’s last stage' : '')
    + (futureSpeed.value === 'on' ? ', predicting speed changes in 2 and 4 seconds' : '')
    + (speedTolerance.value === 'on' ? `, with a ${SPEED_TOLERANCE_PCT}% speed tolerance` : '')
    + (stand.value === 'on' ? ', learning to stand (0 km/h where the car stood)' : '')
    + (epochs.value && !invalid.value ? ', ' + Number(epochs.value) + (Number(epochs.value) === 1 ? ' epoch' : ' epochs') + ' per seed' : ''));
  /** What Mean and Grid are, on the picture's choice. */
  const note = 'Grid keeps where things are in the picture, Mean only what is in it.';
  /** What Bell and Class are, on the number's choice. */
  const numberNote = 'How the number of the sign in force reaches the speed: Bell, as a bell around it, the shape of the answer; '
    + 'Class, on its one class, as every brain before 16 Nov 2026 (to compare the two).';
  /** What the seeds are, on their choice. */
  const seedsNote = 'Seed 0 alone, or three networks that differ only by chance, to compare in Models, in three times the time.';
  /** What Drives is, on its choice. */
  const drivesNote = 'Whole dashcam drives and automatic driver intervals, including your edits, or only the drives an earlier run used.';
  /** What Stand still is, on its choice. */
  const standNote = 'On: the brain also says 0 km/h where the car stood, and learns it from your stops (classes 0 to 200). '
    + 'Off: it learns only while moving, as every brain before. The car shows such a brain’s status in shadow mode; '
    + 'Publish refuses it until the car’s code reads that 0.';
  /** What Frozen and Last stage are, on the encoder's choice. */
  const encoderNote = 'Frozen: the picture encoder (MobileNetV3, ImageNet) stays as it is, as every brain before. '
    + 'Last stage: its last blocks learn too, at a tenth of the learning rate, to tell motorway, ramp and tunnel apart better. '
    + 'Compare the two from the same start, three seeds each. On the car it costs nothing more.';
  return reactive({works, road, types, pool, numberPath, keep, balance, stand, encoder, encoderNote, futureSpeed,
    speedTolerance, seeds, epochs, savedEpochs, invalid,
    map, applicability, routesFrom, option, words, note, numberNote, seedsNote, drivesNote, standNote, saving, unsaved,
    custom, savedNote, saveDefault, allToDefault});
}
export type BrainChoice = ReturnType<typeof useBrainChoices>;
