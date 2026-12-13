import { useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import {
  ChevronDown,
  CircleHelp,
  RotateCcw,
  SlidersHorizontal,
  Settings2,
  Cpu,
  Layers,
  X,
  Lightbulb,
} from 'lucide-react'
import { Probabilities } from './TokenCharts'
import {
  checkpoint,
  models,
  devices,
  preset,
  bitsLabel,
  attentionTypes,
  attentionSettings,
  attentionName,
  ggufTypes,
  thinking,
  type Part,
  type Settings,
  measure,
  lessons,
  billions,
} from './simulation'

import { checkpoints, downloadSize } from './checkpoints'

export type Update = (change: Partial<Settings>, part: Part) => void
export interface ControlsProps {
  s: Settings
  update: Update
}
export function Dialog({
  title,
  close,
  children,
  wide = false,
}: {
  title: string
  close: () => void
  children: ReactNode
  wide?: boolean
}) {
  return createPortal(
    <dialog
      className={wide ? 'wide' : ''}
      ref={(el) => {
        if (el && !el.open) el.showModal()
      }}
      onCancel={close}
      onClick={(e) => {
        if (e.target === e.currentTarget) close()
      }}
    >
      <div className="dialog-body">
        <div className="row dialog-title">
          <h2>{title}</h2>
          <button className="icon" aria-label="Close" onClick={close}>
            <X />
          </button>
        </div>
        {children}
      </div>
    </dialog>,
    document.body,
  )
}

export function Info({ tip }: { tip: string }) {
  const [pos, setPos] = useState<DOMRect>()
  const show = (el: HTMLButtonElement) => setPos(el.getBoundingClientRect())
  return (
    <button
      className="info"
      aria-label={tip}
      onClick={(e) => show(e.currentTarget)}
      onFocus={(e) => show(e.currentTarget)}
      onBlur={() => setPos(undefined)}
      onMouseEnter={(e) => show(e.currentTarget)}
      onMouseLeave={() => setPos(undefined)}
    >
      <CircleHelp size={14} />
      {pos &&
        createPortal(
          <span
            role="tooltip"
            className="tooltip"
            style={{
              left: Math.min(Math.max(12, pos.left - 80), innerWidth - 270),
              ...(pos.top > 160 ? { bottom: innerHeight - pos.top + 6 } : { top: pos.bottom + 6 }),
            }}
          >
            {tip}
          </span>,
          document.body,
        )}
    </button>
  )
}

export function Segments<T extends string | number>({
  label,
  options,
  value,
  onChange,
  display,
  tip,
}: {
  label: string
  options: T[]
  value: T
  onChange: (v: T) => void
  display?: (v: T) => string
  tip?: string
}) {
  return (
    <div className="field">
      <div className="label">
        {label}
        {tip && <Info tip={tip} />}
      </div>
      <div className="segments" role="group" aria-label={label}>
        {options.map((o) => (
          <button key={o} onClick={() => onChange(o)} aria-pressed={value === o}>
            {display ? display(o) : o}
          </button>
        ))}
      </div>
    </div>
  )
}

export function Slider({
  label,
  min,
  max,
  step = 1,
  value,
  onChange,
  tip,
  display,
}: {
  label: string
  min: number
  max: number
  step?: number
  value: number
  onChange: (v: number) => void
  tip?: string
  display?: string
}) {
  return (
    <div className="field">
      <div className="row">
        <span className="label">
          {label}
          {tip && <Info tip={tip} />}
        </span>
        <output>{display ?? value}</output>
      </div>
      <input
        type="range"
        aria-label={label}
        aria-valuetext={display}
        value={value}
        min={min}
        max={max}
        step={step}
        style={{ backgroundSize: ((value - min) / (max - min)) * 100 + '% 4px, 100% 4px' }}
        onChange={(e) => onChange(+e.target.value)}
      />
    </div>
  )
}

function Switch({
  label,
  value,
  toggle,
  tip,
}: {
  label: string
  value: boolean
  toggle: () => void
  tip?: string
}) {
  return (
    <div className="row switch-field">
      <span className="label">
        {label}
        {tip && <Info tip={tip} />}
      </span>
      <button role="switch" aria-label={label} aria-checked={value} className="switch" onClick={toggle}>
        <span />
      </button>
    </div>
  )
}

function ModelSelect({ s, update }: ControlsProps) {
  return (
    <div className="select-wrap model-select">
      <svg viewBox="0 0 32 32" width="23" height="23" aria-hidden="true">
        {[0, 120, 240].map((a) => (
          <path
            key={a}
            transform={`rotate(${a} 16 16)`}
            d="M16 1 23 13 20 18 16 11 11 20 5 20Z"
            fill="#7054ee"
          />
        ))}
      </svg>
      <select
        aria-label="Model variant"
        value={s.model}
        onChange={(e) => update(preset(s, +e.target.value), 'experts')}
      >
        {models.map((m, i) => (
          <option value={i} key={m.name}>
            {m.name}
          </option>
        ))}
      </select>
      <ChevronDown size={16} />
    </div>
  )
}

export function DeviceSelect({ s, update, advanced = false }: ControlsProps & { advanced?: boolean }) {
  return (
    <div className="select-wrap">
      <select
        aria-label={advanced ? 'GPU model' : 'Hardware preset'}
        value={s.gpu}
        onChange={(e) => update({ gpu: +e.target.value }, 'memory')}
      >
        {devices.map((d, i) => (
          <option key={d.name} value={i}>
            {d.name} · {d.memory} GiB{d.unified ? ' shared' : ''}
            {advanced ? ' · ' + d.bandwidth + ' GB/s' : ''}
          </option>
        ))}
      </select>
      <ChevronDown />
    </div>
  )
}

function VariantSelect({ s, update }: ControlsProps) {
  const file = checkpoint(s)
  const hybrid = models[s.model].hybrid
  return (
    <div className="field">
      <span className="label">Variant</span>
      <div className="select-wrap">
        <select
          aria-label="Variant"
          value={file?.name ?? 'custom'}
          onChange={(e) => {
            const v = e.target.value
            if (v === 'custom') update({ variant: '' }, 'memory')
            else if (v.startsWith('bits-')) update({ variant: '', bits: +v.slice(5) }, 'memory')
            else update({ variant: v }, 'memory')
          }}
        >
          <option value="custom">Custom · {bitsLabel(s.bits)}</option>
          {hybrid && (
            <optgroup label="Unsloth · Qwen4">
              {checkpoints.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name} · {downloadSize(c.download)}
                </option>
              ))}
            </optgroup>
          )}
          <optgroup label="Uniform GGUF estimates">
            {ggufTypes.map((t) => (
              <option key={t.name} value={'bits-' + t.bytes / 32}>
                {t.name}
              </option>
            ))}
          </optgroup>
        </select>
        <ChevronDown />
      </div>
      {file && (
        <small className="variant-source">
          {file.vision ? 'MLX · Apple silicon' : 'GGUF · mixed precision'}{' '}
          <a target="_blank" rel="noreferrer" href={file.url}>
            Files ↗
          </a>
        </small>
      )}
    </div>
  )
}

export function Cards({ s, update }: ControlsProps) {
  return (
    <Segments
      label="GPUs"
      value={s.cards}
      options={[1, 2, 4]}
      onChange={(cards) => update({ cards, cpu: Math.min(s.cpu, s.layers - cards) }, 'stack')}
    />
  )
}

export function MachineSettings({ s, update }: ControlsProps) {
  return (
    <>
      <DeviceSelect s={s} update={update} advanced />
      {!devices[s.gpu].unified && (
        <>
          <Cards s={s} update={update} />
          <Slider
            label="Layers on CPU"
            min={0}
            max={s.layers - s.cards}
            value={s.cpu}
            onChange={(cpu) => update({ cpu }, 'stack')}
          />
          <Segments
            label="Offloaded weights"
            options={['RAM', 'SSD']}
            value={s.backing}
            onChange={(backing) => update({ backing }, 'memory')}
          />
        </>
      )}
      <Segments
        label="SSD read speed"
        value={s.disk}
        options={[1, 3, 5, 7]}
        display={(v) => v + ' GB/s'}
        onChange={(disk) => update({ disk }, 'memory')}
      />
      {!devices[s.gpu].unified && (
        <>
          <Segments
            label="RAM bandwidth"
            value={s.ram}
            options={[30, 60, 120, 240]}
            display={(v) => v + ' GB/s'}
            onChange={(ram) => update({ ram }, 'memory')}
          />
          <Segments
            label="Effective PCIe bandwidth"
            value={s.link}
            options={[8, 16, 24, 48]}
            display={(v) => v + ' GB/s'}
            onChange={(link) => update({ link }, 'bus')}
          />
        </>
      )}
      <Segments
        label="Compute budget per GPU"
        value={s.compute}
        options={[20, 40, 80, 160]}
        display={(v) => v + ' TFLOP/s'}
        onChange={(compute) => update({ compute }, 'stack')}
      />
      {devices[s.gpu].unified ? (
        <p>
          CPU and GPU read the same memory. This preset uses a single GPU and keeps all experts in the shared
          pool. Allow room for macOS and other apps.
        </p>
      ) : (
        <p>
          Reduce the expert cache or assign layers to the CPU to offload weights. SSD streams them through a
          RAM buffer on demand. Each GPU keeps at least one layer.
        </p>
      )}
    </>
  )
}
const advancedTabs = ['Architecture', 'Runtime', 'Sampling', 'Hardware']
function Advanced({ s, update, lesson }: ControlsProps & { lesson: number }) {
  const [tab, setTab] = useState(0)
  const { m, active, total } = measure(s)
  return (
    <>
      <div className="tabs">
        {advancedTabs.map((t, i) => (
          <button key={t} aria-pressed={tab === i} onClick={() => setTab(i)}>
            {t}
          </button>
        ))}
      </div>
      <div className="advanced">
        {tab === 0 && (
          <>
            <p>
              Explore a hypothetical variant of {m.name}. The preset supplies the head size and feed-forward
              width. {checkpoint(s) && 'Changing geometry or tensor type switches to a custom estimate.'}
            </p>
            <Slider
              label="Transformer layers"
              min={8}
              max={64}
              value={s.layers}
              onChange={(layers) => update({ layers, cpu: Math.min(s.cpu, layers - s.cards) }, 'stack')}
            />
            <Segments
              label="Hidden dimension"
              options={[1024, 2048, 4096, 8192]}
              value={s.width}
              onChange={(width) => update({ width }, 'embedding')}
            />
            <Segments
              label="Attention"
              value={attentionName(s)}
              options={attentionTypes}
              onChange={(v) => update(attentionSettings(s, v), 'attention')}
            />
            {s.experts > 0 && (
              <Segments
                label="Experts per layer"
                options={m.hybrid ? [32, 64, 128, 256] : [32, 64, 128]}
                value={s.experts}
                onChange={(experts) =>
                  update(
                    { experts, cache: s.cache === s.experts ? experts : Math.min(s.cache, experts) },
                    'experts',
                  )
                }
              />
            )}
            <Segments
              label="GGUF tensor type"
              value={s.bits}
              options={ggufTypes.map((t) => t.bytes / 32)}
              display={bitsLabel}
              onChange={(bits) => update({ bits }, 'memory')}
            />
            <div className="note">
              {billions(total)} total · {billions(active)} active per token
            </div>
          </>
        )}
        {tab === 1 && (
          <>
            <Segments
              label="KV retention"
              value={s.window}
              options={[0, 6, 12]}
              display={(v) => (v ? v + ' tokens' : 'Full')}
              onChange={(window) => update({ window }, 'cache')}
            />
            <small>Short teaching windows reuse slots, evicting the oldest keys and values first.</small>
            {!devices[s.gpu].unified && (
              <Segments
                label="Effective PCIe bandwidth"
                value={s.link}
                options={[8, 16, 24, 48]}
                display={(v) => v + ' GB/s'}
                onChange={(link) => update({ link }, 'experts')}
              />
            )}
            <Slider
              label="Prior context in tokens"
              min={0}
              max={s.context - 32}
              step={32}
              value={s.prefix}
              onChange={(prefix) => update({ prefix }, 'cache')}
            />
            <Slider
              label="Batch size"
              min={1}
              max={16}
              value={s.batch}
              onChange={(batch) => update({ batch }, 'cache')}
            />
            {!devices[s.gpu].unified && (
              <>
                <Slider
                  label="Layers on CPU"
                  min={0}
                  max={s.layers - s.cards}
                  value={s.cpu}
                  onChange={(cpu) => update({ cpu }, 'stack')}
                />
                {s.experts > 0 && (
                  <Slider
                    label="GPU expert cache per layer"
                    min={s.active}
                    max={s.experts}
                    value={s.cache}
                    display={s.cache + ' / ' + s.experts}
                    onChange={(cache) => update({ cache }, 'experts')}
                  />
                )}
              </>
            )}
            <Switch
              label="Flash Attention"
              value={s.flash}
              toggle={() => update({ flash: !s.flash }, 'activation')}
            />
            {!devices[s.gpu].unified && (
              <p>
                Choose RAM or SSD for offloaded weights under Hardware. A smaller expert cache saves GPU
                memory but can require more transfers on each pass.
              </p>
            )}
          </>
        )}
        {tab === 3 && <MachineSettings s={s} update={update} />}
        {tab === 2 && (
          <>
            <div className="sampler-demo">
              <h3>{lessons[lesson].prompt} …</h3>
              <Probabilities s={s} lesson={lesson} />
            </div>
            <Slider
              label="Temperature"
              min={0.1}
              max={2}
              step={0.1}
              value={s.temperature}
              onChange={(temperature) => update({ temperature }, 'output')}
            />
            <Slider
              label="Top-K"
              min={1}
              max={5}
              value={s.topK}
              onChange={(topK) => update({ topK }, 'output')}
            />
            <Slider
              label="Top-P"
              min={0.1}
              max={1}
              step={0.05}
              value={s.topP}
              onChange={(topP) => update({ topP }, 'output')}
            />
            <Slider
              label="Max output tokens"
              min={1}
              max={8}
              value={s.limit}
              onChange={(limit) => update({ limit }, 'output')}
            />
            <Slider
              label="MTP draft length"
              min={1}
              max={4}
              value={s.draft}
              onChange={(draft) => update({ draft, mtp: true }, 'mtp')}
            />
            <p>
              The sampler uses five example scores and a repeatable draw. Draft length sets how many future
              tokens the MTP demonstration tries at once.
            </p>
          </>
        )}
      </div>
    </>
  )
}

export function Parameters({
  s,
  update,
  reset,
  lesson,
  compact = false,
}: ControlsProps & { lesson: number; reset?: () => void; compact?: boolean }) {
  const [more, setMore] = useState(false)
  return (
    <div className={'parameters' + (compact ? ' compact' : '')}>
      {!compact && (
        <div className="row heading">
          <h2>
            <SlidersHorizontal /> Parameters
          </h2>
          <button
            className="icon"
            title="Reset all parameters"
            aria-label="Reset all parameters"
            onClick={reset}
          >
            <RotateCcw size={17} />
          </button>
        </div>
      )}
      <section>
        <h3>
          <Layers /> Model
        </h3>
        <ModelSelect s={s} update={update} />
        <VariantSelect s={s} update={update} />
        <div className="field">
          <span className="label">Hardware</span>
          <DeviceSelect s={s} update={update} />
        </div>
        {models[s.model].hybrid && (
          <Segments
            label="N-gram table"
            options={['Memory', 'SSD']}
            value={s.tableOnDisk ? 'SSD' : 'Memory'}
            tip="Keep the lookup table in RAM or unified memory, or access it on SSD. SSD mode excludes OS page caching and lookup latency."
            onChange={(v) => update({ tableOnDisk: v === 'SSD' }, 'memory')}
          />
        )}
        {!checkpoint(s) && (
          <Segments
            label="Weight precision"
            tip="Each weight uses this many bits. Lower precision saves memory but can lose detail. Here INT4 uses a quarter of the weight storage of FP16."
            options={Number.isInteger(s.bits) ? [16, 8, 4] : [16, 8, 4, s.bits]}
            value={s.bits}
            display={bitsLabel}
            onChange={(bits) => update({ bits }, 'memory')}
          />
        )}
        {!!s.experts && (
          <Slider
            label={models[s.model].hybrid ? 'Routed experts' : 'Active experts'}
            tip="How many expert networks each token visits per layer. Increasing this adds work. A3B describes the approximate active parameter count at the preset settings."
            min={1}
            max={16}
            value={s.active}
            display={s.active + ' / ' + s.experts}
            onChange={(active) => update({ active, cache: Math.max(active, s.cache) }, 'experts')}
          />
        )}
      </section>
      <section>
        <h3>
          <Cpu /> Runtime
        </h3>
        <Slider
          label="Context length"
          tip="Maximum tokens per sequence. The full cache reserves this many slots per sequence. Short sliding windows cap the slots independently."
          min={0}
          max={5}
          value={Math.log2(s.context / 1024)}
          display={s.context / 1024 + 'K'}
          onChange={(x) => {
            const context = 1024 * 2 ** x
            update({ context, prefix: Math.min(s.prefix, context - 32) }, 'cache')
          }}
        />
        <Segments
          label="KV cache precision"
          tip="The precision used for stored keys and values. Lower it to fit more context in the same memory."
          options={[16, 8, 4]}
          value={s.kvBits}
          display={bitsLabel}
          onChange={(kvBits) => update({ kvBits }, 'cache')}
        />
        {!!s.experts && !devices[s.gpu].unified && (
          <Slider
            label="Expert cache"
            tip="Expert weights kept in GPU memory per layer. When a needed expert is missing, its weights travel from system RAM."
            min={s.active}
            max={s.experts}
            value={s.cache}
            display={s.cache === s.experts ? 'All' : s.cache + ' / ' + s.experts}
            onChange={(cache) => update({ cache }, 'experts')}
          />
        )}
      </section>
      <section>
        <h3>
          <Lightbulb /> Generation
        </h3>
        <Segments
          label="Reasoning effort"
          tip={
            'Adds illustrative reasoning steps before the answer. Currently ' + thinking(s) + ' extra tokens.'
          }
          options={['Off', 'Low', 'Med', 'High']}
          value={s.effort}
          onChange={(effort) => update({ effort }, 'reasoning')}
        />
        <Switch
          label="Multi-token prediction"
          tip="MTP proposes several future tokens. Watch the main model check each draft and keep the matching prefix. This is a simulated extension."
          value={s.mtp}
          toggle={() => update({ mtp: !s.mtp }, 'mtp')}
        />
      </section>
      <button className="advanced-button" onClick={() => setMore(true)}>
        <Settings2 size={17} />
        Advanced settings
      </button>
      {more && (
        <Dialog title="Advanced settings" close={() => setMore(false)}>
          <Advanced lesson={lesson} s={s} update={update} />
        </Dialog>
      )}
    </div>
  )
}
