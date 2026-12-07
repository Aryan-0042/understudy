import { type ReactNode, useEffect, useId, useState } from 'react'
import { api } from '../api'
import { CIPlot, HBars, Legend, NumbersTable, RUN1_MARK, RUN2_MARK, RunLine, Verdict } from '../components/Charts'
import type { Evaluation } from '../types'

// How it works. Written as an explanation for someone who has never seen Understudy: a one-minute summary first,
// one real failure walked through step by step, then the mechanism, then the evidence. Technical terms carry a
// definition on hover / focus (and all of them are in the glossary at the end); deeper detail sits in expanders.

const GLOSSARY: Record<string, [string, string]> = {
  provenance: ['Provenance', 'Where a value came from: measured by a working sensor, held from before, or estimated.'],
  observed: ['Observed', 'Measured right now by a sensor the engine trusts. Shown in blue.'],
  inferred: ['AI-inferred', 'Not measured. Estimated from other sensors, always with a 90% range. Shown in orange.'],
  stale: ['Stale', 'The last good measurement, held for at most about a second. Shown grey.'],
  degraded: ['Degraded', 'Measured by a sensor that is under suspicion, so it is trusted less.'],
  range: ['90% range', 'An interval that contains the true value 9 times out of 10, checked on data the models never trained on.'],
  twin: ['Digital twin', 'A simulated machine built from the parts’ datasheets. Faults can be tested safely, and the true value is always known, so results can be scored.'],
  skab: ['SKAB', 'Skoltech Anomaly Benchmark: public recordings from a real water-pump test rig (8 sensors, once per second). Used here only for evaluation.'],
  physics: ['Physics rule', 'A known relation between sensors. Example: a motor shakes once per turn, so its vibration reveals its speed.'],
  model: ['Learned model', 'A model (LightGBM) trained to predict one sensor’s reading from the other sensors. It gives a low, middle and high estimate.'],
  cusum: ['CUSUM', 'Cumulative sum: a running total of how much a sensor disagrees with the others. One odd reading does not trip it; a steady disagreement does.'],
  isolation: ['Leave-one-out', 'Re-checking the agreement with one sensor removed at a time, to find which sensor the disagreement comes from.'],
  sprt: ['Sequential test', 'Adds up evidence from the remaining sensors over time and decides only when it is strong (Wald’s sequential probability ratio test).'],
  conformal: ['Conformal calibration', 'Measure how wrong a method was on held-out data; the 90th percentile of those errors becomes the margin of the range.'],
  probation: ['Probation', 'A sensor that comes back must agree with the engine’s own estimate for a while before it is trusted again.'],
  profile: ['Device profile', 'A short YAML file that lists a device’s sensors, what each one measures and which physics rules apply. The engine itself never changes.'],
  audit: ['Audit log', 'A record of every label change, chained with SHA-256 hashes so that editing the history afterwards is detectable.'],
  tape: ['Flight-recorder tape', 'A saved session that replays to exactly the same result, check by check.'],
  heldout: ['Held-out data', 'Data kept aside and never used for training or tuning, so results measured on it are honest.'],
  prereg: ['Pre-registered', 'The pass/fail thresholds were written down and committed before the test was run.'],
  falsealarm: ['False alarm', 'A healthy sensor wrongly marked as broken.'],
  r2: ['R²', 'How well the other sensors predict one sensor: 1 means perfectly, 0 means no better than always guessing its average.'],
  ci: ['95% interval', 'The range a measured result plausibly lies in, given how many test cases were run.'],
  silent: ['Silent fault', 'A fault that sends no error: the sensor keeps reporting believable but wrong numbers (a loose mount, a slow drift).'],
}

function Term({ k, children }: { k: keyof typeof GLOSSARY; children?: ReactNode }) {
  const id = useId()
  const [term, def] = GLOSSARY[k]
  // inline, a term reads as part of the sentence; acronyms and labels keep their case
  const inline = /^([A-Z0-9]{2,}|d|AI-|R²)/.test(term) ? term : term[0].toLowerCase() + term.slice(1)
  return (
    <span className="term" tabIndex={0} aria-describedby={id}>
      {children ?? inline}
      <span className="term-pop" role="tooltip" id={id}><b>{term}.</b> {def}</span>
    </span>
  )
}

function Detail({ children }: { children: ReactNode }) {
  return <details className="tech"><summary>Technical detail</summary><div>{children}</div></details>
}

const LABEL: Record<string, string> = {
  'shaft.rpm': 'Shaft speed', 'vib.vel_rms': 'Vibration, motor', 'vib.env_bpfo': 'Bearing-defect envelope',
  'pump.vel_rms': 'Vibration, pump', 'sound.level': 'Sound level', 'motor.current': 'Motor current',
  'bearing.temp': 'Bearing temperature', 'hotspot.temp': 'Hotspot temperature', 'head.turn_rate': 'Head turn rate',
  'gait.cadence': 'Step cadence', 'view.motion': 'View motion', 'partner.visible': 'Partner in view',
  'scene.light': 'Scene brightness', 'speech.activity': 'Someone speaking',
}
const DEVICE: Record<string, string> = { 'pump-motor-twin': 'Simulated pump', 'ar-glasses-twin': 'Simulated AR glasses' }
const SWATCH = (v: string) => <rect x="1" y="3" width="12" height="8" rx="2" fill={v} />
const SECTIONS: [string, string][] = [['minute', 'In one minute'], ['problem', 'The problem'], ['walk', 'One failure, step by step'],
  ['how', 'How it works'], ['where', 'Where it runs'], ['design', 'Design choices'], ['stack', 'Under the hood'], ['evidence', 'Evidence'], ['limits', 'Limits'],
  ['glossary', 'Glossary']]

export function About({ onStory, onChecklist }: { onStory: () => void; onChecklist: () => void }) {
  const [ev, setEv] = useState<Evaluation | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { api.evaluation().then(setEv).catch((e) => setErr(String(e))) }, [])
  const jump = (id: string) => document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' })
  // The sidebar marks the chapter being read: the last one whose top has passed a line under the header.
  const [active, setActive] = useState(SECTIONS[0][0])
  useEffect(() => {
    const f = () => {
      let cur = SECTIONS[0][0]
      for (const [id] of SECTIONS) {
        const el = document.getElementById(id)
        if (el && el.getBoundingClientRect().top < window.innerHeight * 0.3) cur = id
      }
      setActive(cur)
    }
    f()
    window.addEventListener('scroll', f, { passive: true })
    return () => window.removeEventListener('scroll', f)
  }, [ev])

  return (
    <main className="gallery about">
      <div className="eyebrow accent">How it works</div>
      <h1 className="about-h1">One engine. Every value says where it came from.</h1>
      <p className="lede about-lede">A plain-language explanation of what Understudy does and why it can be trusted.
        Words with a <span className="term demo">dotted underline</span> show a short definition when you point at them;
        all of them are in the <a href="#/about" onClick={(e) => { e.preventDefault(); jump('glossary') }}>glossary</a> at the end.</p>
      <div className="about-layout">
      <nav className="about-toc" aria-label="On this page">
        <div className="eyebrow">On this page</div>
        {SECTIONS.map(([id, t], i) => (
          <a key={id} href="#/about" aria-current={active === id ? 'location' : undefined}
            onClick={(e) => { e.preventDefault(); jump(id) }}><span className="mono">{String(i + 1).padStart(2, '0')}</span> {t}</a>
        ))}
      </nav>
      <div className="about-body">

      {/* 01 ---------------------------------------------------------------------------------------- */}
      <section id="minute" className="about-sec">
        <div className="eyebrow hot">01 · In one minute</div>
        <div className="minute">
          <div>
            <h2 className="display">A stand-in for a broken sensor</h2>
            <p className="big-p">Machines are watched by sensors, and sensors fail. Understudy watches all the sensors of
              a device at once. When one breaks, it <b>notices on its own</b>, <b>works out what that sensor would have
              said</b> from the ones still working, and shows that estimate <b>clearly labelled as an estimate</b>, with
              a range that says how sure it is.</p>
            <p className="big-p">The name comes from theatre: an understudy steps in when an actor cannot perform, and the
              audience is told.</p>
          </div>
          <figure className="anno">
            <div className="qcard ai anno-card">
              <div className="top">
                <div><div className="label">Shaft speed</div><div className="qid">tachometer has failed</div></div>
                <span className="prov p-ai">AI-inferred</span>
              </div>
              <div className="val">1465<small>rpm</small></div>
              <div className="iv">90%  1464 – 1466</div>
              <div className="src">Physics rule · from motor vibration</div>
            </div>
            <ol className="anno-list">
              <li><b>The value</b>: the best estimate of the shaft speed.</li>
              <li><b>The label</b>: <Term k="inferred" />, not measured. Orange, so it cannot be mistaken for a measurement.</li>
              <li><b>The <Term k="range">range</Term></b>: the true speed is in here 9 times out of 10.</li>
              <li><b>The source</b>: which method and which sensors produced it.</li>
            </ol>
          </figure>
        </div>
      </section>

      {/* 02 ---------------------------------------------------------------------------------------- */}
      <section id="problem" className="about-sec">
        <div className="eyebrow hot">02 · The problem</div>
        <h2 className="display">Sensors fail quietly</h2>
        <div className="two">
          <ul className="about-list">
            <li><b>Most faults send no error.</b> A loose mount, a covered lens or a slowly drifting reading still
              produces believable numbers: a <Term k="silent" />.</li>
            <li><b>Systems then do one of two wrong things.</b> They stop working, or they keep showing the last number
              as if nothing had happened.</li>
            <li><b>The dangerous case is a guess shown as a measurement.</b> Someone who cannot tell them apart will
              act on a guess with full confidence.</li>
          </ul>
          <aside className="analogy">
            <div className="eyebrow">An everyday comparison</div>
            <p>A car’s speedometer cable snaps. A bad dashboard freezes at the last speed. A slightly better one goes
              blank. A good one says <q>speed estimated from GPS, ± 3 km/h</q>, keeps you driving, and tells you to fix
              the cable. Understudy is the good dashboard, for any machine.</p>
          </aside>
        </div>
      </section>

      {/* 03 ---------------------------------------------------------------------------------------- */}
      <section id="walk" className="about-sec">
        <div className="eyebrow hot">03 · One failure, step by step</div>
        <h2 className="display">A tachometer cable is cut</h2>
        <p className="note">A pump driven by a motor has seven sensors. One of them, the tachometer, counts shaft turns.
          This is the first guided story in the app, so you can watch exactly this happen.</p>
        <ol className="timeline">
          <li><span className="t mono">0 s</span><div><b>Everything works.</b> Shaft speed is measured by the tachometer
            and shown as <span className="prov p-obs">Observed</span>.</div></li>
          <li><span className="t mono">8 s</span><div><b>The cable is cut.</b> The tachometer simply stops sending. The
            engine is not told anything.</div></li>
          <li><span className="t mono">8.75 s</span><div><b>Noticed.</b> The vibration and current sensors show the shaft
            is still turning, but no pulses arrive. Tachometer: <span className="pill s-fail">Failed</span></div></li>
          <li><span className="t mono">8.75 s</span><div><b>Stand-in.</b> A motor shakes once per turn, so the strongest
            vibration frequency gives the speed (a <Term k="physics" />). Shaft speed is now{' '}
            <span className="prov p-ai">AI-inferred</span>, 1465 rpm, with a 90% range of 1464–1466.</div></li>
          <li><span className="t mono">37 s</span><div><b>Repaired, but not trusted yet.</b> The tachometer is on{' '}
            <Term k="probation">probation</Term>: for two seconds its readings must land inside the engine’s own
            estimate.</div></li>
          <li><span className="t mono">39 s</span><div><b>Trusted again.</b> Speed goes back to{' '}
            <span className="prov p-obs">Observed</span>. A short report says how often the returning readings agreed
            with the estimate, a direct check of the stand-in.</div></li>
        </ol>
        <button className="btn solid" onClick={onStory}>Watch this story in the app (1 min) →</button>
      </section>

      {/* 04 ---------------------------------------------------------------------------------------- */}
      <section id="how" className="about-sec">
        <div className="eyebrow hot">04 · How it works</div>
        <h2 className="display">Five steps, four times a second</h2>
        <p className="note">The same loop runs for every device. Pick a case to follow one value through it.</p>
        <EngineDiagram />
        <ol className="about-steps">
          <li><b>Read.</b> Raw data arrives from the device: vibration, sound, images, temperatures…
            <Detail>Packets are buffered per sensor. For demos and tests a fault injector can corrupt the raw data
              (disconnect, stuck, noise, drift, loose mount, covered lens…); the engine is never told.</Detail></li>
          <li><b>Summarise.</b> The last one or two seconds of each sensor become a few numbers, such as the strongest
            vibration frequency, how fast the camera image moves, or whether there is voice.
            <Detail>One feature plugin per kind of sensor. A <Term k="profile" /> says which plugin each sensor uses, so
              adding a device needs no change to the engine.</Detail></li>
          <li><b>Judge each sensor.</b> Obvious faults (no data, frozen values, a covered lens) are caught at once.
            Silent faults are caught by predicting each sensor from the others and watching for a disagreement that
            persists.
            <Detail>Hard rules first. Then a standardised difference between each sensor and its prediction feeds a{' '}
              <Term k="cusum" /> with hysteresis; <Term k="isolation" /> finds which sensor causes the disagreement.
              When two sensors explain each other away, both are reported “can’t tell which” and a{' '}
              <Term k="sprt" /> over the remaining sensors decides.</Detail></li>
          <li><b>Stand in.</b> For each reading of a sensor that is not trusted, use the first method whose inputs are
            healthy: a physics rule, then a learned model, then the last good value, then the long-run average.
            <Detail>The <Term k="model" /> is trained with random sensors masked out, so it still works when several are
              missing. The <Term k="range" /> comes from <Term k="conformal" />, kept separately for each method, number of
              missing sensors and age of the data.</Detail></li>
          <li><b>Label and record.</b> Each value gets its <Term k="provenance" /> and is written to a tamper-evident log.
            <Detail>A value can only be marked Observed with a token created from a healthy reading, so code cannot
              label an estimate as a measurement by mistake. Every label change goes into a hash-chained{' '}
              <Term k="audit" />, and a <Term k="tape" /> replays a session to the identical log.</Detail></li>
        </ol>
      </section>

      {/* 05 ---------------------------------------------------------------------------------------- */}
      <section id="where" className="about-sec">
        <div className="eyebrow hot">05 · Where it runs</div>
        <h2 className="display">One engine, five devices</h2>
        <p className="note">Each device is described by a short <Term k="profile" />. The engine code is the same for all.</p>
        <div className="about-cards where">
          <article className="about-card"><div className="eyebrow">Simulated</div><h3>A pump and motor</h3>
            <p>A <Term k="twin" /> with seven sensors (speed, two vibration sensors, microphone, current, temperature,
              thermal camera). Used to test every kind of fault, because the true value is always known.</p></article>
          <article className="about-card"><div className="eyebrow">Simulated</div><h3>AR glasses</h3>
            <p>A digital twin of smart glasses on a person in a café: head camera, motion sensor, five microphones. Shows
              the idea is not limited to industrial machines.</p></article>
          <article className="about-card"><div className="eyebrow">Real recordings</div><h3>A water-pump test rig</h3>
            <p><Term k="skab" /> data from a real rig. The models never saw the recordings used for scoring
              (<Term k="heldout">held-out</Term>), so the numbers show real-world behaviour.</p></article>
          <article className="about-card"><div className="eyebrow">Live</div><h3>Your phone or webcam</h3>
            <p>Real sensors streamed from a browser to this computer. Cover the camera or mute the microphone and watch
              the engine stand in, live.</p></article>
        </div>
      </section>

      {/* 06 ---------------------------------------------------------------------------------------- */}
      <section id="design" className="about-sec">
        <div className="eyebrow hot">06 · Design choices</div>
        <h2 className="display">Why it is built this way</h2>
        <div className="about-cards design">
          {[
            ['Labels enforced in code', 'A measurement label cannot be faked by a bug: it requires proof from a healthy reading. A test tries, and must fail.'],
            ['Physics before machine learning', 'Known relations are exact and do not drift with training data. The learned model covers what physics cannot.'],
            ['Honest ranges', 'Each range is checked against held-out data for that exact situation; two missing sensors never borrow the confidence of none.'],
            ['Say “can’t tell”', 'With only two disagreeing sensors either may be wrong. The engine says so and waits for evidence instead of guessing.'],
            ['One engine, many devices', 'A pump, glasses, a real test rig and a live phone run on the same code; only the profile changes.'],
            ['Replayable', 'Any session can be saved and re-run to the identical result, so every claim can be checked.'],
            ['Assistant, checked', 'You can ask questions in plain English. A language model answers (on this computer, or Google Gemini with a free key), and every number it states is checked against the engine.'],
            ['Results as measured', 'Pass/fail thresholds were written before the tests ran; failures are reported next to passes.'],
          ].map(([h, t]) => <article key={h} className="about-card"><h3>{h}</h3><p>{t}</p></article>)}
        </div>
      </section>

      {/* 07 ---------------------------------------------------------------------------------------- */}
      <section id="stack" className="about-sec">
        <div className="eyebrow hot">07 · Under the hood</div>
        <h2 className="display">Tech stack and algorithms</h2>
        <p className="note">Everything runs on one computer. No cloud service is used; the only downloads are the
          libraries themselves and, for the webcam device, the face-tracker model file.</p>
        <div className="stack-grid">
          {STACK.map(([layer, items]) => (
            <article key={layer} className="about-card"><div className="eyebrow">{layer}</div>
              <ul className="stack-list">{items.map(([name, why]) => <li key={name}><b>{name}</b><span>{why}</span></li>)}</ul></article>
          ))}
        </div>
        <h3 className="ev-h">Algorithms</h3>
        <p className="note">Each method was chosen because it answers one question reliably and can be checked. All are
          re-implemented here from the published method; no code was copied.</p>
        <div className="algo-wrap">
          <table className="algo">
            <thead><tr><th>Method</th><th>What it does here</th><th>Code</th></tr></thead>
            <tbody>{ALGOS.map(([m, w, c]) => <tr key={m}><td><b>{m}</b></td><td>{w}</td><td className="mono">{c}</td></tr>)}</tbody>
          </table>
        </div>
      </section>

      {/* 08 ---------------------------------------------------------------------------------------- */}
      <section id="evidence" className="about-sec">
        <div className="eyebrow hot">08 · Evidence</div>
        <h2 className="display">What was measured</h2>
        {err && <p className="err">Could not load the results ({err}).</p>}
        {!ev && !err && <p className="empty">Loading results…</p>}
        {ev && <Evidence ev={ev} />}
      </section>

      {/* 08 ---------------------------------------------------------------------------------------- */}
      <section id="limits" className="about-sec">
        <div className="eyebrow hot">09 · Limits</div>
        <h2 className="display">What it does not do</h2>
        <ul className="about-list">
          <li><b>Silent faults on a faulty machine.</b> When the simulated pump itself is faulty, cross-checks pause to
            avoid false alarms, so a silent sensor fault at that moment is missed. Obvious faults are still caught.</li>
          <li><b>Some readings cannot be replaced.</b> On the real test rig, pressure and voltage cannot be predicted
            from the other sensors. The engine says so and shows a wide range instead of a confident guess.</li>
          <li><b>Two sensors that only have each other.</b> Their ranges are too narrow, covering the truth only about
            half to two thirds of the time.</li>
          <li><b>Simulation is not reality.</b> The digital twins follow datasheets but were not checked against
            physical machines. The phone and webcam are calibrated per device from a short recording.</li>
        </ul>
      </section>

      {/* 09 ---------------------------------------------------------------------------------------- */}
      <section id="glossary" className="about-sec">
        <div className="eyebrow hot">10 · Glossary</div>
        <h2 className="display">Terms used here</h2>
        <dl className="gloss">
          {Object.values(GLOSSARY).sort((a, b) => a[0].localeCompare(b[0])).map(([t, d]) => (
            <div key={t}><dt>{t}</dt><dd>{d}</dd></div>
          ))}
        </dl>
        <div className="next">
          <div className="eyebrow">Where to go next</div>
          <div className="next-grid">
            <button className="next-card" onClick={onStory}><b>Try it</b><span>Play a one-minute guided story in the app.</span></button>
            <button className="next-card" onClick={onChecklist}><b>Check it</b><span>Each SNH-AI-04 requirement, how it is met, and the story that shows it.</span></button>
            <a className="next-card" href="/docs" target="_blank" rel="noreferrer"><b>Use it</b><span>The API reference: every value comes with its label, range and source.</span></a>
          </div>
        </div>
      </section>
      </div>
      </div>
    </main>
  )
}

// ---- the engine, drawn: follow one value through it --------------------------------------------------------
function EngineDiagram() {
  const [path, setPath] = useState<'ok' | 'fail'>('fail')
  const lane = (p: 'ok' | 'fail') => `eng-lane ${p} ${path === p ? 'on' : 'off'}`
  return (
    <figure className="eng">
      <div className="eng-ctl" role="group" aria-label="Follow one value">
        <span className="eyebrow">Follow one value</span>
        <button className="btn" aria-pressed={path === 'ok'} onClick={() => setPath('ok')}>Its sensor works</button>
        <button className="btn" aria-pressed={path === 'fail'} onClick={() => setPath('fail')}>Its sensor has failed</button>
      </div>
      <div className="eng-flow">
        <div className="eng-box"><div className="eyebrow">1 · Read</div><b>Raw sensor data</b><span>from the device</span></div>
        <div className="eng-arrow" aria-hidden="true" />
        <div className="eng-box"><div className="eyebrow">2 · Summarise</div><b>A few numbers per sensor</b><span>e.g. strongest vibration frequency</span></div>
        <div className="eng-arrow" aria-hidden="true" />
        <div className={`eng-box judge ${path}`}><div className="eyebrow">3 · Judge</div><b>Is this sensor working?</b>
          <span>{path === 'ok' ? 'agrees with the others → yes' : 'no data, or disagrees → no'}</span></div>
        <div className="eng-split" aria-hidden="true"><i className={path === 'ok' ? 'on' : ''} /><i className={path === 'fail' ? 'on' : ''} /></div>
        <div className="eng-lanes">
          <div className={lane('ok')}>
            <div className="eyebrow">4a · Use it</div><b>Show the sensor’s own reading</b>
            <span className="prov p-obs">Observed</span>
          </div>
          <div className={lane('fail')}>
            <div className="eyebrow">4b · Stand in</div>
            <ol className="eng-chain"><li className="used">physics rule</li><li>learned model</li><li>last value</li><li>average</li></ol>
            <span>first one that works, + a 90% range</span>
            <span className="prov p-ai">AI-inferred</span>
          </div>
        </div>
        <div className="eng-arrow" aria-hidden="true" />
        <div className="eng-box out"><div className="eyebrow">5 · Label &amp; record</div><b>Shown with its label</b><span>and written to a tamper-evident log</span></div>
      </div>
      <figcaption className="note">
        {path === 'ok'
          ? 'The sensor works: its own reading is shown, labelled Observed. In the background the engine still predicts it from the other sensors; that is how a silent fault gets noticed.'
          : 'The sensor has failed: the reading is rebuilt by the first method whose inputs are healthy (here a physics rule: speed from the motor’s vibration), given a range, and labelled AI-inferred.'}
      </figcaption>
    </figure>
  )
}

// ---- evidence: charted from the result files -------------------------------------------------------------
function ChartIntro({ shows, read }: { shows: ReactNode; read: ReactNode }) {
  return <p className="chart-intro"><b>Shows:</b> {shows} <b>Read it:</b> {read}</p>
}

function Evidence({ ev }: { ev: Evaluation }) {
  const r1 = ev.benchmark.run1?.all, r2 = ev.benchmark.run2?.all
  return (
    <>
      {r1 && r2 && <>
        <h3 className="ev-h">1 · The fault test on the simulated devices</h3>
        <p className="note">Every sensor was broken in every way it can break (96 test cases), and the devices also ran
          2.9 hours with nothing broken. The pass marks were <Term k="prereg" />. The test ran twice: <b>run 1</b> exposed
          some problems; after fixing them, <b>run 2</b> used fresh test cases.</p>
        <ChartIntro shows="three of the six checks, as a result with its 95% interval for each run."
          read={<>a mark to the right of the dashed target line passes. The bar around each mark is its <Term k="ci" />.</>} />
        <Legend items={[{ label: 'Run 1', mark: RUN1_MARK }, { label: 'Run 2 (after fixes, fresh cases)', mark: RUN2_MARK }]} />
        <CIPlot rows={[
          { label: 'Ranges contain the truth', target: 0.85, run1: { v: r1.H1.coverage, ci: r1.H1.ci95_bootstrap }, run2: { v: r2.H1.coverage, ci: r2.H1.ci95_bootstrap } },
          { label: 'Obvious faults caught ≤ 5 s', target: 0.95, run1: { v: r1.H3a.rate, ci: r1.H3a.ci95_wilson }, run2: { v: r2.H3a.rate, ci: r2.H3a.ci95_wilson } },
          { label: 'Silent faults caught ≤ 60 s', target: 0.7, run1: { v: r1.H3b.rate, ci: r1.H3b.ci95_wilson }, run2: { v: r2.H3b.rate, ci: r2.H3b.ci95_wilson } },
        ]} />
        <div className="ev-grid">
          <div>
            <h4 className="ev-h4"><Term k="falsealarm">False alarms</Term> per hour, nothing broken</h4>
            <ChartIntro shows="how often a healthy sensor was wrongly flagged." read="shorter is better; the target is at most 1 per hour." />
            <HBars unit="alarms / h" max={40} fmt={(v) => v.toFixed(v < 10 ? 1 : 0)} target={1} targetLabel="target 1 / h"
              rows={[{ label: 'Run 1', v: r1.H4.per_hour, ci: r1.H4.ci95_poisson, tone: 'faint' },
                     { label: 'Run 2', v: r2.H4.per_hour, ci: r2.H4.ci95_poisson, tone: 'ink' }]} />
          </div>
          <div>
            <h4 className="ev-h4">How wrong the shown value is during a fault</h4>
            <ChartIntro shows="typical error, as a percentage of the quantity’s normal range."
              read="the broken sensor’s own reading is what a naive system shows; Understudy’s value is far closer." />
            <HBars unit="% of normal range" max={0.16} fmt={(v) => `${(v * 100).toFixed(1)}`}
              rows={[r1, r2].flatMap((r, i) => r ? [
                { label: `Run ${i + 1} · broken sensor`, v: r.H2.median_err_sensor, tone: 'faint' as const, note: 'what a naive system would show' },
                { label: `Run ${i + 1} · last good value`, v: r.H2.median_err_hold_last, tone: 'muted' as const },
                { label: `Run ${i + 1} · Understudy`, v: r.H2.median_err_shown, tone: 'ink' as const, note: 'what the console shows' },
              ] : [])} />
          </div>
        </div>
        <h4 className="ev-h4">All six checks</h4>
        <div className="ev-verdicts">
          {[['Ranges contain the truth ≥ 85%', 'H1'], ['Closer than the broken sensor', 'H2'], ['Obvious faults ≥ 95%', 'H3a'], ['Silent faults ≥ 70%', 'H3b'], ['≤ 1 false alarm / hour', 'H4'], ['No estimate shown as a measurement', 'H5']].map(([t, k]) => (
            <div key={k} className="ev-v"><span className="mono faint">{k}</span><span>{t}</span>
              <span>R1 <Verdict pass={(r1 as unknown as Record<string, { pass: boolean }>)[k].pass} /></span>
              <span>R2 <Verdict pass={(r2 as unknown as Record<string, { pass: boolean }>)[k].pass} /></span></div>
          ))}
        </div>
        <p className="note">Run 2 fails the silent-fault check because, by design, cross-checks pause while the simulated
          pump itself is faulty (see Limits). Run 1 caught those faults but raised 29 false alarms per hour.</p>
        <NumbersTable head={['Check', 'Run 1', 'Run 2']} rows={[
          ['H1 ranges contain the truth', `${pct1(r1.H1.coverage)} [${pct1(r1.H1.ci95_bootstrap[0])}–${pct1(r1.H1.ci95_bootstrap[1])}]`, `${pct1(r2.H1.coverage)} [${pct1(r2.H1.ci95_bootstrap[0])}–${pct1(r2.H1.ci95_bootstrap[1])}]`],
          ['H2 error: shown / broken sensor', `${pct1(r1.H2.median_err_shown)} / ${pct1(r1.H2.median_err_sensor)}`, `${pct1(r2.H2.median_err_shown)} / ${pct1(r2.H2.median_err_sensor)}`],
          ['H3a obvious faults caught', `${r1.H3a.detected}/${r1.H3a.scenarios}`, `${r2.H3a.detected}/${r2.H3a.scenarios}`],
          ['H3b silent faults caught', `${r1.H3b.detected}/${r1.H3b.scenarios}`, `${r2.H3b.detected}/${r2.H3b.scenarios}`],
          ['H4 false alarms per hour', `${r1.H4.per_hour} [${r1.H4.ci95_poisson.join('–')}]`, `${r2.H4.per_hour} [${r2.H4.ci95_poisson.join('–')}]`],
          ['H5 estimates shown as measurements', String(r1.H5.provenance_violations), String(r2.H5.provenance_violations)],
        ]} />
      </>}

      {ev.skab && <>
        <h3 className="ev-h">2 · Real recordings from a test rig</h3>
        <p className="note">The <Term k="skab">SKAB</Term> water-pump rig: 8 real sensors, once per second. The models were
          trained on some recordings and scored only on {ev.skab.false_alarms.hours} hours of <Term k="heldout">held-out</Term> recordings.</p>
        <div className="ev-grid">
          <div>
            <h4 className="ev-h4">False alarms per hour, evaluation by evaluation</h4>
            <ChartIntro shows="each time the engine was improved and re-scored on the same held-out recordings." read="lower is better; point at a run to see what changed." />
            <RunLine unit="false alarms / h" points={ev.skab.history.map((h) => ({ run: h.run, v: h.false_alarms_per_hour, note: h.change }))} />
          </div>
          <div>
            <h4 className="ev-h4">If this sensor fails, can the others stand in?</h4>
            <ChartIntro shows={<>how well the other sensors predict each one (<Term k="r2" />).</>} read="longer is better; 0 means the reading cannot be replaced." />
            <Legend items={[{ label: 'can stand in', mark: SWATCH('var(--fg)') }, { label: 'partly', mark: SWATCH('var(--muted)') }, { label: 'cannot', mark: SWATCH('var(--hair-2)') }]} />
            <HBars unit="R²" max={1} fmt={(v) => v.toFixed(2)}
              rows={ev.skab.inferability.map((q) => ({ label: q.label, v: Math.max(0, q.r2), tone: q.verdict === 'good' ? 'ink' as const : q.verdict === 'partial' ? 'muted' as const : 'faint' as const,
                note: `${q.verdict}; its 90% range held ${Math.round(q.coverage_90 * 100)}% of the time` }))} />
          </div>
        </div>
        <h4 className="ev-h4">Faults deliberately injected into the real recordings</h4>
        <div className="kgrid">
          {Object.entries(ev.skab.detection).map(([k, d]) => (
            <div key={k} className="kpi"><div className="big">{d.detected}/{d.trials}</div><div className="unit">{FAULT[k] ?? k} caught</div>
              <div className="sub">typically after {d.median_s ?? '–'} s</div></div>
          ))}
          {ev.skab.condition && <div className="kpi"><div className="big">{Math.round(ev.skab.condition.accuracy_all * 100)}%</div>
            <div className="unit">machine state recognised</div><div className="sub">always guessing “normal” would get {Math.round(ev.skab.condition.majority_baseline * 100)}%</div></div>}
        </div>
        <NumbersTable head={['Reading', 'R²', 'Error vs spread', '90% range held', 'Verdict']}
          rows={ev.skab.inferability.map((q) => [q.label, q.r2.toFixed(2), q.nmae.toFixed(2), `${Math.round(q.coverage_90 * 100)}%`, q.verdict])} />
      </>}

      <h3 className="ev-h">3 · How good the trained stand-ins are</h3>
      <ChartIntro shows="for each reading, the learned model’s typical error when all the other sensors work, relative to how much that reading normally varies."
        read="shorter is better: 0.1 means the error is a tenth of the normal variation. Readings with a physics rule use it first." />
      <Legend items={[{ label: 'physics rule first, learned model as backup', mark: SWATCH('var(--fg)') }, { label: 'learned model only', mark: SWATCH('var(--muted)') }]} />
      <div className="ev-grid">
        {['pump-motor-twin', 'ar-glasses-twin'].filter((d) => ev.models[d]).map((d) => {
          const m = ev.models[d]
          return (
            <div key={d}>
              <h4 className="ev-h4">{DEVICE[d]} <span className="faint">· machine state recognised {Math.round((m.state_accuracy ?? 0) * 100)}% of the time</span></h4>
              <HBars unit="error / normal variation" max={1} fmt={(v) => v.toFixed(2)}
                rows={Object.entries(m.quantities).map(([q, v]) => ({ label: LABEL[q] ?? q, v: v.nmae ?? 0, tone: v.physics.length ? 'ink' as const : 'muted' as const,
                  note: v.physics.length ? `physics rule first: ${v.physics.join(', ')}` : 'learned model only' }))} />
            </div>
          )
        })}
      </div>

      {ev.agent && <>
        <h3 className="ev-h">4 · Asking questions in plain English</h3>
        <p className="note">A small language model on this computer answers questions about a running session (Google Gemini can
          stand in when there is no local model; the same checks apply). Its answers
          are not trusted: every number must match the engine, and every estimate must be called an estimate.</p>
        <div className="kgrid">
          <div className="kpi"><div className="big">{ev.agent.final_pass}/{ev.agent.answers}</div><div className="unit">answers pass the check</div><div className="sub">numbers match the engine; estimates labelled as estimates</div></div>
          <div className="kpi"><div className="big">{ev.agent.first_draft_pass}/{ev.agent.answers}</div><div className="unit">pass on the first try</div><div className="sub">{ev.agent.final_pass === ev.agent.answers
            ? 'the rest were fixed after one automatic retry'
            : `${ev.agent.final_pass - ev.agent.first_draft_pass} more fixed by one automatic retry; failures are shown with the check`}</div></div>
          <div className="kpi"><div className="big">{ev.agent.median_seconds} s</div><div className="unit">typical answer time</div><div className="sub">{ev.agent.model}, running on this computer</div></div>
          {ev.agent_gemini && <div className="kpi"><div className="big">{ev.agent_gemini.final_pass}/{ev.agent_gemini.answers}</div><div className="unit">same questions, Google Gemini</div><div className="sub">{ev.agent_gemini.model} with a free key, median {ev.agent_gemini.median_seconds} s; {ev.agent_gemini.first_draft_pass}/{ev.agent_gemini.answers} on the first try</div></div>}
          {ev.agent.prompt_tokens_per_answer_median != null && <div className="kpi"><div className="big">{Math.round(ev.agent.prompt_tokens_per_answer_median).toLocaleString()} / {Math.round(ev.agent.output_tokens_per_answer_median ?? 0).toLocaleString()}</div><div className="unit">tokens in / out per answer</div><div className="sub">typical; output includes the model's discarded reasoning{ev.agent.hardware?.gpu ? ` · ${ev.agent.hardware.gpu.replace('NVIDIA GeForce ', '')}, ${ev.agent.output_tokens_per_second} tokens/s` : ''}</div></div>}
        </div>
      </>}
    </>
  )
}

const STACK: [string, [string, string][]][] = [
  ['Engine', [['Python 3.12', 'the engine, training and evaluation'], ['NumPy · SciPy', 'signal processing: spectra, filters, envelopes'],
    ['LightGBM', 'the learned stand-in models and the machine-state classifier']]],
  ['Server', [['FastAPI · Uvicorn', 'HTTP API and live WebSocket streams'], ['Pydantic', 'validates every request'],
    ['orjson', 'fast JSON for 4 updates a second']]],
  ['Console', [['React 19 · TypeScript', 'this interface'], ['Vite', 'build'], ['Hand-written SVG', 'all charts, no chart library'],
    ['Geist fonts', 'bundled, works offline']]],
  ['Live devices', [['Browser APIs', 'camera, microphone (Web Audio) and motion sensors, streamed over a binary WebSocket'],
    ['MediaPipe Face Landmarker', 'face tracking in the browser, for the webcam device']]],
  ['Assistant', [['Ollama · Qwen3-4B', 'answers questions on this computer, through read-only tools'],
    ['Google Gemini (optional)', 'the same tools and checks, with a free API key, for computers without a local model'],
    ['Validator', 'checks every number and label in its answers']]],
  ['Quality', [['pytest · Hypothesis', '92 tests, including property tests that try to forge an Observed value'],
    ['Ruff · ESLint', 'linting'], ['Docker', 'one-command run']]],
]

const ALGOS: [string, string, string][] = [
  ['FFT spectrum + peak interpolation', 'Finds the strongest vibration frequency: once per shaft turn, so it gives the speed.', 'features/__init__.py'],
  ['Envelope analysis (Hilbert transform)', 'Pulls out the faint repeating knock of a damaged bearing.', 'features/__init__.py'],
  ['Phase correlation', 'Measures how far the camera image moved between frames, i.e. how fast the view turns.', 'features/wearable.py'],
  ['Normalised cross-correlation', 'Finds the simulated partner’s face in the glasses’ camera image.', 'features/wearable.py'],
  ['GCC-PHAT', 'Tells which direction a voice comes from, using the delay between two microphones.', 'features/wearable.py'],
  ['Band-energy voice detection', 'Decides whether someone is speaking.', 'features/wearable.py'],
  ['CUSUM with hysteresis (Page, 1954)', 'Adds up a sensor’s disagreement over time, so a silent fault is caught but one odd reading is not.', 'health.py'],
  ['Leave-one-out isolation', 'Removes one sensor at a time to see which one causes a disagreement.', 'engine.py'],
  ['Sequential probability ratio test (Wald, 1945)', 'When two sensors blame each other, lets the others decide once the evidence is strong.', 'engine.py'],
  ['Gradient-boosted quantile regression', 'Predicts a missing reading from the healthy sensors as a low, middle and high value.', 'infer/estimators.py'],
  ['Training with sensors masked out', 'Trains the models with random sensors hidden, so they still work when some are missing.', 'train.py'],
  ['Split conformal prediction, CQR, per-situation strata', 'Turns errors measured on held-out data into a 90% range that actually holds 90% of the time.', 'infer/conformal.py'],
  ['Normalised conformal scores (Lei et al., 2018)', 'Lets the range of a physics rule grow with the value, e.g. for fast head turns.', 'infer/estimators.py'],
  ['Adaptive conformal inference (Gibbs & Candès, 2021)', 'Widens or narrows ranges online if they start missing too often or too rarely.', 'infer/conformal.py'],
  ['Sticky hidden-Markov filter', 'Smooths the recognised machine state, so it does not flicker between states.', 'infer/state.py'],
  ['SHA-256 hash chain', 'Makes the log of every label change tamper-evident.', 'provenance.py'],
  ['Least-squares fit', 'Finds which way a phone’s gyro points and its camera’s field of view, from 90 s of its data.', 'onboard_live.py'],
  ['Wilson, Poisson and bootstrap intervals', 'Puts honest error bars on the benchmark results.', 'scripts/benchmark.py'],
]

const FAULT: Record<string, string> = { dropout: 'disconnects', stuck: 'frozen readings', drift: 'slow drifts', noise: 'noisy readings' }
const pct1 = (v: number) => `${(v * 100).toFixed(1)}%`
