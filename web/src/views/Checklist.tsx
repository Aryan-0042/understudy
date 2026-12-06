import { CAPABILITIES, EXPECTED, type Requirement } from '../capabilities'

interface Props {
  onStory: (story: string, open?: 'console' | 'engine') => void
  onOpen: (view: 'console' | 'engine') => void
}

export function Checklist({ onStory, onOpen }: Props) {
  const row = (r: Requirement, prefix: string) => (
    <tr key={r.id}>
      <th scope="row"><span className="mono faint">{prefix}{r.id}</span><div className="req">{r.official}</div></th>
      <td>{r.how}</td>
      <td className="ev">{r.evidence}</td>
      <td className="act">
        {r.story
          ? <button className="btn solid" onClick={() => onStory(r.story!, r.open)}>Show me</button>
          : r.open && <button className="btn" onClick={() => onOpen(r.open!)}>Open</button>}
      </td>
    </tr>
  )
  return (
    <main className="gallery checklist">
      <div className="eyebrow">SNH-AI-04 · SenseFusion · AI for missing-sensor intelligence</div>
      <h1>Requirement → feature → evidence</h1>
      <p className="lede">
        The six required capabilities and the expected output, in the challenge’s own words. “Show me” starts a
        guided story that demonstrates the row live. Each story’s narration is checked against the engine by the test suite.
      </p>
      <table className="req-table">
        <thead><tr><th>Required capability</th><th>How Understudy does it</th><th>Evidence</th><th /></tr></thead>
        <tbody>{CAPABILITIES.map((r) => row(r, 'C'))}</tbody>
      </table>
      <h2 className="eyebrow" style={{ margin: '34px 0 10px' }}>Expected output: “a working prototype demonstrating …”</h2>
      <table className="req-table">
        <tbody>{EXPECTED.map((r) => row(r, ''))}</tbody>
      </table>
      <p className="faint" style={{ fontSize: 13, marginTop: 18 }}>
        Honest limits: the pump is a datasheet-grounded simulation, not validated against a physical machine. Numbers
        on screen are from the simulation; held-out coverage and real-data results come from the benchmark.
      </p>
    </main>
  )
}
