import { useState } from 'react'

// The LLM cites sources as [n]; gpt-oss sometimes writes 【n】. Both become small chips.
const CITATION = /\[(\d+)\]|【(\d+)】/g

function AnswerText({ text }) {
  const parts = []
  let last = 0
  for (const m of text.matchAll(CITATION)) {
    if (m.index > last) parts.push(text.slice(last, m.index))
    const n = m[1] ?? m[2]
    parts.push(
      <span
        key={`${m.index}-${n}`}
        className="mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded bg-neutral-200 px-1 align-text-top text-xs font-medium text-neutral-700"
      >
        {n}
      </span>,
    )
    last = m.index + m[0].length
  }
  if (last < text.length) parts.push(text.slice(last))
  return <p className="whitespace-pre-wrap leading-relaxed">{parts}</p>
}

function Sources({ sources }) {
  const [open, setOpen] = useState(false)
  if (!sources?.length) return null
  return (
    <div className="mt-3 border-t border-neutral-200 pt-3">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="text-xs font-medium text-neutral-500 hover:text-neutral-800"
      >
        {open ? 'Hide' : 'Show'} retrieved sources ({sources.length})
      </button>
      {open && (
        <ol className="mt-2 space-y-2">
          {sources.map((s) => (
            <li key={s.n} className="rounded-lg border border-neutral-200 bg-neutral-50 p-3">
              <div className="mb-1 flex flex-wrap items-center gap-2 text-xs text-neutral-500">
                <span className="font-semibold text-neutral-700">[{s.n}]</span>
                <span>{s.doc_name}</span>
                <span>· page {s.page + 1}</span>
                {s.chunk_type && s.chunk_type !== 'text' && <span>· {s.chunk_type}</span>}
                {typeof s.score === 'number' && <span>· score {s.score.toFixed(3)}</span>}
              </div>
              <p className="max-h-48 overflow-y-auto whitespace-pre-wrap text-xs leading-relaxed text-neutral-600">
                {s.text}
              </p>
            </li>
          ))}
        </ol>
      )}
    </div>
  )
}

function AssistantMessage({ data }) {
  return (
    <div className="rounded-2xl border border-neutral-200 bg-white p-4 shadow-sm">
      {data.abstained && (
        <span className="mb-2 inline-block rounded-full bg-neutral-200 px-2 py-0.5 text-xs font-medium text-neutral-600">
          Abstained: not enough evidence in the filings
        </span>
      )}
      <AnswerText text={data.answer} />

      {data.citations?.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-2">
          {data.citations.map((c) => (
            <span
              key={`${c.doc_name}-${c.page}`}
              className="rounded-md border border-neutral-200 bg-neutral-50 px-2 py-1 text-xs text-neutral-700"
            >
              {c.doc_name} · p. {c.page_label}
            </span>
          ))}
        </div>
      )}

      <Sources sources={data.sources} />

      <div className="mt-3 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-neutral-400">
        <span>{data.config}</span>
        {data.agent && <span>agent{data.route ? `: ${data.route}` : ''}</span>}
        <span>{data.model}</span>
        <span>{(data.latency_ms / 1000).toFixed(1)} s{data.cached ? ' (cached)' : ''}</span>
      </div>
    </div>
  )
}

export default function Message({ message }) {
  if (message.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[80%] whitespace-pre-wrap rounded-2xl bg-neutral-800 px-4 py-2.5 text-sm text-white">
          {message.text}
        </div>
      </div>
    )
  }
  if (message.role === 'stopped') {
    return <div className="text-xs italic text-neutral-400">Stopped. Ask again or try another question.</div>
  }
  if (message.role === 'error') {
    return (
      <div className="rounded-2xl border border-neutral-300 bg-neutral-50 p-4 text-sm text-neutral-700">
        <span className="font-medium">Error:</span> {message.text}
      </div>
    )
  }
  return (
    <div className="text-sm">
      <AssistantMessage data={message.data} />
    </div>
  )
}
