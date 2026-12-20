import { useCallback, useEffect, useState } from 'react'
import './App.css'

// The API address comes from the build environment (see web/.env.example).
// Only a public URL goes here: never put a database key in frontend code.
const API = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')

const percent = (value) => `${Math.round(value * 100)}%`

async function callApi(path, options) {
  const response = await fetch(`${API}${path}`, options)
  let data = null
  try {
    data = await response.json()
  } catch {
    // the server sent something that is not JSON
  }
  if (!response.ok) {
    throw new Error(data?.error || `The server answered with an error (${response.status}).`)
  }
  return data
}

function Result({ result }) {
  const merged = result.prediction === 'merged'
  const pct = Math.round(result.merged_probability * 100)
  const tone = merged ? 'merged' : 'rejected'

  return (
    <section className="panel" aria-live="polite">
      <p className={`verdict ${tone}`}>{merged ? 'Likely to be merged' : 'Likely to be rejected'}</p>
      <p className="verdict-sub">Estimated chance of being merged: {pct}%</p>

      <div
        className="meter"
        role="meter"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        aria-label="Chance of being merged"
      >
        <div className={`meter-fill ${tone}`} style={{ width: `${pct}%` }} />
        <div className="meter-tick" />
      </div>
      <div className="meter-scale">
        <span>0%</span>
        <span>50% (decision line)</span>
        <span>100%</span>
      </div>

      <dl className="facts">
        <div>
          <dt>Repository history</dt>
          <dd>
            {result.repo_merge_rate === null
              ? 'No earlier pull requests recorded.'
              : `${percent(result.repo_merge_rate)} of ${result.repo_prs.toLocaleString()} earlier pull requests were merged.`}
          </dd>
        </div>
        <div>
          <dt>Author history</dt>
          <dd>
            {result.author_known
              ? `${result.author_prs} earlier pull request${result.author_prs === 1 ? '' : 's'}, ${percent(result.author_merge_rate)} merged.`
              : 'No history for this author, so the repository rate was used instead.'}
          </dd>
        </div>
      </dl>

      <p className="caveat">
        This is a statistical estimate from past pull requests, not a review of the code itself.
      </p>
    </section>
  )
}

export default function App() {
  const [repos, setRepos] = useState([])
  const [modelInfo, setModelInfo] = useState(null)
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState('')

  const [repo, setRepo] = useState('')
  const [title, setTitle] = useState('')
  const [author, setAuthor] = useState('')

  const [submitting, setSubmitting] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')

  const loadSetup = useCallback(async () => {
    setLoading(true)
    setLoadError('')
    try {
      const [repoList, info] = await Promise.all([callApi('/repos'), callApi('/model-info')])
      setRepos(repoList)
      setModelInfo(info)
      setRepo((current) => current || repoList[0]?.name || '')
    } catch (err) {
      setLoadError(err.message === 'Failed to fetch' ? 'Could not reach the server.' : err.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadSetup()
  }, [loadSetup])

  async function handleSubmit(event) {
    event.preventDefault()
    setSubmitting(true)
    setError('')
    try {
      const data = await callApi('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ repo, title, author: author || null }),
      })
      setResult(data)
    } catch (err) {
      setResult(null)
      setError(err.message === 'Failed to fetch' ? 'Could not reach the server. Try again in a moment.' : err.message)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <main className="page">
      <header className="page-head">
        <h1>Will this pull request be merged?</h1>
        <p>
          Describe a pull request as it is opened. The model compares it with thousands of past pull
          requests and estimates the chance that it gets merged.
        </p>
      </header>

      <section className="panel">
        {loading && <p className="notice">Loading repositories. The server may take up to a minute to wake up.</p>}
        {loadError && (
          <p className="notice error">
            {loadError}
            <button type="button" onClick={loadSetup}>Try again</button>
          </p>
        )}

        <form onSubmit={handleSubmit}>
          <label className="field">
            <span>Repository</span>
            <select value={repo} onChange={(e) => setRepo(e.target.value)} disabled={!repos.length} required>
              {repos.map((r) => (
                <option key={r.name} value={r.name}>
                  {r.name}{r.language ? ` (${r.language})` : ''}
                </option>
              ))}
            </select>
          </label>

          <label className="field">
            <span>Pull request title</span>
            <input
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Fix crash when the config file is empty"
              minLength={3}
              maxLength={300}
              required
            />
          </label>

          <label className="field">
            <span>
              GitHub username <small>(optional)</small>
            </span>
            <input
              type="text"
              value={author}
              onChange={(e) => setAuthor(e.target.value)}
              placeholder="octocat"
              maxLength={100}
              autoComplete="off"
            />
          </label>

          {error && <p className="notice error">{error}</p>}

          <button className="submit" type="submit" disabled={submitting || !repo}>
            {submitting ? 'Estimating…' : 'Estimate merge chance'}
          </button>
        </form>
      </section>

      {result && <Result result={result} />}

      {modelInfo && (
        <p className="model-line">
          Model: {modelInfo.model} · test ROC-AUC {modelInfo.test_roc_auc?.toFixed(3)} (a coin flip scores{' '}
          {modelInfo.baseline_roc_auc?.toFixed(3)}) · trained on {modelInfo.train_rows.toLocaleString()} pull
          requests · data from {modelInfo.snapshot_at.slice(0, 10)}
        </p>
      )}
    </main>
  )
}