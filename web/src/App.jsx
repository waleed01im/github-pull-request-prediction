
import { useEffect, useState } from 'react'
import {
  GitBranch,
  GitPullRequest,
  BrainCircuit,
  ChevronDown,
  Activity,
  AlertCircle,
  Sun,
  Moon,
  CheckCircle2
} from 'lucide-react'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

function formatPercent(value) {
  if (value === undefined || value === null) return '—'

  const percentage = Number(value) <= 1
    ? Number(value) * 100
    : Number(value)

  return `${percentage.toFixed(2)}%`
}

function App() {
  const [theme, setTheme] = useState(
    () => localStorage.getItem('theme') || 'light'
  )

  const [repo, setRepo] = useState('')
  const [author, setAuthor] = useState('')
  const [pr, setPr] = useState('')

  const [repos, setRepos] = useState([])
  const [authors, setAuthors] = useState([])
  const [prs, setPrs] = useState([])

  const [loadingRepos, setLoadingRepos] = useState(true)
  const [loadingAuthors, setLoadingAuthors] = useState(false)
  const [loadingPrs, setLoadingPrs] = useState(false)
  const [loadingPrediction, setLoadingPrediction] = useState(false)

  const [prediction, setPrediction] = useState(null)
  const [error, setError] = useState('')

  // Apply and save theme
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    localStorage.setItem('theme', theme)
  }, [theme])

  // Fetch repositories
  useEffect(() => {
    const fetchRepos = async () => {
      try {
        const response = await fetch(`${API_URL}/repos`)
        if (!response.ok) throw new Error('Could not load repositories.')

        setRepos(await response.json())
      } catch (err) {
        setError(err.message)
      } finally {
        setLoadingRepos(false)
      }
    }

    fetchRepos()
  }, [])

  // Fetch authors when repository changes
  useEffect(() => {
    if (!repo) return

    let ignore = false

    const fetchAuthors = async () => {
      setLoadingAuthors(true)
      setError('')

      try {
        const response = await fetch(`${API_URL}/repos/${repo}/authors`)
        if (!response.ok) throw new Error('Could not load authors.')

        const data = await response.json()

        if (!ignore) setAuthors(data)
      } catch (err) {
        if (!ignore) setError(err.message)
      } finally {
        if (!ignore) setLoadingAuthors(false)
      }
    }

    fetchAuthors()

    return () => {
      ignore = true
    }
  }, [repo])

  // Fetch open PRs when author changes
  useEffect(() => {
    if (!repo || !author) return

    let ignore = false

    const fetchPRs = async () => {
      setLoadingPrs(true)
      setError('')

      try {
        const response = await fetch(
          `${API_URL}/repos/${repo}/authors/${encodeURIComponent(author)}/prs`
        )

        if (!response.ok) throw new Error('Could not load pull requests.')

        const data = await response.json()

        if (!ignore) setPrs(data)
      } catch (err) {
        if (!ignore) setError(err.message)
      } finally {
        if (!ignore) setLoadingPrs(false)
      }
    }

    fetchPRs()

    return () => {
      ignore = true
    }
  }, [repo, author])

  const selectedRepo = repos.find(
    item => String(item.id) === repo
  )

  const selectedPR = prs.find(
    item => String(item.id) === pr
  )

  // Predict selected pull request
  const handlePredict = async () => {
    if (!selectedPR || !repo || !author) return

    setLoadingPrediction(true)
    setPrediction(null)
    setError('')

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          repo_id: Number(repo),
          user_login: author,
          title: selectedPR.title,
          created_at: selectedPR.created_at
        })
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Prediction failed.')
      }

      setPrediction(data)
    } catch (err) {
      setError(err.message || 'Something went wrong.')
    } finally {
      setLoadingPrediction(false)
    }
  }

  const toggleTheme = () => {
    setTheme(current => current === 'light' ? 'dark' : 'light')
  }

  return (
    <div className="layout">

      {/* Header */}
      <header className="header">
        <div className="header-brand">
          <div className="brand-icon">
            <GitBranch size={21} />
          </div>
          <span>PR<span>Predictor</span></span>
        </div>

        <div className="header-right">
          <button
            className="theme-toggle"
            onClick={toggleTheme}
            aria-label="Toggle theme"
            title={theme === 'light' ? 'Switch to dark mode' : 'Switch to light mode'}
            type="button"
          >
            {theme === 'light'
              ? <Moon size={19} />
              : <Sun size={19} />
            }
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="main">
        <div className="content">

          {/* Page Heading */}
          <div className="page-heading">
            <div>
              <div className="page-eyebrow">ANALYSIS</div>
              <h1>PR Merge Predictor</h1>
            </div>

            <div className="heading-icon">
              <GitPullRequest size={25} />
            </div>
          </div>

          {/* KPI Cards */}
          <div className="kpi-row">

            <div className="card kpi-card">
              <div className="kpi-top">
                <span>Repositories</span>
                <GitBranch size={18} />
              </div>
              <strong>{repos.length}</strong>
              <small>Available for analysis</small>
            </div>

            <div className="card kpi-card">
              <div className="kpi-top">
                <span>Selected repository</span>
                <GitBranch size={18} />
              </div>
              <strong className="kpi-text">
                {selectedRepo ? selectedRepo.full_name : '—'}
              </strong>
              <small>Current selection</small>
            </div>

            <div className="card kpi-card">
              <div className="kpi-top">
                <span>Selected author</span>
                <Activity size={18} />
              </div>
              <strong className="kpi-text">
                {author || '—'}
              </strong>
              <small>Contributor</small>
            </div>

            <div className="card kpi-card">
              <div className="kpi-top">
                <span>Open pull requests</span>
                <GitPullRequest size={18} />
              </div>
              <strong>{prs.length}</strong>
              <small>For selected author</small>
            </div>

            <div className="card kpi-card">
              <div className="kpi-top">
                <span>Prediction model</span>
                <BrainCircuit size={18} />
              </div>
              <strong className="model-ready">Ready</strong>
              <small>Random Forest</small>
            </div>

          </div>

          {/* Prediction Workspace */}
          <div className="row row-full">
            <section className="card predictor-card">

              <div className="section-heading">
                <div>
                  <span className="section-eyebrow">
                    PREDICTION WORKSPACE
                  </span>
                  <h2>Analyze a pull request</h2>
                  <p>
                    Choose a repository, author and open pull request.
                  </p>
                </div>

                <div className="section-icon">
                  <BrainCircuit size={22} />
                </div>
              </div>

              <div className="form-grid">

                {/* Repository */}
                <div className="form-group">
                  <label htmlFor="repo">
                    <span className="field-number">01</span>
                    Repository
                  </label>

                  <div className="select-wrapper">
                    <GitBranch size={17} className="select-icon" />

                    <select
                      id="repo"
                      value={repo}
                      onChange={e => {
                        setRepo(e.target.value)
                        setAuthors([])
                        setPrs([])
                        setAuthor('')
                        setPr('')
                        setPrediction(null)
                        setError('')
                      }}
                    >
                      <option value="">
                        {loadingRepos
                          ? 'Loading repositories...'
                          : 'Select repository'}
                      </option>

                      {repos.map(item => (
                        <option key={item.id} value={item.id}>
                          {item.full_name}
                        </option>
                      ))}
                    </select>

                    <ChevronDown size={17} className="select-arrow" />
                  </div>

                  <small className="field-hint">
                    {selectedRepo
                      ? `${selectedRepo.language || 'Unknown'} · ${selectedRepo.stars ?? 0} stars`
                      : `${repos.length} repositories available`}
                  </small>
                </div>

                {/* Author */}
                <div className="form-group">
                  <label htmlFor="author">
                    <span className="field-number">02</span>
                    Author
                  </label>

                  <div className="select-wrapper">
                    <span className="author-symbol">@</span>

                    <select
                      id="author"
                      value={author}
                      disabled={!repo || loadingAuthors}
                      onChange={e => {
                        setAuthor(e.target.value)
                        setPrs([])
                        setPr('')
                        setPrediction(null)
                        setError('')
                      }}
                    >
                      <option value="">
                        {!repo
                          ? 'Select repository first'
                          : loadingAuthors
                            ? 'Loading authors...'
                            : 'Select author'}
                      </option>

                      {authors.map(item => (
                        <option key={item} value={item}>
                          {item}
                        </option>
                      ))}
                    </select>

                    <ChevronDown size={17} className="select-arrow" />
                  </div>

                  <small className="field-hint">
                    {author || 'Contributors from selected repository'}
                  </small>
                </div>

                {/* Pull Request */}
                <div className="form-group full-field">
                  <label htmlFor="pr">
                    <span className="field-number">03</span>
                    Pull Request
                  </label>

                  <div className="select-wrapper">
                    <GitPullRequest size={17} className="select-icon" />

                    <select
                      id="pr"
                      value={pr}
                      disabled={!author || loadingPrs || prs.length === 0}
                      onChange={e => {
                        setPr(e.target.value)
                        setPrediction(null)
                        setError('')
                      }}
                    >
                      <option value="">
                        {!author
                          ? 'Select author first'
                          : loadingPrs
                            ? 'Loading pull requests...'
                            : prs.length === 0
                              ? 'No open PRs available for this author'
                              : 'Select open pull request'}
                      </option>

                      {prs.map(item => (
                        <option key={item.id} value={item.id}>
                          #{item.number} — {item.title}
                        </option>
                      ))}
                    </select>

                    <ChevronDown size={17} className="select-arrow" />
                  </div>

                  <small className="field-hint">
                    Only currently open pull requests are listed.
                  </small>
                </div>

              </div>

              {/* Error */}
              {error && (
                <div className="error-message">
                  <AlertCircle size={17} />
                  {error}
                </div>
              )}

              {/* Prediction Action */}
              <div className="predict-action">
                <div className="action-info">
                  <BrainCircuit size={18} />

                  <span>
                    {loadingPrediction
                      ? 'Analyzing pull request...'
                      : selectedPR
                        ? `Ready to analyze PR #${selectedPR.number}`
                        : 'Select all three fields to continue'}
                  </span>
                </div>

                <button
                  className="predict-button"
                  onClick={handlePredict}
                  disabled={!repo || !author || !pr || loadingPrediction}
                  type="button"
                >
                  {loadingPrediction ? 'Predicting...' : 'Predict Merge'}
                  <GitPullRequest size={17} />
                </button>
              </div>


              {/* Prediction Result */}
              {prediction && (
                <div className="prediction-result">
                  <div className="result-heading">
                    <div className="result-heading-left">
                      <div className="result-icon">
                        <CheckCircle2 size={19} />
                      </div>
                      <div>
                        <h3>Prediction Result</h3>
                      </div>
                    </div>

                    <span className="result-tag">MODEL OUTPUT</span>
                  </div>

                  <div
                    className={`result-prediction ${String(prediction.prediction).toLowerCase() === "merged"
                        ? "outcome-merged"
                        : "outcome-rejected"
                      }`}
                  >
                    <div>
                      <span className="result-label">PREDICTED OUTCOME</span>
                      <strong>{String(prediction.prediction)}</strong>
                    </div>

                    <div className="outcome-icon">
                      <GitPullRequest size={27} />
                    </div>
                  </div>

                  <div className="result-probabilities">
                    <div className="probability-card">
                      <div className="probability-top">
                        <span>Merge probability</span>
                        <GitPullRequest size={17} />
                      </div>

                      <strong>{formatPercent(prediction.merge_probability)}</strong>

                      <div className="probability-bar">
                        <div
                          className="probability-fill"
                          style={{
                            width: `${Math.min(100, Math.max(0, Number(prediction.merge_probability) <= 1 ? Number(prediction.merge_probability) * 100 : Number(prediction.merge_probability)))}%`
                          }}
                        />
                      </div>
                    </div>

                    <div className="probability-card">
                      <div className="probability-top">
                        <span>Rejection probability</span>
                        <Activity size={17} />
                      </div>

                      <strong>{formatPercent(prediction.rejection_probability)}</strong>

                      <div className="probability-bar">
                        <div
                          className="probability-fill"
                          style={{
                            width: `${Math.min(100, Math.max(0, Number(prediction.rejection_probability) <= 1 ? Number(prediction.rejection_probability) * 100 : Number(prediction.rejection_probability)))}%`
                          }}
                        />
                      </div>
                    </div>
                  </div>
                </div>
              )}


            </section>
          </div>

          {/* Footer */}
          <footer className="content-footer">
            <span>
              PR PREDICTOR BY <span className="grp-name">WAVEMINDS</span>
            </span>
          </footer>

        </div>
      </main>
    </div>
  )
}

export default App
