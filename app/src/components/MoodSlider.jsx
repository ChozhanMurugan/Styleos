/**
 * MoodSlider.jsx — Temperature τ control in the dock.
 *
 * Maps "Focused ↔ Exploratory" to τ ∈ [0.02, 0.5].
 * Displays real-time perplexity and the vMF κ ≈ 1/τ.
 *
 * The telemetry labels make the math tactile for a recruiter demo.
 */
import React from 'react'

const TAU_MIN   = 0.02
const TAU_MAX   = 0.50
const TAU_DEF   = 0.07   // exported for the engine default

export { TAU_DEF }

// Slider value 0–100 → τ (log-scale feels better)
function sliderToTau(v) {
  const t = v / 100
  return TAU_MIN * Math.pow(TAU_MAX / TAU_MIN, t)
}

function tauToSlider(tau) {
  return Math.round(Math.log(tau / TAU_MIN) / Math.log(TAU_MAX / TAU_MIN) * 100)
}

export default function MoodSlider({ tau, onChange, perplexity }) {
  const sliderVal = tauToSlider(tau)
  const kappa = (1 / tau).toFixed(1)
  const eff   = perplexity?.toFixed(1) ?? '—'

  return (
    <div className="mood-slider">
      <div className="mood-slider__label-row">
        <span className="micro">Mood</span>
        <span className="mood-slider__poles">
          <span style={{ opacity: tau < 0.08 ? 1 : 0.45 }}>Focused</span>
          <span style={{ opacity: tau > 0.25 ? 1 : 0.45 }}>Exploratory</span>
        </span>
      </div>

      <div className="mood-slider__track-wrap">
        <input
          type="range"
          min={0}
          max={100}
          value={sliderVal}
          onChange={e => onChange(sliderToTau(Number(e.target.value)))}
          className="mood-slider__input"
          aria-label={`Mood: temperature τ = ${tau.toFixed(3)}, exploratory ${sliderVal}%`}
        />
      </div>

      <div className="mood-slider__telemetry">
        <span className="mood-slider__telem-item">
          <span className="micro" style={{fontSize:8}}>τ</span>
          <span className="mono">{tau.toFixed(3)}</span>
        </span>
        <span className="mood-slider__telem-item">
          <span className="micro" style={{fontSize:8}}>κ≈1/τ</span>
          <span className="mono">{kappa}</span>
        </span>
        <span className="mood-slider__telem-item">
          <span className="micro" style={{fontSize:8}}>eff. cand.</span>
          <span className="mono">{eff}</span>
        </span>
      </div>

      <style>{`
        .mood-slider {
          display: flex;
          flex-direction: column;
          gap: 4px;
          padding: 8px 16px;
          background: rgba(255,255,255,.3);
          border-radius: 14px;
          border: 1px solid rgba(255,255,255,.6);
          min-width: 220px;
        }
        .mood-slider__label-row {
          display: flex;
          align-items: center;
          justify-content: space-between;
        }
        .mood-slider__poles {
          display: flex;
          gap: 12px;
          font-size: 10px;
          font-weight: 600;
          color: var(--ink);
          transition: opacity .2s;
        }
        .mood-slider__track-wrap {
          position: relative;
        }
        .mood-slider__input {
          width: 100%;
          accent-color: var(--accent);
          height: 4px;
          cursor: pointer;
          background: linear-gradient(90deg,
            var(--accent) 0%,
            var(--mist) ${sliderVal}%,
            rgba(255,255,255,.4) ${sliderVal}%);
          border-radius: 2px;
          outline: none;
          border: none;
          -webkit-appearance: none;
        }
        .mood-slider__input::-webkit-slider-thumb {
          -webkit-appearance: none;
          width: 16px; height: 16px;
          border-radius: 50%;
          background: radial-gradient(circle at 35% 35%,
            rgba(255,255,255,.95), var(--sky) 55%, var(--accent));
          box-shadow: 0 1px 6px rgba(14,165,200,.5);
          cursor: pointer;
          border: 2px solid rgba(255,255,255,.8);
        }
        .mood-slider__input:focus-visible { outline: 2px solid var(--accent); outline-offset: 4px; border-radius: 4px; }
        .mood-slider__telemetry {
          display: flex;
          gap: 12px;
          margin-top: 2px;
        }
        .mood-slider__telem-item {
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 1px;
        }
        .mood-slider__telem-item .mono {
          font-size: 11px;
          color: var(--accent);
        }
      `}</style>
    </div>
  )
}
