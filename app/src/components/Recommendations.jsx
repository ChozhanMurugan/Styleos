/**
 * Recommendations.jsx — AQUA's recommendation panel (right side, upper half).
 *
 * Shows the top-K results with match %, category chip, price.
 * Empty state shows AQUA's greeting.
 */
import React from 'react'

function RecommendationCard({ result, rank }) {
  const { item, score, pct } = result
  const matchPct = Math.round(pct * 10) / 10  // 1 decimal

  return (
    <div className="rec-card" role="listitem">
      <div className="rec-card__rank">#{rank}</div>

      <div className="rec-card__thumb">
        {item.img ? (
          <img src={item.img} alt={item.name} loading="lazy" />
        ) : (
          <span aria-hidden="true" style={{ fontSize: '1.6rem' }}>
            {getCatIcon(item.category)}
          </span>
        )}
      </div>

      <div className="rec-card__body">
        <div className="rec-card__name">{item.name}</div>
        <div className="rec-card__meta">
          <span className="rec-card__cat">{item.sub ?? item.category}</span>
          <span className="rec-card__price">€{item.price}</span>
        </div>
        <div className="rec-card__bar-wrap" aria-label={`Match ${matchPct}%`}>
          <div
            className="rec-card__bar"
            style={{ width: `${Math.min(pct * 8, 100)}%` }}
          />
          <span className="rec-card__pct mono">{matchPct}%</span>
        </div>
      </div>
    </div>
  )
}

function getCatIcon(cat) {
  const m = { Tops:'👕', Bottoms:'👖', Dresses:'👗', Outerwear:'🧥', Shoes:'👟',
              Bags:'👜', Sportswear:'🩱', Accessories:'💍' }
  return m[cat] ?? '🏷️'
}

export default function Recommendations({ results, loading, picked }) {
  return (
    <div className="recs">
      <div className="recs__header">
        <span className="micro">AQUA Recommends</span>
        {results.length > 0 && (
          <span className="recs__count mono">{results.length} items</span>
        )}
      </div>

      {loading && (
        <div className="recs__loading" aria-live="polite">
          <div className="aqua-spinner" aria-label="Loading recommendations" />
        </div>
      )}

      {!loading && picked.length === 0 && (
        <div className="recs__empty" aria-live="polite">
          <div className="recs__aqua-greeting">
            <div className="aqua-orb-sm" aria-hidden="true" />
            <p>
              <strong>Hi, I'm AQUA.</strong><br />
              Tap items in The Rack to<br />build your taste profile.
            </p>
          </div>
        </div>
      )}

      {!loading && picked.length > 0 && results.length === 0 && (
        <div className="recs__empty">
          <span className="mono" style={{ opacity:.5 }}>No results</span>
        </div>
      )}

      {!loading && results.length > 0 && (
        <div className="recs__list" role="list" aria-label="Recommendations">
          {results.map((r, i) => (
            <RecommendationCard key={r.item.id} result={r} rank={i + 1} />
          ))}
        </div>
      )}

      <style>{`
        .recs {
          display: flex;
          flex-direction: column;
          height: 100%;
          overflow: hidden;
        }
        .recs__header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 10px 14px 8px;
          border-bottom: 1px solid rgba(127,212,245,.3);
          flex-shrink: 0;
        }
        .recs__count { font-size: 11px; color: var(--accent); }
        .recs__loading {
          flex: 1;
          display: flex;
          align-items: center;
          justify-content: center;
        }
        .aqua-spinner {
          width: 32px; height: 32px;
          border-radius: 50%;
          border: 3px solid rgba(14,165,200,.2);
          border-top-color: var(--accent);
          animation: spin .7s linear infinite;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
        .recs__empty {
          flex: 1;
          display: flex;
          align-items: center;
          justify-content: center;
          padding: 24px;
        }
        .recs__aqua-greeting {
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 12px;
          text-align: center;
          color: var(--ink);
          font-size: 14px;
          line-height: 1.55;
        }
        .aqua-orb-sm {
          width: 48px; height: 48px;
          border-radius: 50%;
          background: radial-gradient(circle at 35% 35%,
            rgba(255,255,255,.9),
            rgba(127,212,245,.8) 50%,
            rgba(14,165,200,.6));
          box-shadow: 0 0 20px rgba(14,165,200,.5), inset 0 1px 0 rgba(255,255,255,.7);
          animation: pulse 2.5s ease-in-out infinite;
        }
        @keyframes pulse {
          0%,100% { transform: scale(1); box-shadow: 0 0 20px rgba(14,165,200,.5); }
          50% { transform: scale(1.06); box-shadow: 0 0 35px rgba(14,165,200,.7); }
        }
        .recs__list {
          flex: 1;
          overflow-y: auto;
          display: flex;
          flex-direction: column;
          gap: 6px;
          padding: 10px;
        }
        .rec-card {
          display: flex;
          align-items: center;
          gap: 10px;
          background: rgba(255,255,255,.45);
          border-radius: var(--r-card);
          padding: 8px 10px;
          border: 1px solid rgba(255,255,255,.7);
          transition: transform .12s, box-shadow .12s;
        }
        .rec-card:hover { transform: translateX(2px); box-shadow: 0 4px 16px var(--shadow); }
        .rec-card__rank {
          font-family: var(--font-mono);
          font-size: 10px;
          color: var(--accent);
          width: 18px;
          flex-shrink: 0;
        }
        .rec-card__thumb {
          width: 44px; height: 44px;
          border-radius: 8px;
          background: linear-gradient(135deg,rgba(201,240,232,.5),rgba(127,212,245,.3));
          display: flex;
          align-items: center;
          justify-content: center;
          overflow: hidden;
          flex-shrink: 0;
        }
        .rec-card__thumb img { width: 100%; height: 100%; object-fit: cover; }
        .rec-card__body { flex: 1; min-width: 0; }
        .rec-card__name { font-size: 12px; font-weight: 600; color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .rec-card__meta { display: flex; gap: 6px; align-items: center; margin-top: 2px; }
        .rec-card__cat {
          font-size: 10px;
          background: rgba(127,212,245,.35);
          border-radius: 999px;
          padding: 1px 7px;
          color: var(--ink);
          font-weight: 600;
          white-space: nowrap;
        }
        .rec-card__price { font-size: 11px; color: var(--accent); font-weight: 700; }
        .rec-card__bar-wrap {
          display: flex;
          align-items: center;
          gap: 6px;
          margin-top: 4px;
        }
        .rec-card__bar {
          height: 3px;
          background: linear-gradient(90deg, var(--sky), var(--accent));
          border-radius: 2px;
          flex: 1;
          max-width: 80px;
          transition: width .3s ease;
        }
        .rec-card__pct { font-size: 10px; color: var(--accent); }
      `}</style>
    </div>
  )
}
