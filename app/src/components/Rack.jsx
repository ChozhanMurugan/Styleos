/**
 * Rack.jsx — "The Rack" item picker (left panel).
 *
 * Displays the catalog in a grid.  Tapping a card adds it to the session picks
 * (or removes it if already selected).  Shows a selected glow + tick overlay.
 */
import React from 'react'

const CATEGORY_ORDER = [
  'Tops','Bottoms','Dresses','Outerwear','Shoes','Bags','Sportswear','Accessories'
]

function getCategoryColor(cat) {
  const map = {
    Tops: '#7FD4F5', Bottoms: '#7BC043', Dresses: '#F5A8C8',
    Outerwear: '#F5C87F', Shoes: '#C8A8F5', Bags: '#F5E07F',
    Sportswear: '#A8F5D4', Accessories: '#F5A87F',
  }
  return map[cat] ?? '#C9F0E8'
}

function ItemCard({ item, selected, onToggle }) {
  return (
    <button
      onClick={() => onToggle(item)}
      className="rack-card"
      aria-pressed={selected}
      aria-label={`${selected ? 'Remove' : 'Add'} ${item.name}`}
      style={{
        '--card-color': getCategoryColor(item.category),
      }}
    >
      <div className="rack-card__thumb">
        {item.img ? (
          <img src={item.img} alt={item.name} loading="lazy" />
        ) : (
          <div className="rack-card__silhouette" aria-hidden="true">
            {getCategorySilhouette(item.category)}
          </div>
        )}
        {selected && (
          <div className="rack-card__tick" aria-hidden="true">✓</div>
        )}
      </div>
      <div className="rack-card__meta">
        <span className="rack-card__name">{item.name}</span>
        <span className="rack-card__price">€{item.price}</span>
      </div>
    </button>
  )
}

function getCategorySilhouette(cat) {
  const icons = {
    Tops:'👕', Bottoms:'👖', Dresses:'👗', Outerwear:'🧥', Shoes:'👟',
    Bags:'👜', Sportswear:'🩱', Accessories:'💍',
  }
  return icons[cat] ?? '🏷️'
}

export default function Rack({ catalog, picked, onToggle, filter, onFilterChange }) {
  const pickedSet = new Set(picked.map(i => i.id))

  const categories = [...new Set(catalog.map(i => i.category))]
    .sort((a, b) => CATEGORY_ORDER.indexOf(a) - CATEGORY_ORDER.indexOf(b))

  const filtered = filter
    ? catalog.filter(i => i.category === filter)
    : catalog

  return (
    <section className="rack" aria-label="The Rack — item catalog">
      <header className="rack__header">
        <span className="micro">The Rack</span>
        <div className="rack__filters" role="group" aria-label="Filter by category">
          <button
            className={`rack__filter-btn${!filter ? ' active' : ''}`}
            onClick={() => onFilterChange(null)}
          >All</button>
          {categories.map(cat => (
            <button
              key={cat}
              className={`rack__filter-btn${filter === cat ? ' active' : ''}`}
              onClick={() => onFilterChange(cat === filter ? null : cat)}
              style={{ '--cat-color': getCategoryColor(cat) }}
            >{cat}</button>
          ))}
        </div>
      </header>

      <div className="rack__grid" role="list">
        {filtered.map(item => (
          <ItemCard
            key={item.id}
            item={item}
            selected={pickedSet.has(item.id)}
            onToggle={onToggle}
          />
        ))}
      </div>

      {picked.length > 0 && (
        <div className="rack__picks-bar">
          <span className="micro">{picked.length} picked</span>
          <div className="rack__picks-chips">
            {picked.map(it => (
              <button
                key={it.id}
                className="rack__chip"
                onClick={() => onToggle(it)}
                aria-label={`Remove ${it.name}`}
              >{it.name} ×</button>
            ))}
          </div>
        </div>
      )}

      <style>{`
        .rack {
          display: flex;
          flex-direction: column;
          height: 100%;
          overflow: hidden;
        }
        .rack__header {
          padding: 12px 16px 8px;
          border-bottom: 1px solid rgba(127,212,245,.3);
          flex-shrink: 0;
        }
        .rack__filters {
          display: flex;
          flex-wrap: wrap;
          gap: 4px;
          margin-top: 8px;
        }
        .rack__filter-btn {
          padding: 3px 10px;
          border-radius: 999px;
          border: 1px solid rgba(14,165,200,.3);
          background: rgba(255,255,255,.4);
          font-family: var(--font-ui);
          font-size: 11px;
          font-weight: 600;
          cursor: pointer;
          transition: background .15s, transform .1s;
          color: var(--ink);
        }
        .rack__filter-btn:hover { background: rgba(127,212,245,.5); }
        .rack__filter-btn.active {
          background: linear-gradient(180deg, rgba(200,242,255,.9), rgba(127,212,245,.8));
          border-color: var(--accent);
        }
        .rack__grid {
          flex: 1;
          overflow-y: auto;
          display: grid;
          grid-template-columns: repeat(auto-fill, minmax(96px, 1fr));
          gap: 8px;
          padding: 12px;
          align-content: start;
        }
        .rack-card {
          border: none;
          background: rgba(255,255,255,.5);
          border-radius: var(--r-card);
          cursor: pointer;
          padding: 0;
          text-align: left;
          transition: transform .15s, box-shadow .15s;
          box-shadow: 0 2px 8px var(--shadow);
          overflow: hidden;
          position: relative;
        }
        .rack-card:hover { transform: translateY(-2px); box-shadow: 0 6px 20px var(--shadow); }
        .rack-card[aria-pressed="true"] {
          box-shadow: 0 0 0 2px var(--accent), 0 6px 20px rgba(14,165,200,.3);
          background: rgba(201,240,232,.7);
        }
        .rack-card:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
        .rack-card__thumb {
          width: 100%;
          aspect-ratio: 1;
          background: linear-gradient(135deg, rgba(201,240,232,.5), rgba(127,212,245,.3));
          display: flex;
          align-items: center;
          justify-content: center;
          position: relative;
          overflow: hidden;
        }
        .rack-card__thumb img { width: 100%; height: 100%; object-fit: cover; }
        .rack-card__silhouette { font-size: 2rem; line-height: 1; }
        .rack-card__tick {
          position: absolute;
          inset: 0;
          background: rgba(14,165,200,.3);
          display: flex;
          align-items: center;
          justify-content: center;
          font-size: 1.5rem;
          color: white;
          font-weight: 700;
        }
        .rack-card__meta {
          padding: 6px 8px;
          display: flex;
          flex-direction: column;
          gap: 1px;
        }
        .rack-card__name {
          font-size: 10px;
          font-weight: 600;
          color: var(--ink);
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }
        .rack-card__price {
          font-size: 10px;
          color: var(--accent);
          font-weight: 700;
        }
        .rack__picks-bar {
          padding: 8px 12px;
          border-top: 1px solid rgba(127,212,245,.3);
          background: rgba(201,240,232,.4);
          flex-shrink: 0;
        }
        .rack__picks-chips {
          display: flex;
          flex-wrap: wrap;
          gap: 4px;
          margin-top: 4px;
        }
        .rack__chip {
          padding: 2px 8px;
          border-radius: 999px;
          border: 1px solid rgba(14,165,200,.4);
          background: rgba(14,165,200,.15);
          font-family: var(--font-ui);
          font-size: 10px;
          cursor: pointer;
          color: var(--ink);
        }
        .rack__chip:hover { background: rgba(14,165,200,.3); }
      `}</style>
    </section>
  )
}
