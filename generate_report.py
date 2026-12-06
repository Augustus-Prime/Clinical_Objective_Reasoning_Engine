#!/usr/bin/env python3
"""
Generate a standalone editorial HTML faculty report from a session summary JSON.

Usage:
    python generate_report.py path/to/session_16_summary.json
    python generate_report.py path/to/session_16_summary.json -o custom_report.html
"""

import argparse
import html
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Formatting & Data Helpers
# ---------------------------------------------------------------------------

def esc(value: Any) -> str:
    """Safely HTML-escape any value."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def format_yymmdd(date_str: Optional[str]) -> str:
    """Convert YYMMDD (e.g. '261110') to MM/DD/YY ('11/10/26')."""
    if not date_str:
        return "Date N/A"
    cleaned = re.sub(r"\D", "", str(date_str))
    if len(cleaned) == 6:
        yy, mm, dd = cleaned[0:2], cleaned[2:4], cleaned[4:6]
        return f"{mm}/{dd}/{yy}"
    if len(cleaned) == 8:
        yyyy, mm, dd = cleaned[0:4], cleaned[4:6], cleaned[6:8]
        return f"{mm}/{dd}/{yyyy[2:]}"
    return str(date_str)


def format_topic_name(topic_id: Optional[str]) -> str:
    """Convert snake_case topic_id to Title Case."""
    if not topic_id:
        return "Untitled Topic"
    return str(topic_id).replace("_", " ").strip().title()


def score_tier(score: Optional[float]) -> str:
    """Return CSS tier class based on 1-5 holistic score."""
    if score is None:
        return "unscored"
    if score < 2.5:
        return "low"
    if score < 3.5:
        return "mid"
    return "high"


def infer_table_from_event_id(event_id: Optional[str], source_file: Optional[str] = None) -> str:
    """Infer 'Table X' from source_file or event_id suffix (e.g. '017_1' -> 'Table 1')."""
    if source_file:
        m = re.search(r"table[_\s-]?(\d+)", str(source_file), re.IGNORECASE)
        if m:
            return f"Table {m.group(1)}"
    if event_id and "_" in str(event_id):
        suffix = str(event_id).rsplit("_", 1)[-1]
        if suffix.isdigit():
            return f"Table {suffix}"
    return "Table N/A"


def format_transcript_html(quote: Optional[str]) -> str:
    """Format multi-line speaker transcript quotes with bold speaker prefixes."""
    if not quote:
        return '<span class="muted-italic">Verbatim transcript quote not available.</span>'
    lines = str(quote).strip().splitlines()
    formatted_lines = []
    speaker_re = re.compile(r"^([A-Za-z0-9_]+):\s*(.*)$")
    for line in lines:
        line = line.strip()
        if not line:
            continue
        m = speaker_re.match(line)
        if m:
            speaker, text = esc(m.group(1)), esc(m.group(2))
            formatted_lines.append(
                f'<div class="quote-line"><span class="speaker-tag">{speaker}:</span> {text}</div>'
            )
        else:
            formatted_lines.append(f'<div class="quote-line">{esc(line)}</div>')
    return "".join(formatted_lines)


def build_event_lookup(data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Index all events by event_id across master_topic_list and lowest_5 topics."""
    lookup: Dict[str, Dict[str, Any]] = {}

    def ingest_events(events: Any) -> None:
        if not isinstance(events, list):
            return
        for ev in events:
            if isinstance(ev, dict) and ev.get("event_id"):
                ev_id = str(ev["event_id"])
                if ev_id not in lookup or not lookup[ev_id].get("transcript_quote"):
                    lookup[ev_id] = ev

    for topic in data.get("master_topic_list") or []:
        if isinstance(topic, dict):
            ingest_events(topic.get("events"))

    for topic in data.get("lowest_5_understanding_score_topics") or []:
        if isinstance(topic, dict):
            ingest_events(topic.get("events"))

    ingest_events(data.get("events"))
    return lookup


def extract_score_distribution(meta: Dict[str, Any]) -> Dict[int, int]:
    """Extract counts for scores 1..5 from summary_metadata.holistic_score_distribution."""
    raw = meta.get("holistic_score_distribution") or {}
    dist = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    if isinstance(raw, dict):
        for k, v in raw.items():
            m = re.search(r"([1-5])", str(k))
            if not m:
                continue
            bucket = int(m.group(1))
            if isinstance(v, (int, float)):
                dist[bucket] = int(v)
            elif isinstance(v, dict):
                dist[bucket] = int(v.get("count", v.get("value", 0)))
    return dist


def compute_vitals(
    data: Dict[str, Any],
    meta: Dict[str, Any],
    event_lookup: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Derive top KPI metrics with graceful fallbacks."""
    topics = data.get("master_topic_list") or []
    scored_topics = [
        t for t in topics
        if isinstance(t, dict)
        and t.get("holistic_understanding_score") is not None
        and t.get("scoring_status") != "insufficient_coverage"
    ]

    # Avg holistic score
    avg_score = (
        meta.get("average_holistic_understanding_score")
        or meta.get("avg_holistic_score")
        or meta.get("mean_holistic_score")
    )
    if avg_score is None and scored_topics:
        scores = [float(t["holistic_understanding_score"]) for t in scored_topics]
        avg_score = round(sum(scores) / len(scores), 2)

    # Scored / Mapped topics
    scored_count = meta.get("scored_topics_count")
    if scored_count is None:
        scored_count = len(scored_topics)
    mapped_count = meta.get("mapped_topics_count")
    if mapped_count is None:
        mapped_count = len(topics)

    # Misconceptions flagged
    misconceptions_count = (
        meta.get("total_misconceptions_flagged")
        or meta.get("misconceptions_flagged")
        or meta.get("total_misconceptions")
    )
    if misconceptions_count is None:
        # Count from events with non-empty key_misconception, or sum topic misconceptions
        ev_misc = sum(
            1 for ev in event_lookup.values()
            if (ev.get("analysis") or {}).get("key_misconception")
        )
        topic_misc = sum(
            len(t.get("misconceptions") or []) for t in topics if isinstance(t, dict)
        )
        misconceptions_count = max(ev_misc, topic_misc)

    # Events & Tables
    total_events = meta.get("total_events") or meta.get("total_academic_events") or len(event_lookup)
    tables_count = (
        meta.get("tables_analyzed")
        or meta.get("total_tables")
        or meta.get("table_count")
    )
    if tables_count is None:
        tables_found = set()
        for ev in event_lookup.values():
            tbl = infer_table_from_event_id(ev.get("event_id"), ev.get("source_file"))
            if tbl != "Table N/A":
                tables_found.add(tbl)
        tables_count = len(tables_found) if tables_found else None

    return {
        "avg_score": avg_score,
        "scored_count": scored_count,
        "mapped_count": mapped_count,
        "misconceptions_count": misconceptions_count,
        "total_events": total_events,
        "tables_count": tables_count,
    }


def render_table_spread_dots(spread_text: Any) -> str:
    """Render visual table spread dots if text matches 'X of Y'."""
    if not spread_text:
        return ""
    text = str(spread_text)
    m = re.search(r"(\d+)\s*(?:of|/)\s*(\d+)", text, re.IGNORECASE)
    if not m:
        return f'<span class="spread-pill">{esc(text)}</span>'
    active, total = int(m.group(1)), int(m.group(2))
    dots = "".join(
        f'<span class="dot {"filled" if i < active else "empty"}"></span>'
        for i in range(max(total, active))
    )
    return (
        f'<span class="spread-pill" title="{esc(text)}">'
        f'<span class="dot-group">{dots}</span>'
        f'<span>{esc(text)}</span>'
        f"</span>"
    )


# ---------------------------------------------------------------------------
# Section Renderers
# ---------------------------------------------------------------------------

def render_bar_chart(dist: Dict[int, int]) -> str:
    """Render the horizontal/vertical bar chart for holistic_score_distribution."""
    labels = {
        1: "1 · Misconception-Driven",
        2: "2 · Fragile / Major Gaps",
        3: "3 · Partial / Uneven",
        4: "4 · Solid Understanding",
        5: "5 · Mastery / Synthesis",
    }
    colors = {
        1: "bar-1",
        2: "bar-2",
        3: "bar-3",
        4: "bar-4",
        5: "bar-5",
    }
    total = sum(dist.values())
    max_val = max(dist.values()) if total > 0 else 1

    rows = []
    for score in range(1, 6):
        count = dist.get(score, 0)
        pct_of_max = (count / max_val * 100) if max_val > 0 else 0
        pct_of_total = (count / total * 100) if total > 0 else 0
        rows.append(f"""
        <div class="bar-row">
          <div class="bar-label">{esc(labels[score])}</div>
          <div class="bar-track">
            <div class="bar-fill {colors[score]}" style="width: {pct_of_max:.1f}%;"></div>
          </div>
          <div class="bar-value">
            <strong>{count}</strong>
            <span class="bar-pct">({pct_of_total:.0f}%)</span>
          </div>
        </div>
        """)

    subtitle = (
        f"Holistic table-topic score distribution across {total} scored table-topic pairs."
        if total > 0
        else "No scored table-topic pairs recorded in holistic_score_distribution."
    )
    return f"""
    <section class="panel" id="score-distribution">
      <div class="section-header">
        <h2>Understanding Score Distribution</h2>
        <p class="section-sub">{esc(subtitle)}</p>
      </div>
      <div class="bar-chart">
        {''.join(rows)}
      </div>
    </section>
    """


def render_misconception_analysis(
    data: Dict[str, Any],
    event_lookup: Dict[str, Dict[str, Any]],
) -> str:
    """Render the Misconception Analysis section with key_misconception + verbatim quote."""
    analysis = data.get("misconception_analysis") or {}
    themes = analysis.get("themes") if isinstance(analysis, dict) else []
    if not themes:
        return """
        <section class="panel" id="misconception-analysis">
          <div class="section-header">
            <h2>Misconception Analysis</h2>
            <p class="section-sub">No room-wide misconception themes were identified for this session.</p>
          </div>
        </section>
        """

    cards_html = []
    for idx, theme in enumerate(themes, start=1):
        if not isinstance(theme, dict):
            continue
        title = (
            theme.get("theme_title")
            or theme.get("title")
            or theme.get("theme")
            or theme.get("name")
            or f"Theme {idx}"
        )
        description = theme.get("description") or theme.get("summary") or ""
        root_error = theme.get("root_error_type") or ""
        table_spread = theme.get("table_spread") or ""
        linked_topics = theme.get("linked_curriculum_topics") or []
        faculty_note = (
            theme.get("faculty_action")
            or theme.get("teaching_recommendation")
            or theme.get("remediation")
            or ""
        )
        evidence_list = theme.get("supporting_evidence") or []

        # Linked curriculum topic pills
        topic_pills = []
        for lt in linked_topics:
            if isinstance(lt, dict):
                label = format_topic_name(lt.get("topic_id") or lt.get("name"))
                dim = lt.get("dimension")
                if dim:
                    label = f"{label} ({dim})"
            else:
                label = format_topic_name(str(lt))
            topic_pills.append(f'<span class="topic-chip">{esc(label)}</span>')

        # Supporting evidence items
        evidence_items = []
        for ev_item in evidence_list:
            if not isinstance(ev_item, dict):
                continue
            ev_id = str(ev_item.get("event_id") or "")
            matched_ev = event_lookup.get(ev_id, {})
            table_label = ev_item.get("table") or infer_table_from_event_id(
                ev_id, matched_ev.get("source_file")
            )
            key_misc = (
                ev_item.get("key_misconception")
                or (matched_ev.get("analysis") or {}).get("key_misconception")
                or ev_item.get("summary")
                or ""
            )
            quote = ev_item.get("transcript_quote") or matched_ev.get("transcript_quote")
            ts = matched_ev.get("timestamp_range") or ""

            meta_bits = [f'<span class="table-badge">{esc(table_label)}</span>']
            if ev_id:
                meta_bits.append(f'<span class="mono-id">Event {esc(ev_id)}</span>')
            if ts:
                meta_bits.append(f'<span class="mono-id">{esc(ts)}</span>')

            evidence_items.append(f"""
            <div class="evidence-item">
              <div class="evidence-meta">{''.join(meta_bits)}</div>
              <div class="evidence-misconception">{esc(key_misc)}</div>
              <div class="quote-box">
                <div class="quote-box-label">Verbatim Transcript</div>
                {format_transcript_html(quote)}
              </div>
            </div>
            """)

        root_tag = f'<span class="error-type-tag">{esc(root_error)}</span>' if root_error else ""
        spread_html = render_table_spread_dots(table_spread)
        topics_row = f'<div class="chip-row">{"".join(topic_pills)}</div>' if topic_pills else ""
        desc_html = f'<p class="theme-desc">{esc(description)}</p>' if description else ""
        faculty_html = (
            f'<div class="faculty-callout"><strong>Faculty Focus:</strong> {esc(faculty_note)}</div>'
            if faculty_note
            else ""
        )

        cards_html.append(f"""
        <article class="theme-card">
          <div class="theme-top">
            <div class="theme-title-wrap">
              <span class="theme-index">{idx:02d}</span>
              <h3 class="theme-title">{esc(title)}</h3>
            </div>
            <div class="theme-badges">
              {root_tag}
              {spread_html}
            </div>
          </div>
          {desc_html}
          {topics_row}
          {faculty_html}
          <details class="drawer">
            <summary>
              <span>Supporting Evidence &amp; Transcripts</span>
              <span class="drawer-count">{len(evidence_items)} {"item" if len(evidence_items) == 1 else "items"}</span>
            </summary>
            <div class="drawer-body">
              {''.join(evidence_items) if evidence_items else '<p class="muted-italic">No supporting evidence items listed.</p>'}
            </div>
          </details>
        </article>
        """)

    return f"""
    <section class="panel" id="misconception-analysis">
      <div class="section-header">
        <h2>Misconception Analysis</h2>
        <p class="section-sub">Recurring conceptual errors across tables, paired with key misconceptions and verbatim dialogue.</p>
      </div>
      <div class="theme-grid">
        {''.join(cards_html)}
      </div>
    </section>
    """


def render_table_scores_drawer(table_scores: Dict[str, Any]) -> str:
    """Render the Table Breakdown collapsible drawer."""
    if not isinstance(table_scores, dict) or not table_scores:
        return ""

    rows = []
    for table_name in sorted(table_scores.keys()):
        info = table_scores[table_name]
        if not isinstance(info, dict):
            continue
        score = info.get("score")
        tier = score_tier(float(score) if score is not None else None)
        label = info.get("label") or ""
        ev_count = info.get("event_count")
        rationale = info.get("rationale") or ""
        score_str = f"{score}/5" if score is not None else "N/A"
        ev_str = f"{ev_count} {'event' if ev_count == 1 else 'events'}" if ev_count is not None else ""

        rows.append(f"""
        <tr>
          <td class="col-table">
            <strong>{esc(table_name)}</strong>
            {f'<div class="cell-sub">{esc(ev_str)}</div>' if ev_str else ''}
          </td>
          <td class="col-score">
            <span class="score-pill tier-{tier}">{esc(score_str)}</span>
            {f'<div class="cell-label">{esc(label)}</div>' if label else ''}
          </td>
          <td class="col-rationale">{esc(rationale)}</td>
        </tr>
        """)

    return f"""
    <details class="drawer">
      <summary>
        <span>Table Breakdown</span>
        <span class="drawer-count">{len(rows)} {"table" if len(rows) == 1 else "tables"}</span>
      </summary>
      <div class="drawer-body table-wrap">
        <table class="breakdown-table">
          <thead>
            <tr>
              <th>Table</th>
              <th>Score &amp; Status</th>
              <th>Rationale</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows)}
          </tbody>
        </table>
      </div>
    </details>
    """


def render_misconceptions_drawer(
    misconceptions: List[Dict[str, Any]],
    event_lookup: Dict[str, Dict[str, Any]],
    unresolved_count: Optional[int] = None,
    resolved_count: Optional[int] = None,
) -> str:
    """Render the Misconceptions collapsible drawer for a topic."""
    if not misconceptions:
        return ""

    if unresolved_count is None:
        unresolved_count = sum(1 for m in misconceptions if (m.get("status") or "").lower() == "unresolved")
    if resolved_count is None:
        resolved_count = sum(1 for m in misconceptions if (m.get("status") or "").lower() == "resolved")

    items_html = []
    for m in misconceptions:
        if not isinstance(m, dict):
            continue
        table = m.get("table") or infer_table_from_event_id(m.get("source_event_id"))
        ev_id = str(m.get("source_event_id") or "")
        status = (m.get("status") or "unresolved").lower()
        is_trivial = bool(m.get("is_trivial_slip"))
        raw_text = m.get("raw_misconception") or m.get("summary") or ""
        summary_text = m.get("summary") or ""

        status_cls = "status-resolved" if status == "resolved" else "status-unresolved"
        status_label = "Resolved" if status == "resolved" else "Unresolved"
        trivial_badge = '<span class="trivial-badge">Trivial Slip</span>' if is_trivial else ""

        matched_ev = event_lookup.get(ev_id, {})
        quote = matched_ev.get("transcript_quote")
        ts = matched_ev.get("timestamp_range") or ""

        quote_toggle = ""
        if quote:
            quote_toggle = f"""
            <details class="nested-quote">
              <summary>View verbatim transcript{f' ({esc(ts)})' if ts else ''}</summary>
              <div class="quote-box compact">
                {format_transcript_html(quote)}
              </div>
            </details>
            """

        summary_line = ""
        if summary_text and summary_text.strip() != raw_text.strip():
            summary_line = f'<div class="misc-summary-note">{esc(summary_text)}</div>'

        items_html.append(f"""
        <div class="misc-item">
          <div class="misc-meta">
            <span class="table-badge">{esc(table)}</span>
            <span class="status-pill {status_cls}">{status_label}</span>
            {trivial_badge}
            {f'<span class="mono-id">Event {esc(ev_id)}</span>' if ev_id else ''}
          </div>
          <div class="misc-text">{esc(raw_text)}</div>
          {summary_line}
          {quote_toggle}
        </div>
        """)

    count_label = f"{unresolved_count} unresolved"
    if resolved_count:
        count_label += f", {resolved_count} resolved"

    return f"""
    <details class="drawer">
      <summary>
        <span>Misconceptions</span>
        <span class="drawer-count">{esc(count_label)}</span>
      </summary>
      <div class="drawer-body">
        {''.join(items_html)}
      </div>
    </details>
    """


def render_areas_for_improvement(
    data: Dict[str, Any],
    event_lookup: Dict[str, Dict[str, Any]],
) -> str:
    """Render Areas for Improvement from lowest_5_understanding_score_topics."""
    lowest = data.get("lowest_5_understanding_score_topics")
    if not isinstance(lowest, list) or not lowest:
        # Fallback: derive lowest 5 scored topics from master_topic_list
        scored = [
            t for t in (data.get("master_topic_list") or [])
            if isinstance(t, dict)
            and t.get("holistic_understanding_score") is not None
            and t.get("scoring_status") != "insufficient_coverage"
        ]
        scored.sort(key=lambda t: float(t["holistic_understanding_score"]))
        lowest = scored[:5]

    if not lowest:
        return """
        <section class="panel" id="areas-for-improvement">
          <div class="section-header">
            <h2>Areas for Improvement</h2>
            <p class="section-sub">No scored topics met the threshold for this section.</p>
          </div>
        </section>
        """

    cards_html = []
    for topic in lowest:
        if not isinstance(topic, dict):
            continue
        name = format_topic_name(topic.get("topic_id"))
        comp_id = topic.get("composite_numeric_id") or ""
        dimension = (topic.get("dimension") or "").replace("_", " ").title()
        score = topic.get("holistic_understanding_score")
        tier = score_tier(float(score) if score is not None else None)
        score_pct = (float(score) / 5.0 * 100) if score is not None else 0
        score_disp = f"{float(score):.2f}" if score is not None else "—"

        tables_n = topic.get("qualifying_table_count") or len(topic.get("table_scores") or {})
        events_n = topic.get("distinct_events_count") or len(topic.get("events") or [])
        unres_n = topic.get("substantive_unresolved_misconceptions_count")
        res_n = topic.get("resolved_misconceptions_count")
        misconceptions = topic.get("misconceptions") or []
        if unres_n is None:
            unres_n = sum(1 for m in misconceptions if (m.get("status") or "").lower() == "unresolved")
        if res_n is None:
            res_n = sum(1 for m in misconceptions if (m.get("status") or "").lower() == "resolved")

        table_drawer = render_table_scores_drawer(topic.get("table_scores") or {})
        misc_drawer = render_misconceptions_drawer(
            misconceptions, event_lookup, unres_n, res_n
        )

        cards_html.append(f"""
        <article class="focus-card border-{tier}">
          <div class="focus-header">
            <div class="focus-identity">
              <div class="focus-title-row">
                <h3>{esc(name)}</h3>
                {f'<span class="dim-pill">{esc(dimension)}</span>' if dimension else ''}
                {f'<span class="mono-id">{esc(comp_id)}</span>' if comp_id else ''}
              </div>
              <div class="focus-stats">
                <span class="stat-chip">{tables_n} {"Table" if tables_n == 1 else "Tables"}</span>
                <span class="stat-chip">{events_n} {"Event" if events_n == 1 else "Events"}</span>
                <span class="stat-chip stat-warn">{unres_n} Unresolved</span>
                <span class="stat-chip stat-ok">{res_n} Resolved</span>
              </div>
            </div>
            <div class="gauge-block">
              <div class="gauge-value tier-text-{tier}">{score_disp}<span class="gauge-max">/5</span></div>
              <div class="gauge-bar">
                <div class="gauge-fill tier-bg-{tier}" style="width: {score_pct:.1f}%;"></div>
              </div>
            </div>
          </div>
          <div class="drawer-stack">
            {table_drawer}
            {misc_drawer}
          </div>
        </article>
        """)

    return f"""
    <section class="panel" id="areas-for-improvement">
      <div class="section-header">
        <h2>Areas for Improvement</h2>
        <p class="section-sub">Lowest-scoring curriculum topics prioritized for faculty debrief and follow-up.</p>
      </div>
      <div class="focus-list">
        {''.join(cards_html)}
      </div>
    </section>
    """


def render_master_topic_list(
    data: Dict[str, Any],
    event_lookup: Dict[str, Dict[str, Any]],
) -> str:
    """Render the searchable, filterable, sortable Master Topic List."""
    topics = data.get("master_topic_list") or []
    dimensions = sorted({
        (t.get("dimension") or "").strip()
        for t in topics
        if isinstance(t, dict) and t.get("dimension")
    })

    dim_options = ['<option value="all">All Dimensions</option>'] + [
        f'<option value="{esc(d.lower())}">{esc(d.replace("_", " ").title())}</option>'
        for d in dimensions
    ]

    cards_html = []
    for topic in topics:
        if not isinstance(topic, dict):
            continue
        name = format_topic_name(topic.get("topic_id"))
        comp_id = topic.get("composite_numeric_id") or ""
        dim_raw = (topic.get("dimension") or "").strip()
        dim_label = dim_raw.replace("_", " ").title()

        score = topic.get("holistic_understanding_score")
        status = (topic.get("scoring_status") or "").lower()
        is_scored = score is not None and status != "insufficient_coverage"

        events = topic.get("events") or []
        events_n = topic.get("distinct_events_count")
        if events_n is None:
            events_n = len(events)

        misconceptions = topic.get("misconceptions") or []
        unres_n = topic.get("substantive_unresolved_misconceptions_count")
        if unres_n is None:
            unres_n = sum(1 for m in misconceptions if (m.get("status") or "").lower() == "unresolved")
        res_n = topic.get("resolved_misconceptions_count")
        if res_n is None:
            res_n = sum(1 for m in misconceptions if (m.get("status") or "").lower() == "resolved")

        table_scores = topic.get("table_scores") or {}
        tables_n = topic.get("qualifying_table_count") or len(table_scores)

        # Score display vs Insufficient Coverage badge
        if is_scored:
            tier = score_tier(float(score))
            score_pct = float(score) / 5.0 * 100
            score_block = f"""
            <div class="gauge-block">
              <div class="gauge-value tier-text-{tier}">{float(score):.2f}<span class="gauge-max">/5</span></div>
              <div class="gauge-bar">
                <div class="gauge-fill tier-bg-{tier}" style="width: {score_pct:.1f}%;"></div>
              </div>
            </div>
            """
            sort_score = f"{float(score):.4f}"
        else:
            score_block = """
            <div class="gauge-block">
              <span class="insufficient-badge">Insufficient Coverage</span>
              <div class="gauge-bar">
                <div class="gauge-fill tier-bg-unscored" style="width: 0%;"></div>
              </div>
            </div>
            """
            sort_score = "999"

        # Drawers inside master topic card
        table_drawer = render_table_scores_drawer(table_scores)
        misc_drawer = render_misconceptions_drawer(misconceptions, event_lookup, unres_n, res_n)

        # Events drawer
        events_drawer = ""
        if events:
            ev_rows = []
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                ev_id = str(ev.get("event_id") or "")
                tbl = infer_table_from_event_id(ev_id, ev.get("source_file"))
                ts = ev.get("timestamp_range") or ""
                ev_summary = ev.get("summary") or ""
                ev_analysis = ev.get("analysis") or {}
                ev_score = ev_analysis.get("understanding_score")
                ev_state = ev_analysis.get("cognitive_state") or ""
                ev_fac = ev_analysis.get("faculty_summary") or ""
                ev_quote = ev.get("transcript_quote")

                ev_rows.append(f"""
                <div class="event-row">
                  <div class="misc-meta">
                    <span class="table-badge">{esc(tbl)}</span>
                    {f'<span class="mono-id">Event {esc(ev_id)}</span>' if ev_id else ''}
                    {f'<span class="mono-id">{esc(ts)}</span>' if ts else ''}
                    {f'<span class="stat-chip">Event Score: {esc(ev_score)}/5</span>' if ev_score is not None else ''}
                    {f'<span class="stat-chip">{esc(ev_state)}</span>' if ev_state else ''}
                  </div>
                  {f'<div class="event-summary">{esc(ev_summary)}</div>' if ev_summary else ''}
                  {f'<div class="event-faculty"><strong>Faculty Note:</strong> {esc(ev_fac)}</div>' if ev_fac else ''}
                  {f'<details class="nested-quote"><summary>View verbatim transcript</summary><div class="quote-box compact">{format_transcript_html(ev_quote)}</div></details>' if ev_quote else ''}
                </div>
                """)
            events_drawer = f"""
            <details class="drawer">
              <summary>
                <span>Discussion Events</span>
                <span class="drawer-count">{len(ev_rows)} {"event" if len(ev_rows) == 1 else "events"}</span>
              </summary>
              <div class="drawer-body">
                {''.join(ev_rows)}
              </div>
            </details>
            """

        # Build searchable text blob
        search_blob = " ".join([
            name,
            str(topic.get("topic_id") or ""),
            comp_id,
            dim_label,
            " ".join(str(m.get("raw_misconception") or "") for m in misconceptions if isinstance(m, dict)),
            " ".join(str(v.get("rationale") or "") for v in table_scores.values() if isinstance(v, dict)),
        ]).lower()

        cards_html.append(f"""
        <article class="topic-card"
                 data-scored="{'true' if is_scored else 'false'}"
                 data-dimension="{esc(dim_raw.lower())}"
                 data-score="{sort_score}"
                 data-events="{events_n}"
                 data-misconceptions="{unres_n}"
                 data-name="{esc(name.lower())}"
                 data-search="{esc(search_blob)}">
          <div class="focus-header">
            <div class="focus-identity">
              <div class="focus-title-row">
                <h3>{esc(name)}</h3>
                {f'<span class="dim-pill">{esc(dim_label)}</span>' if dim_label else ''}
                {f'<span class="mono-id">{esc(comp_id)}</span>' if comp_id else ''}
              </div>
              <div class="focus-stats">
                <span class="stat-chip">{tables_n} {"Table" if tables_n == 1 else "Tables"}</span>
                <span class="stat-chip">{events_n} {"Event" if events_n == 1 else "Events"}</span>
                {f'<span class="stat-chip stat-warn">{unres_n} Unresolved</span>' if unres_n else '<span class="stat-chip">0 Unresolved</span>'}
              </div>
            </div>
            {score_block}
          </div>
          <div class="drawer-stack">
            {table_drawer}
            {misc_drawer}
            {events_drawer}
          </div>
        </article>
        """)

    return f"""
    <section class="panel" id="master-topics">
      <div class="section-header">
        <h2>Master Topic List</h2>
        <p class="section-sub">All mapped curriculum topics discussed during the session, including those below the holistic scoring threshold.</p>
      </div>

      <div class="controls-bar">
        <input type="search" id="topicSearch" class="control-input" placeholder="Search topics, IDs, misconceptions, rationales…" aria-label="Search topics">
        <select id="dimensionFilter" class="control-select" aria-label="Filter by dimension">
          {''.join(dim_options)}
        </select>
        <select id="sortSelect" class="control-select" aria-label="Sort topics">
          <option value="score-asc">Sort: Holistic Score (Low → High)</option>
          <option value="score-desc">Sort: Holistic Score (High → Low)</option>
          <option value="misc-desc">Sort: Most Unresolved Misconceptions</option>
          <option value="events-desc">Sort: Most Events</option>
          <option value="name-asc">Sort: Alphabetical (A → Z)</option>
        </select>
        <label class="toggle-chip">
          <input type="checkbox" id="scoredOnlyToggle">
          <span>Scored Only</span>
        </label>
      </div>

      <div class="results-meta" id="resultsMeta">Showing {len(cards_html)} of {len(cards_html)} topics</div>

      <div class="topic-list" id="topicList">
        {''.join(cards_html)}
      </div>
      <div class="empty-state" id="emptyState" style="display:none;">
        No topics match the current filters.
      </div>
    </section>
    """


# ---------------------------------------------------------------------------
# Full HTML Assembly
# ---------------------------------------------------------------------------

def generate_html_report(data: Dict[str, Any]) -> str:
    meta = data.get("summary_metadata") or {}
    session_name = meta.get("session_name") or "Session Report"
    formatted_date = format_yymmdd(meta.get("date"))
    event_lookup = build_event_lookup(data)
    vitals = compute_vitals(data, meta, event_lookup)
    score_dist = extract_score_distribution(meta)

    avg_disp = f"{vitals['avg_score']:.2f}" if vitals["avg_score"] is not None else "N/A"
    avg_tier = score_tier(vitals["avg_score"])
    events_sub = (
        f"across {vitals['tables_count']} tables"
        if vitals["tables_count"]
        else "total academic events"
    )

    bar_chart_html = render_bar_chart(score_dist)
    misconceptions_html = render_misconception_analysis(data, event_lookup)
    improvement_html = render_areas_for_improvement(data, event_lookup)
    master_list_html = render_master_topic_list(data, event_lookup)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{esc(session_name)} — Faculty Session Report</title>
  <style>
    :root {{
      --bg: #FAF7F2;
      --paper: #FFFFFF;
      --paper-alt: #F4EFE6;
      --border: #E4DDD0;
      --border-strong: #CFC6B5;
      --ink: #1F2421;
      --ink-muted: #5C635E;
      --accent: #2B4162;
      --low: #B84A39;
      --low-bg: #FBECE9;
      --mid: #B87D1E;
      --mid-bg: #FDF4E3;
      --high: #2F7553;
      --high-bg: #E9F5EE;
      --unscored: #7A807C;
      --unscored-bg: #EFECE6;
      --font-serif: Georgia, "Iowan Old Style", "Times New Roman", serif;
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --radius: 8px;
    }}

    * {{ box-sizing: border-box; }}

    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--font-sans);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }}

    .container {{
      max-width: 1080px;
      margin: 0 auto;
      padding: 2.25rem 1.5rem 4rem;
    }}

    /* Header */
    .report-header {{
      border-bottom: 2px solid var(--ink);
      padding-bottom: 1.25rem;
      margin-bottom: 1.75rem;
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 1rem;
      flex-wrap: wrap;
    }}
    .kicker {{
      font-size: 0.75rem;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      color: var(--accent);
      font-weight: 700;
      margin-bottom: 0.35rem;
    }}
    h1 {{
      font-family: var(--font-serif);
      font-size: 2rem;
      line-height: 1.15;
      margin: 0;
      font-weight: 700;
      color: var(--ink);
    }}
    .header-meta {{
      text-align: right;
      font-size: 0.9rem;
      color: var(--ink-muted);
    }}
    .header-date {{
      font-family: var(--font-mono);
      font-size: 0.95rem;
      font-weight: 600;
      color: var(--ink);
      background: var(--paper-alt);
      border: 1px solid var(--border);
      padding: 0.3rem 0.65rem;
      border-radius: 6px;
      display: inline-block;
    }}

    /* Overview Vitals */
    .vitals-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 1rem;
      margin-bottom: 1.75rem;
    }}
    .vital-card {{
      background: var(--paper);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1rem 1.15rem;
    }}
    .vital-label {{
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-muted);
      font-weight: 600;
    }}
    .vital-value {{
      font-family: var(--font-serif);
      font-size: 1.85rem;
      font-weight: 700;
      margin: 0.2rem 0 0.1rem;
      line-height: 1.1;
    }}
    .vital-sub {{
      font-size: 0.8rem;
      color: var(--ink-muted);
    }}

    /* Panels & Section Headers */
    .panel {{
      background: var(--paper);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1.5rem;
      margin-bottom: 1.75rem;
    }}
    .section-header {{
      margin-bottom: 1.15rem;
      border-bottom: 1px solid var(--border);
      padding-bottom: 0.75rem;
    }}
    .section-header h2 {{
      font-family: var(--font-serif);
      font-size: 1.35rem;
      margin: 0 0 0.25rem;
    }}
    .section-sub {{
      margin: 0;
      font-size: 0.9rem;
      color: var(--ink-muted);
    }}

    /* Bar Chart */
    .bar-chart {{
      display: flex;
      flex-direction: column;
      gap: 0.65rem;
    }}
    .bar-row {{
      display: grid;
      grid-template-columns: 205px 1fr 78px;
      align-items: center;
      gap: 0.85rem;
    }}
    .bar-label {{
      font-size: 0.86rem;
      font-weight: 500;
      color: var(--ink);
    }}
    .bar-track {{
      height: 16px;
      background: var(--paper-alt);
      border-radius: 999px;
      overflow: hidden;
      border: 1px solid var(--border);
    }}
    .bar-fill {{
      height: 100%;
      border-radius: 999px;
      transition: width 0.3s ease;
    }}
    .bar-1 {{ background: #9E3426; }}
    .bar-2 {{ background: var(--low); }}
    .bar-3 {{ background: var(--mid); }}
    .bar-4 {{ background: #4F8D6E; }}
    .bar-5 {{ background: var(--high); }}
    .bar-value {{
      text-align: right;
      font-size: 0.86rem;
      font-family: var(--font-mono);
    }}
    .bar-pct {{
      color: var(--ink-muted);
      font-size: 0.78rem;
    }}

    /* Misconception Themes */
    .theme-grid {{
      display: flex;
      flex-direction: column;
      gap: 1rem;
    }}
    .theme-card {{
      border: 1px solid var(--border);
      border-left: 4px solid var(--accent);
      border-radius: var(--radius);
      padding: 1.1rem 1.2rem;
      background: #FFFEFC;
    }}
    .theme-top {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 0.75rem;
      flex-wrap: wrap;
      margin-bottom: 0.5rem;
    }}
    .theme-title-wrap {{
      display: flex;
      align-items: baseline;
      gap: 0.55rem;
    }}
    .theme-index {{
      font-family: var(--font-mono);
      font-size: 0.8rem;
      font-weight: 700;
      color: var(--accent);
    }}
    .theme-title {{
      font-family: var(--font-serif);
      font-size: 1.08rem;
      margin: 0;
    }}
    .theme-badges {{
      display: flex;
      align-items: center;
      gap: 0.5rem;
      flex-wrap: wrap;
    }}
    .error-type-tag {{
      font-size: 0.74rem;
      font-weight: 600;
      background: var(--low-bg);
      color: var(--low);
      border: 1px solid #EAC7C0;
      padding: 0.18rem 0.55rem;
      border-radius: 999px;
    }}
    .spread-pill {{
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      font-size: 0.75rem;
      font-weight: 600;
      color: var(--ink-muted);
      background: var(--paper-alt);
      border: 1px solid var(--border);
      padding: 0.18rem 0.55rem;
      border-radius: 999px;
    }}
    .dot-group {{
      display: inline-flex;
      gap: 3px;
    }}
    .dot {{
      width: 7px;
      height: 7px;
      border-radius: 50%;
      display: inline-block;
    }}
    .dot.filled {{ background: var(--low); }}
    .dot.empty {{ background: #D8D1C4; }}

    .theme-desc {{
      margin: 0.35rem 0 0.65rem;
      font-size: 0.92rem;
      color: var(--ink);
    }}
    .chip-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
      margin-bottom: 0.75rem;
    }}
    .topic-chip {{
      font-size: 0.75rem;
      background: var(--paper-alt);
      border: 1px solid var(--border);
      color: var(--accent);
      padding: 0.15rem 0.5rem;
      border-radius: 4px;
      font-weight: 500;
    }}
    .faculty-callout {{
      font-size: 0.87rem;
      background: #F3F6FA;
      border-left: 3px solid var(--accent);
      padding: 0.55rem 0.75rem;
      border-radius: 4px;
      margin-bottom: 0.75rem;
    }}

    /* Supporting Evidence & Quotes */
    .evidence-item {{
      padding: 0.8rem 0;
      border-bottom: 1px solid var(--border);
    }}
    .evidence-item:last-child {{ border-bottom: none; padding-bottom: 0; }}
    .evidence-item:first-child {{ padding-top: 0.2rem; }}
    .evidence-meta, .misc-meta {{
      display: flex;
      align-items: center;
      gap: 0.45rem;
      flex-wrap: wrap;
      margin-bottom: 0.35rem;
    }}
    .evidence-misconception {{
      font-size: 0.92rem;
      font-weight: 600;
      color: var(--ink);
      margin-bottom: 0.5rem;
    }}
    .quote-box {{
      background: var(--bg);
      border: 1px solid var(--border);
      border-left: 3px solid var(--border-strong);
      border-radius: 6px;
      padding: 0.65rem 0.85rem;
      font-size: 0.84rem;
      color: #363C38;
    }}
    .quote-box.compact {{
      margin-top: 0.4rem;
      padding: 0.55rem 0.75rem;
    }}
    .quote-box-label {{
      font-size: 0.7rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-muted);
      font-weight: 700;
      margin-bottom: 0.35rem;
    }}
    .quote-line {{ margin-bottom: 0.28rem; }}
    .quote-line:last-child {{ margin-bottom: 0; }}
    .speaker-tag {{
      font-family: var(--font-mono);
      font-size: 0.78rem;
      font-weight: 700;
      color: var(--accent);
    }}

    /* Focus Cards & Topic Cards */
    .focus-list, .topic-list {{
      display: flex;
      flex-direction: column;
      gap: 1rem;
    }}
    .focus-card, .topic-card {{
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1.1rem 1.2rem;
      background: #FFFEFC;
    }}
    .border-low {{ border-left: 4px solid var(--low); }}
    .border-mid {{ border-left: 4px solid var(--mid); }}
    .border-high {{ border-left: 4px solid var(--high); }}

    .focus-header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 1rem;
      flex-wrap: wrap;
      margin-bottom: 0.85rem;
    }}
    .focus-title-row {{
      display: flex;
      align-items: center;
      gap: 0.5rem;
      flex-wrap: wrap;
      margin-bottom: 0.4rem;
    }}
    .focus-title-row h3 {{
      font-family: var(--font-serif);
      font-size: 1.1rem;
      margin: 0;
    }}
    .focus-stats {{
      display: flex;
      gap: 0.4rem;
      flex-wrap: wrap;
    }}
    .dim-pill {{
      font-size: 0.74rem;
      font-weight: 600;
      background: #EBF0F7;
      color: var(--accent);
      padding: 0.14rem 0.5rem;
      border-radius: 999px;
    }}
    .mono-id {{
      font-family: var(--font-mono);
      font-size: 0.74rem;
      color: var(--ink-muted);
    }}
    .stat-chip {{
      font-size: 0.75rem;
      background: var(--paper-alt);
      border: 1px solid var(--border);
      color: var(--ink-muted);
      padding: 0.12rem 0.5rem;
      border-radius: 4px;
      font-weight: 500;
    }}
    .stat-warn {{
      background: var(--low-bg);
      border-color: #EAC7C0;
      color: var(--low);
    }}
    .stat-ok {{
      background: var(--high-bg);
      border-color: #C3E1D1;
      color: var(--high);
    }}

    /* Score Gauge & Insufficient Coverage */
    .gauge-block {{
      min-width: 155px;
      text-align: right;
    }}
    .gauge-value {{
      font-family: var(--font-serif);
      font-size: 1.35rem;
      font-weight: 700;
      line-height: 1.1;
      margin-bottom: 0.3rem;
    }}
    .gauge-max {{
      font-family: var(--font-sans);
      font-size: 0.8rem;
      color: var(--ink-muted);
      font-weight: 500;
    }}
    .gauge-bar {{
      height: 7px;
      background: var(--paper-alt);
      border-radius: 999px;
      overflow: hidden;
      border: 1px solid var(--border);
    }}
    .gauge-fill {{ height: 100%; border-radius: 999px; }}
    .tier-text-low {{ color: var(--low); }}
    .tier-text-mid {{ color: var(--mid); }}
    .tier-text-high {{ color: var(--high); }}
    .tier-bg-low {{ background: var(--low); }}
    .tier-bg-mid {{ background: var(--mid); }}
    .tier-bg-high {{ background: var(--high); }}
    .tier-bg-unscored {{ background: var(--unscored); }}

    .insufficient-badge {{
      display: inline-block;
      font-size: 0.74rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      background: var(--unscored-bg);
      color: var(--unscored);
      border: 1px solid var(--border-strong);
      padding: 0.2rem 0.55rem;
      border-radius: 999px;
      margin-bottom: 0.35rem;
    }}

    /* Collapsible Drawers */
    .drawer-stack {{
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
    }}
    details.drawer {{
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--paper);
    }}
    details.drawer > summary {{
      list-style: none;
      cursor: pointer;
      padding: 0.55rem 0.85rem;
      font-size: 0.86rem;
      font-weight: 600;
      color: var(--accent);
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: var(--paper-alt);
      border-radius: 5px;
      user-select: none;
    }}
    details.drawer[open] > summary {{
      border-bottom: 1px solid var(--border);
      border-bottom-left-radius: 0;
      border-bottom-right-radius: 0;
    }}
    details.drawer > summary::-webkit-details-marker {{ display: none; }}
    details.drawer > summary::before {{
      content: "▸";
      margin-right: 0.45rem;
      display: inline-block;
      transition: transform 0.15s ease;
    }}
    details.drawer[open] > summary::before {{
      transform: rotate(90deg);
    }}
    .drawer-count {{
      font-family: var(--font-mono);
      font-size: 0.76rem;
      color: var(--ink-muted);
      font-weight: 500;
      margin-left: auto;
    }}
    .drawer-body {{
      padding: 0.75rem 0.9rem;
    }}

    /* Table Breakdown */
    .table-wrap {{ overflow-x: auto; }}
    .breakdown-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.86rem;
    }}
    .breakdown-table th {{
      text-align: left;
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-muted);
      border-bottom: 1px solid var(--border-strong);
      padding: 0.4rem 0.6rem;
    }}
    .breakdown-table td {{
      padding: 0.6rem;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    .breakdown-table tr:last-child td {{ border-bottom: none; }}
    .col-table {{ width: 110px; white-space: nowrap; }}
    .col-score {{ width: 185px; }}
    .cell-sub {{ font-size: 0.76rem; color: var(--ink-muted); }}
    .cell-label {{ font-size: 0.76rem; color: var(--ink-muted); margin-top: 0.2rem; }}
    .score-pill {{
      display: inline-block;
      font-family: var(--font-mono);
      font-size: 0.78rem;
      font-weight: 700;
      padding: 0.12rem 0.45rem;
      border-radius: 4px;
    }}
    .score-pill.tier-low {{ background: var(--low-bg); color: var(--low); }}
    .score-pill.tier-mid {{ background: var(--mid-bg); color: var(--mid); }}
    .score-pill.tier-high {{ background: var(--high-bg); color: var(--high); }}
    .score-pill.tier-unscored {{ background: var(--unscored-bg); color: var(--unscored); }}

    /* Misconceptions & Events inside Drawers */
    .misc-item, .event-row {{
      padding: 0.65rem 0;
      border-bottom: 1px solid var(--border);
    }}
    .misc-item:last-child, .event-row:last-child {{ border-bottom: none; padding-bottom: 0; }}
    .misc-item:first-child, .event-row:first-child {{ padding-top: 0.1rem; }}
    .table-badge {{
      font-size: 0.74rem;
      font-weight: 700;
      background: var(--accent);
      color: #FFFFFF;
      padding: 0.12rem 0.48rem;
      border-radius: 4px;
    }}
    .status-pill {{
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      padding: 0.12rem 0.48rem;
      border-radius: 999px;
    }}
    .status-unresolved {{ background: var(--low-bg); color: var(--low); }}
    .status-resolved {{ background: var(--high-bg); color: var(--high); }}
    .trivial-badge {{
      font-size: 0.72rem;
      background: var(--paper-alt);
      color: var(--ink-muted);
      border: 1px solid var(--border);
      padding: 0.1rem 0.45rem;
      border-radius: 999px;
    }}
    .misc-text, .event-summary {{
      font-size: 0.89rem;
      color: var(--ink);
    }}
    .misc-summary-note {{
      font-size: 0.82rem;
      color: var(--ink-muted);
      margin-top: 0.25rem;
    }}
    .event-faculty {{
      font-size: 0.83rem;
      color: var(--accent);
      margin-top: 0.3rem;
    }}
    details.nested-quote {{
      margin-top: 0.4rem;
    }}
    details.nested-quote > summary {{
      cursor: pointer;
      font-size: 0.78rem;
      color: var(--ink-muted);
      font-weight: 600;
    }}
    .muted-italic {{
      color: var(--ink-muted);
      font-style: italic;
      font-size: 0.86rem;
    }}

    /* Controls Bar */
    .controls-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.6rem;
      align-items: center;
      margin-bottom: 0.75rem;
    }}
    .control-input {{
      flex: 1 1 240px;
      padding: 0.5rem 0.75rem;
      border: 1px solid var(--border-strong);
      border-radius: 6px;
      font-size: 0.88rem;
      background: var(--paper);
      color: var(--ink);
    }}
    .control-select {{
      padding: 0.5rem 0.65rem;
      border: 1px solid var(--border-strong);
      border-radius: 6px;
      font-size: 0.86rem;
      background: var(--paper);
      color: var(--ink);
    }}
    .toggle-chip {{
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      padding: 0.48rem 0.75rem;
      border: 1px solid var(--border-strong);
      border-radius: 6px;
      background: var(--paper-alt);
      font-size: 0.85rem;
      font-weight: 600;
      cursor: pointer;
      user-select: none;
    }}
    .results-meta {{
      font-size: 0.82rem;
      color: var(--ink-muted);
      margin-bottom: 0.85rem;
    }}
    .empty-state {{
      text-align: center;
      padding: 2rem;
      color: var(--ink-muted);
      border: 1px dashed var(--border-strong);
      border-radius: var(--radius);
    }}

    @media (max-width: 680px) {{
      .bar-row {{ grid-template-columns: 1fr; gap: 0.25rem; }}
      .bar-value {{ text-align: left; }}
      .gauge-block {{ text-align: left; }}
      .header-meta {{ text-align: left; }}
    }}

    @media print {{
      body {{ background: #FFFFFF; }}
      .container {{ max-width: 100%; padding: 0; }}
      .controls-bar {{ display: none; }}
      .panel, .focus-card, .theme-card, .topic-card {{ break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header class="report-header">
      <div>
        <div class="kicker">Faculty Session Report</div>
        <h1>{esc(session_name)}</h1>
      </div>
      <div class="header-meta">
        <div class="header-date">{esc(formatted_date)}</div>
      </div>
    </header>

    <section class="vitals-grid" aria-label="Session Overview">
      <div class="vital-card">
        <div class="vital-label">Avg Holistic Score</div>
        <div class="vital-value tier-text-{avg_tier}">{esc(avg_disp)}</div>
        <div class="vital-sub">out of 5.00 scale</div>
      </div>
      <div class="vital-card">
        <div class="vital-label">Scored / Mapped Topics</div>
        <div class="vital-value">{vitals['scored_count']} / {vitals['mapped_count']}</div>
        <div class="vital-sub">met holistic coverage gate</div>
      </div>
      <div class="vital-card">
        <div class="vital-label">Misconceptions Flagged</div>
        <div class="vital-value">{vitals['misconceptions_count']}</div>
        <div class="vital-sub">logged across session</div>
      </div>
      <div class="vital-card">
        <div class="vital-label">Discussion Events</div>
        <div class="vital-value">{vitals['total_events']}</div>
        <div class="vital-sub">{esc(events_sub)}</div>
      </div>
    </section>

    {bar_chart_html}
    {misconceptions_html}
    {improvement_html}
    {master_list_html}
  </div>

  <script>
    (function () {{
      const searchEl = document.getElementById("topicSearch");
      const dimEl = document.getElementById("dimensionFilter");
      const sortEl = document.getElementById("sortSelect");
      const scoredOnlyEl = document.getElementById("scoredOnlyToggle");
      const listEl = document.getElementById("topicList");
      const metaEl = document.getElementById("resultsMeta");
      const emptyEl = document.getElementById("emptyState");

      if (!listEl) return;
      const cards = Array.from(listEl.querySelectorAll(".topic-card"));

      function applyFiltersAndSort() {{
        const query = (searchEl.value || "").trim().toLowerCase();
        const dim = dimEl.value;
        const scoredOnly = scoredOnlyEl.checked;
        const sortBy = sortEl.value;

        let visible = [];
        for (const card of cards) {{
          const matchesSearch = !query || (card.dataset.search || "").includes(query);
          const matchesDim = dim === "all" || card.dataset.dimension === dim;
          const matchesScored = !scoredOnly || card.dataset.scored === "true";

          if (matchesSearch && matchesDim && matchesScored) {{
            card.style.display = "";
            visible.push(card);
          }} else {{
            card.style.display = "none";
          }}
        }}

        visible.sort((a, b) => {{
          const sa = parseFloat(a.dataset.score);
          const sb = parseFloat(b.dataset.score);
          const ea = parseInt(a.dataset.events, 10) || 0;
          const eb = parseInt(b.dataset.events, 10) || 0;
          const ma = parseInt(a.dataset.misconceptions, 10) || 0;
          const mb = parseInt(b.dataset.misconceptions, 10) || 0;
          const na = a.dataset.name || "";
          const nb = b.dataset.name || "";

          switch (sortBy) {{
            case "score-asc":
              return sa - sb || na.localeCompare(nb);
            case "score-desc":
              // Keep unscored (999) at the bottom even when sorting high -> low
              const aUn = a.dataset.scored !== "true";
              const bUn = b.dataset.scored !== "true";
              if (aUn !== bUn) return aUn ? 1 : -1;
              return sb - sa || na.localeCompare(nb);
            case "misc-desc":
              return mb - ma || sa - sb;
            case "events-desc":
              return eb - ea || na.localeCompare(nb);
            case "name-asc":
              return na.localeCompare(nb);
            default:
              return 0;
          }}
        }});

        for (const card of visible) {{
          listEl.appendChild(card);
        }}

        metaEl.textContent = `Showing ${{visible.length}} of ${{cards.length}} topics`;
        emptyEl.style.display = visible.length === 0 ? "block" : "none";
      }}

      searchEl.addEventListener("input", applyFiltersAndSort);
      dimEl.addEventListener("change", applyFiltersAndSort);
      sortEl.addEventListener("change", applyFiltersAndSort);
      scoredOnlyEl.addEventListener("change", applyFiltersAndSort);

      applyFiltersAndSort();
    }})();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate an editorial HTML faculty report from a session summary JSON."
    )
    parser.add_argument("input_json", nargs="?", help="Path to session summary JSON file")
    parser.add_argument("-o", "--output", help="Optional output HTML file path")
    args = parser.parse_args()

    input_path_str = args.input_json
    if not input_path_str:
        input_path_str = input("Enter path to session summary JSON: ").strip().strip('"').strip("'")

    input_path = Path(input_path_str)
    if not input_path.is_file():
        print(f"Error: File not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    output_path = Path(args.output) if args.output else input_path.with_suffix(".html")
    report_html = generate_html_report(data)
    output_path.write_text(report_html, encoding="utf-8")
    print(f"Report generated: {output_path}")


if __name__ == "__main__":
    main()