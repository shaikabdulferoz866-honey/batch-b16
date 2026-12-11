from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

API_URL = os.getenv("NEWS_PULSE_API_URL", "http://localhost:8000").rstrip("/")


def api_get(path: str, params: dict[str, Any] | None = None, timeout: int = 30) -> Any:
    response = requests.get(f"{API_URL}/api{path}", params=params, timeout=timeout)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict[str, Any] | None = None, timeout: int = 120) -> Any:
    response = requests.post(f"{API_URL}/api{path}", json=payload or {}, timeout=timeout)
    response.raise_for_status()
    return response.json()


def status_color(status: str | None) -> str:
    return {
        "verified": "🟢",
        "supported": "🟢",
        "needs_verification": "🟡",
        "insufficient_evidence": "⚪",
        "contradicted": "🔴",
        "pending": "⚪",
    }.get((status or "").lower(), "⚪")


def render_article(article: dict[str, Any], profile_id: int | None = None) -> None:
    with st.container(border=True):
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(f"### [{article['title']}]({article['url']})")
            meta = []
            if article.get("source"):
                meta.append(f"Source: {article['source']}")
            if article.get("published_at"):
                meta.append(f"Published: {article['published_at'][:10]}")
            meta.append(f"Sector: {article.get('sector', 'general')}")
            st.caption(" • ".join(meta))
        with col2:
            st.metric("Credibility", f"{article.get('credibility_score', 0):.0f}")
        st.write(article.get("summary") or "No summary available.")
        verification = article.get("verification") or {}
        status = article.get("verification_status") or "pending"
        st.markdown(
            f"**Verification:** {status_color(status)} `{status}`  •  "
            f"**Evidence coverage:** {verification.get('evidence_coverage', 0):.0%}"
        )
        if verification.get("reasons"):
            st.caption("Reason: " + "; ".join(verification["reasons"][:2]))
        if profile_id:
            cols = st.columns(4)
            if cols[0].button("Save", key=f"save-{article['id']}-{profile_id}"):
                api_post("/feedback", {"profile_id": profile_id, "article_id": article["id"], "action": "save"})
                st.success("Saved")
            if cols[1].button("Dismiss", key=f"dismiss-{article['id']}-{profile_id}"):
                api_post("/feedback", {"profile_id": profile_id, "article_id": article["id"], "action": "dismiss"})
                st.success("Dismissed")
            if cols[2].button("Helpful", key=f"helpful-{article['id']}-{profile_id}"):
                api_post("/feedback", {"profile_id": profile_id, "article_id": article["id"], "action": "helpful"})
                st.success("Marked helpful")
            if cols[3].button("Verify", key=f"verify-{article['id']}-{profile_id}"):
                with st.spinner("Verifying claims..."):
                    result = api_post(f"/articles/{article['id']}/verify")
                st.json(result)


def sidebar_controls() -> int | None:
    st.sidebar.title("NewsPulse")
    st.sidebar.caption("Sector-specific news intelligence")

    try:
        health = api_get("/health", timeout=5)
        st.sidebar.success(f"API: {health.get('service', 'ok')}")
    except Exception:
        st.sidebar.error("API unavailable. Start the FastAPI backend on port 8000.")
        return None

    profiles = api_get("/profiles").get("profiles", [])
    profile_options = {f"{p['name']} — {p['sector']}": p["id"] for p in profiles}
    selected_profile_id = None
    if profile_options:
        selected = st.sidebar.selectbox("Profile", list(profile_options.keys()))
        selected_profile_id = profile_options[selected]
    else:
        st.sidebar.info("Create a profile to personalize your feed.")

    with st.sidebar.form("create_profile"):
        name = st.text_input("Profile name", value="Me")
        sectors = api_get("/sectors").get("sectors", ["technology", "business", "science"])
        sector = st.selectbox("Sector", sectors)
        if st.form_submit_button("Create / Select Profile"):
            created = api_post("/profiles", {"name": name, "sector": sector})
            st.sidebar.success(f"Profile ready: {created['name']}")
            st.rerun()

    if st.sidebar.button("Run ingestion now"):
        with st.spinner("Ingesting sources and verifying claims..."):
            stats = api_post("/ingest", {"verify_limit": 50, "summarize": True}, timeout=300)
        st.sidebar.success(f"Inserted {stats.get('inserted', 0)} articles")

    if st.sidebar.button("Run evaluation"):
        with st.spinner("Evaluating retrieval and verification..."):
            metrics = api_post("/evaluation/run", timeout=180)
        st.session_state["evaluation"] = metrics

    if st.session_state.get("evaluation"):
        st.sidebar.subheader("Evaluation")
        st.sidebar.json(st.session_state["evaluation"])

    return selected_profile_id


def briefing_tab(profile_id: int | None) -> None:
    st.header("Personalized Daily Briefing")
    if not profile_id:
        st.info("Select or create a profile in the sidebar to see your briefing.")
        return
    limit = st.slider("Articles", 5, 30, 10)
    if st.button("Refresh briefing"):
        st.session_state.pop("feed", None)
    try:
        feed = st.session_state.get("feed") or api_get("/feed", params={"profile_id": profile_id, "limit": limit})
        st.session_state["feed"] = feed
    except Exception as exc:
        st.error(f"Failed to load feed: {exc}")
        return
    st.caption(f"Profile: {feed['profile']['name']} • Sector: {feed['profile']['sector']}")
    for article in feed.get("articles", []):
        render_article(article, profile_id=profile_id)


def ask_tab(profile_id: int | None) -> None:
    st.header("Ask NewsPulse")
    question = st.text_area("Ask a question about your sector's accumulated news archive", height=100)
    use_profile = st.checkbox("Use selected profile sector", value=bool(profile_id))
    top_k = st.slider("Retrieved sources", 1, 10, 5)
    if st.button("Ask", disabled=not question.strip()):
        payload = {"question": question.strip(), "top_k": top_k}
        if use_profile and profile_id:
            payload["profile_id"] = profile_id
        with st.spinner("Searching the knowledge base..."):
            result = api_post("/ask", payload, timeout=180)
        st.session_state["last_answer"] = result
    result = st.session_state.get("last_answer")
    if result:
        st.subheader("Grounded answer")
        st.write(result.get("answer"))
        cols = st.columns(4)
        cols[0].metric("Groundedness", f"{result.get('groundedness', 0):.0%}")
        cols[1].metric("Latency", f"{result.get('latency_ms', 0):.0f} ms")
        cols[2].metric("Sources", result.get("retrieved_count", 0))
        if result.get("plain_answer"):
            cols[3].metric("Plain LLM", "available")
        if result.get("plain_answer"):
            with st.expander("Compare: plain LLM answer (no retrieval)"):
                st.write(result["plain_answer"])
        st.subheader("Citations")
        for citation in result.get("citations", []):
            st.markdown(
                f"{citation['citation']} [{citation['title']}]({citation['url']}) — "
                f"{citation.get('source')} • relevance {citation.get('score', 0):.2f}"
            )


def verification_tab() -> None:
    st.header("News Verification Explorer")
    articles = api_get("/articles", params={"limit": 100}).get("articles", [])
    if not articles:
        st.info("No articles ingested yet. Run ingestion from the sidebar.")
        return
    labels = {f"{a['id']}: {a['title'][:90]}": a["id"] for a in articles}
    selected_label = st.selectbox("Article", list(labels.keys()))
    article_id = labels[selected_label]
    detail = api_get(f"/articles/{article_id}")
    st.markdown(f"### [{detail['title']}]({detail['url']})")
    st.caption(f"Source: {detail.get('source')} • Sector: {detail.get('sector')} • Published: {(detail.get('published_at') or '')[:10]}")
    if st.button("Run verification"):
        with st.spinner("Checking claims against retrieved evidence..."):
            detail = api_post(f"/articles/{article_id}/verify")
            detail = api_get(f"/articles/{article_id}")
    verification = detail.get("verification") or {}
    status = detail.get("verification_status") or "pending"
    st.markdown(f"### Status: {status_color(status)} `{status}`")
    st.write(detail.get("summary"))
    if verification.get("reasons"):
        st.subheader("Why this status")
        for reason in verification["reasons"]:
            st.write(f"- {reason}")
    for idx, claim in enumerate(verification.get("claims", []), start=1):
        with st.expander(f"Claim {idx}: {claim['claim'][:140]}"):
            st.markdown(f"**Claim status:** {status_color(claim['status'])} `{claim['status']}`")
            for reason in claim.get("reasons", []):
                st.caption(f"- {reason}")
            evidence = claim.get("evidence", [])
            st.caption(f"Evidence items: {len(evidence)}")
            for item in evidence[:5]:
                st.markdown(f"- [{item['title']}]({item['url']}) — {item.get('source')} • score {item.get('score', 0):.2f}")
                st.caption(item.get("snippet", "")[:300])


def main() -> None:
    st.set_page_config(page_title="NewsPulse", page_icon="📰", layout="wide")
    profile_id = sidebar_controls()
    tab_briefing, tab_ask, tab_verify = st.tabs(["Daily Briefing", "Ask NewsPulse", "Verification"])
    with tab_briefing:
        briefing_tab(profile_id)
    with tab_ask:
        ask_tab(profile_id)
    with tab_verify:
        verification_tab()


if __name__ == "__main__":
    main()
