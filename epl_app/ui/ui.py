# epl_app/ui/ui.py
import streamlit as st
import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="EPL Assistant", page_icon="⚽", layout="centered")
st.title("⚽ Premier League Assistant")
st.write("Live standings, stats, and natural-language Q&A about the Premier League")

tab_standings, tab_scorers, tab_ask = st.tabs(["📊 Standings", "🥅 Top Scorers", "💬 Ask a Question"])

with tab_standings:
    if st.button("Refresh Standings"):
        with st.spinner("Fetching live standings..."):
            try:
                resp = requests.get(f"{API_URL}/standings")
                resp.raise_for_status()
                data = resp.json()
                table = data["standings"]["standings"][0]["table"]
                rows = [
                    {
                        "Pos": r["position"],
                        "Club": r["team"]["name"],
                        "P": r["playedGames"],
                        "W": r["won"],
                        "D": r["draw"],
                        "L": r["lost"],
                        "GD": r["goalDifference"],
                        "Pts": r["points"],
                    }
                    for r in table
                ]
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            except Exception as e:
                st.error(f"Failed to fetch standings: {e}")

with tab_scorers:
    if st.button("Refresh Top Scorers"):
        with st.spinner("Fetching top scorers..."):
            try:
                resp = requests.get(f"{API_URL}/scorers", params={"limit": 10})
                resp.raise_for_status()
                data = resp.json()["scorers"]["scorers"]
                rows = [
                    {
                        "Rank": i + 1,
                        "Player": s["player"]["name"],
                        "Club": s["team"]["name"],
                        "Goals": s.get("goals", "N/A"),
                    }
                    for i, s in enumerate(data)
                ]
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            except Exception as e:
                st.error(f"Failed to fetch scorers: {e}")

with tab_ask:
    question = st.text_input(
        "Ask about the Premier League",
        placeholder="e.g. Which club is leading the table?",
    )
    if st.button("Ask") and question:
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(f"{API_URL}/ask", json={"question": question})
                resp.raise_for_status()
                data = resp.json()
                st.markdown(f"**Answer:** {data['answer']}")
                st.caption(f"Answered in {data.get('response_time', 'N/A')}")
                with st.expander("Show context used"):
                    st.text(data.get("context", ""))
            except Exception as e:
                st.error(f"Failed to get answer: {e}")
