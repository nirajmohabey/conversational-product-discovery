"""
Streamlit UI for the conversational product discovery demo.

Flow: chat and recommendations call the FastAPI backend (semantic search + hybrid recs).
Start the API first, or use the auto-start helper below.
"""
import os
import subprocess
import time
from typing import Dict, List, Optional

import requests
import streamlit as st

st.set_page_config(page_title="Product discovery demo", layout="wide")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
API_PORT = os.getenv("API_PORT", "8000")

api_process = None


def start_api_server():
    global api_process
    try:
        api_process = subprocess.Popen(
            [
                "python",
                "-m",
                "uvicorn",
                "backend.api.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                API_PORT,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=os.getcwd(),
        )
        time.sleep(3)
        return True
    except Exception as e:
        st.error(f"Could not start API: {e}")
        return False


def check_api_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        return r.status_code == 200
    except OSError:
        return False


def ensure_api_running():
    global api_process
    if check_api_health():
        return True
    if api_process and api_process.poll() is not None:
        api_process = None
    st.info("Starting API (uvicorn)...")
    if start_api_server() and check_api_health():
        st.success("API is up.")
        return True
    st.error("API did not become healthy. Run: uvicorn backend.api.main:app --host 127.0.0.1 --port 8000")
    return False


if "messages" not in st.session_state:
    st.session_state.messages = []
if "user_id" not in st.session_state:
    st.session_state.user_id = "demo_user_123"
if "api_started" not in st.session_state:
    st.session_state.api_started = False

if not st.session_state.api_started:
    ensure_api_running()
    st.session_state.api_started = True


def call_conversation_api(message: str) -> Optional[Dict]:
    try:
        r = requests.post(
            f"{API_URL}/api/conversation",
            json={"message": message, "user_id": st.session_state.user_id},
            timeout=60,
        )
        return r.json() if r.status_code == 200 else None
    except requests.exceptions.ConnectionError:
        if ensure_api_running():
            r = requests.post(
                f"{API_URL}/api/conversation",
                json={"message": message, "user_id": st.session_state.user_id},
                timeout=60,
            )
            return r.json() if r.status_code == 200 else None
        return None
    except Exception as e:
        st.error(str(e))
        return None


def call_recommendations_api(rec_type: str) -> Optional[Dict]:
    try:
        r = requests.post(
            f"{API_URL}/api/recommendations",
            json={
                "user_id": st.session_state.user_id,
                "recommendation_type": rec_type,
                "limit": 10,
            },
            timeout=60,
        )
        return r.json() if r.status_code == 200 else None
    except Exception as e:
        st.error(str(e))
        return None


def display_product(product: Dict, show_actions: bool = True):
    col1, col2 = st.columns([3, 1])
    with col1:
        st.write(f"**{product.get('title', 'Unknown')}**")
        st.write(f"Category: {product.get('category', 'N/A')}")
        st.write(f"Rating: {product.get('rating', 0):.1f}/5.0")
        if product.get("explanation"):
            st.caption(product["explanation"])
    with col2:
        st.write(f"**${product.get('price', 0):.2f}**")
        if show_actions:
            st.caption("Like/cart are UI-only in this demo.")
    st.divider()


st.title("Conversational product discovery (demo)")
st.caption(
    "Backend: FastAPI + SQLite + sentence-transformers embeddings. "
    "Not a production storefront."
)

with st.sidebar:
    st.header("Navigation")
    mode = st.radio("Mode", ["Chat", "Recommendations"])
    st.markdown("---")
    st.subheader("Session")
    st.write(f"User: {st.session_state.user_id}")
    st.write(f"API: {API_URL}")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if mode == "Chat":
    st.subheader("Chat")
    st.markdown(
        "Messages are interpreted with simple rules; **search uses stored text embeddings** "
        "over the local catalog, with keyword fallback."
    )
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("products"):
                st.write("**Results**")
                for p in msg["products"]:
                    display_product(p, show_actions=False)

    if prompt := st.chat_input("Describe what you are looking for..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Calling API..."):
                result = call_conversation_api(prompt)
            if result:
                text = result.get("response", "")
                st.write(text)
                products = result.get("products", [])
                if products:
                    st.write("**Results**")
                    for p in products:
                        display_product(p, show_actions=False)
                st.session_state.messages.append(
                    {"role": "assistant", "content": text, "products": products}
                )
            else:
                err = "No response from API."
                st.write(err)
                st.session_state.messages.append({"role": "assistant", "content": err})

elif mode == "Recommendations":
    st.subheader("Recommendations")
    rec_labels = {
        "Hybrid (default)": "hybrid",
        "Popularity baseline": "popular",
        "Content-based": "content_based",
    }
    label = st.selectbox("Strategy", list(rec_labels.keys()))
    if st.button("Get recommendations", type="primary"):
        with st.spinner("Calling API..."):
            result = call_recommendations_api(rec_labels[label])
        if result:
            recs: List[Dict] = result.get("recommendations", [])
            st.success(f"{len(recs)} items")
            for r in recs:
                display_product(r)
        else:
            st.error("Request failed.")

st.markdown("---")
st.caption("Local demo · see README for architecture and data sources.")
