"""Ethio Telecom sentiment clustering - presentation app.

Run from the project folder:

    streamlit run app/streamlit_app.py

The app reads only aggregate tables (app/data) and numeric parameters
(app/artifacts). It never reads data/, reports/ or any real comment.
"""
from __future__ import annotations

import importlib
import os

import streamlit as st

import common

# A running server keeps imported modules in memory. When a git pull updates
# common.py, reload it so the pages never call helpers from an old copy.
_mtime = os.path.getmtime(common.__file__)
if getattr(common, "_LOADED_MTIME", None) != _mtime:
    common = importlib.reload(common)
    common._LOADED_MTIME = _mtime

st.set_page_config(page_title="Ethio Telecom sentiment clustering", page_icon="📶", layout="wide",
                   initial_sidebar_state="collapsed")
common.setup_page()

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("views/results.py", title="Results", icon=":material/bar_chart:"),
    st.Page("views/clusters.py", title="Clusters", icon=":material/bubble_chart:"),
    st.Page("views/try_comment.py", title="Try a comment", icon=":material/edit_note:"),
    st.Page("views/method.py", title="Method & limitations", icon=":material/rule:"),
    st.Page("views/about.py", title="About", icon=":material/info:"),
]
st.navigation(pages, position="top").run()
