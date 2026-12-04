"""PitWall - Formula 1 Graph-RAG assistant (Milestone 3). Run:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import html
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from f1assist import entities as E  # noqa: E402
from f1assist.config import DEFAULT_MODEL_A, DEFAULT_MODEL_B, LLM_MODELS, settings  # noqa: E402
from f1assist.intents import DEPLOYED  # noqa: E402
from f1assist.llm import API_ERROR  # noqa: E402
from f1assist.pipeline import Session, handle, log_prediction  # noqa: E402
from f1assist.templates import T  # noqa: E402

st.set_page_config(page_title="PitWall F1 Assistant", page_icon="🏁", layout="wide")

NODE_COLORS = {"Driver": "#2a78d6", "Constructor": "#eb6834", "Race": "#1baf7a", "Circuit": "#8a6d00", "Season": "#4a3aa7",
               "Result": "#e87ba4", "Status": "#898781", "Qualifying": "#008300", "PitStop": "#e34948"}


# ------------------------------------------------------------------ state
def init_state():
    ss = st.session_state
    ss.setdefault("session", Session())
    ss.setdefault("history", [])           # list of Turn objects (and user messages)
    ss.setdefault("view", "Chat")
    ss.setdefault("prefill", None)
    ss.setdefault("pred_result", None)


init_state()
ss = st.session_state
# Streamlit drops a widget's value when the widget is not drawn (e.g. while the Chat view is shown). Re-assigning the
# prediction-form keys on every run keeps what the user entered when they switch views and come back.
for _k in list(ss.keys()):
    if isinstance(_k, str) and _k.startswith(("f_", "flag_", "pred_driver", "pred_race")):
        ss[_k] = ss[_k]


@st.cache_resource(show_spinner="Loading the intent model and the knowledge-graph gazetteer (first start only, about 15 s)…")
def warm_up():
    """Load the embedding model and the gazetteer once at start-up instead of during the user's first question."""
    try:
        from f1assist.intents import classify
        classify("How many wins did Hamilton have in 2019?")
    except Exception:  # noqa: BLE001  - graph down: the chat will say so on the first question
        pass
    return True


warm_up()


@st.cache_resource(show_spinner=False)
def kg_ok():
    from f1assist.kg import get_kg
    return get_kg().ping()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🏁 PitWall")
    st.caption("Formula 1 assistant grounded in the Milestone 2 Neo4j knowledge graph + the Milestone 1 podium model.")
    view = st.radio("View", ["Chat", "Prediction"], index=0 if ss.view == "Chat" else 1, horizontal=True)
    if view != ss.view:
        ss.view = view
        st.rerun()
    model_ids = list(LLM_MODELS)
    fmt = lambda m: f"{m}  ·  {LLM_MODELS[m]['family']}, {LLM_MODELS[m]['size']}"  # noqa: E731
    model_a = st.selectbox("Model A", model_ids, index=model_ids.index(DEFAULT_MODEL_A), format_func=fmt)
    model_b = st.selectbox("Model B", model_ids, index=model_ids.index(DEFAULT_MODEL_B), format_func=fmt)
    with st.expander("Settings"):
        classifier = st.selectbox("Intent classifier", ["hybrid", "embedding", "rules"],
                                  index=["hybrid", "embedding", "rules"].index(DEPLOYED),
                                  help="hybrid = deployed (embedding similarity, rule fallback when it abstains)")
        few_shot = st.toggle("Few-shot grounded prompt", value=True, help="allam-2-7b is always prompted zero-shot (see the evaluation)")
    st.markdown("### Entity cache (chat)")
    cache = ss.session.cache_view()
    if cache:
        st.table(pd.DataFrame({"slot": list(cache), "value": [str(v) for v in cache.values()]}).set_index("slot"))
    else:
        st.caption("empty – ask a question")
    if ss.session.pending:
        st.info("Waiting for your answer to a clarifying question.")
    if st.button("Reset conversation", width="stretch"):
        for k in ("session", "history", "prefill", "pred_result"):
            ss.pop(k, None)
        init_state()
        st.rerun()
    st.divider()
    st.caption(("🟢" if kg_ok() else "🔴") + " Neo4j knowledge graph   " + ("🟢" if settings().groq_api_key else "🔴") + " LLM API key")


# ------------------------------------------------------------------ helpers
def node_caption(n):
    p, lab = n["props"], n["label"]
    if lab == "Driver":
        return f"{p.get('forename', '')} {p.get('surname', '')}"
    if lab == "Constructor":
        return p.get("constructor_name", "")
    if lab == "Race":
        return f"{p.get('year', '')} {p.get('name', '')}"
    if lab == "Circuit":
        return p.get("circuit_name", "")
    if lab == "Season":
        return str(p.get("year", ""))
    if lab == "Status":
        return p.get("status", "")
    if lab == "Result":
        return f"Result P{p.get('positionOrder', '?')}"
    if lab == "Qualifying":
        return f"Quali P{p.get('position', '?')}"
    if lab == "PitStop":
        return f"Stop {p.get('stop', '?')} ({p.get('duration', '?')}s)"
    return lab


def draw_graph(graph):
    from pyvis.network import Network
    net = Network(height="430px", width="100%", directed=True, bgcolor="#ffffff", font_color="#222", cdn_resources="in_line")
    net.barnes_hut(gravity=-6000, spring_length=110)
    for n in graph["nodes"]:
        net.add_node(n["id"], label=node_caption(n)[:28], title=f"{n['label']}: {html.escape(str(n['props']))[:400]}",
                     color=NODE_COLORS.get(n["label"], "#999"), shape="dot", size=14 if n["label"] in ("Result", "Qualifying", "PitStop") else 20)
    for e in graph["edges"]:
        net.add_edge(e["start"], e["end"], label=e["type"], arrows="to", font={"size": 9, "align": "middle"})
    page = net.generate_html()                        # built from graph rows only (props are html-escaped above)
    if hasattr(st, "iframe"):                         # Streamlit >= 1.52; components.v1.html is deprecated
        st.iframe(page, height=450)
    else:
        components.html(page, height=450, scrolling=False)


def render_graph_section(graph):
    nodes, edges = graph["nodes"], graph["edges"]
    by_id = {n["id"]: n for n in nodes}
    st.markdown(f"**Retrieved subgraph** — {len(nodes)} nodes, {len(edges)} relationships")
    try:
        draw_graph(graph)
    except Exception as exc:  # noqa: BLE001
        st.caption(f"(drawing unavailable: {exc})")
    t1, t2, t3 = st.tabs(["Node table", "Edge table", "Relationship statements"])
    with t1:
        st.dataframe(pd.DataFrame([{"label": n["label"], "name": node_caption(n),
                                    "properties": ", ".join(f"{k}={v}" for k, v in list(n["props"].items())[:6])} for n in nodes]),
                     width="stretch", hide_index=True)
    with t2:
        st.dataframe(pd.DataFrame([{"from": f"{by_id[e['start']]['label']}: {node_caption(by_id[e['start']])}", "relationship": e["type"],
                                    "to": f"{by_id[e['end']]['label']}: {node_caption(by_id[e['end']])}"} for e in edges]),
                     width="stretch", hide_index=True)
    with t3:
        st.code("\n".join(f"({by_id[e['start']]['label']} {{{node_caption(by_id[e['start']])}}})-[:{e['type']}]->"
                          f"({by_id[e['end']]['label']} {{{node_caption(by_id[e['end']])}}})" for e in edges), language="cypher")


def render_trace(tr):
    with st.expander("🔎 Retrieval trace", expanded=False):
        c1, c2 = st.columns(2)
        c1.markdown(f"**Intent:** `{tr.get('intent')}`  \n*classifier:* {tr.get('classifier')} — {tr.get('intent_reason', '')}")
        c1.markdown(f"**Entities used:** {tr.get('slots') or '—'}")
        if tr.get("entities"):
            ents = tr["entities"]
            notes = [d["note"] for d in ents.get("drivers", []) if d.get("note")]
            if notes:
                c1.caption("Entity notes: " + " | ".join(notes))
        c2.markdown(f"**Template:** `{tr.get('template')}` ({tr.get('hops', '?')}-hop)  \n{tr.get('template_description', '')}")
        c2.caption(f"Scope: {tr.get('scope', '')}")
        if tr.get("graph"):
            render_graph_section(tr["graph"])
        elif tr.get("rows"):
            # aggregations (counts, sums, averages) have no single path to draw: show the computed values in full
            st.markdown("**Result value** (an aggregation over many results, so there is no single subgraph to draw):")
            row = tr["rows"][0]
            shown = [(k, v) for k, v in row.items() if not isinstance(v, list) and not k.endswith("_id")][:10]
            st.markdown("| " + " | ".join(k.replace("_", " ") for k, _ in shown) + " |\n|" + "---|" * len(shown) + "\n| " +
                        " | ".join("—" if v is None else str(v) for _, v in shown) + " |")
        if tr.get("cypher"):
            st.markdown("**Cypher query**")
            st.code(tr["cypher"], language="cypher", wrap_lines=True)
            st.markdown("**Parameters**")
            st.json(tr.get("params", {}), expanded=False)
        if tr.get("rows") is not None:
            st.markdown(f"**Raw results** ({len(tr['rows'])} rows)")
            st.dataframe(pd.DataFrame(tr["rows"]), width="stretch", hide_index=True)


def render_turn(turn):
    with st.chat_message("user"):
        st.write(turn.message)
    with st.chat_message("assistant"):
        if turn.trace.get("answering"):
            st.caption(f"Answering: *{turn.trace['answering']}*")
        if turn.kind == "answer":
            cols = st.columns(len(turn.answers))
            for col, a in zip(cols, turn.answers):
                with col:
                    st.markdown(f"**`{a['model']}`**")
                    if not a["ok"]:
                        st.error(API_ERROR)
                    st.write(a["text"])
                    if a["ok"]:
                        st.caption(f"{a['latency_s']:.2f}s · {a['input_tokens']} in / {a['output_tokens']} out tokens")
                    if a.get("unsupported_numbers"):
                        st.warning("Grounding check: " + ", ".join(map(str, a["unsupported_numbers"][:6])) +
                                   " is not in the retrieved results. Trust the raw results in the trace below.")
            render_trace(turn.trace)
        elif turn.kind == "no_data":
            st.warning(turn.text)
            if turn.trace.get("cypher"):
                render_trace(turn.trace)
        elif turn.kind == "error":
            st.error(turn.text)
        elif turn.kind == "refusal":
            st.info(turn.text)
        elif turn.kind == "prediction":
            st.success(turn.text)
        else:
            st.write(turn.text)
        if turn.trace.get("slots") and turn.kind in ("answer", "no_data", "prediction"):
            st.caption(f"Entity cache used: {turn.trace['slots']}")


# ------------------------------------------------------------------ chat view
def chat_view():
    st.title("Ask PitWall")
    st.caption("Grounded answers from the Formula 1 knowledge graph (1950–2024). Try: *How many wins did Hamilton have at "
               "Silverstone before 2020?* → *And in 2020?* → *What about Norris?*  ·  *Predict Norris at the 2024 Miami Grand Prix*")
    for turn in ss.history:
        render_turn(turn)
    msg = st.chat_input("Ask about drivers, teams, races, circuits, qualifying, pit stops, seasons… or ask for a podium prediction")
    if msg:
        with st.spinner("Retrieving from the knowledge graph and asking both models…"):
            turn = handle(msg, ss.session, models=(model_a, model_b), classifier=classifier, few_shot=few_shot)
        ss.history.append(turn)
        if turn.kind == "prediction":
            ss.prefill = turn.prefill
            ss.pred_result = None
            ss.pop("form_loaded_for", None)
            ss["pred_driver"] = turn.prefill.get("driver_id")
            ss["pred_race"] = turn.prefill.get("race_id")
            ss.view = "Prediction"
        st.rerun()


# ------------------------------------------------------------------ prediction view
FLAG_SHORT = {"debut": "Driver debut", "team_debut": "Team's first race", "round1": "Round 1 of the season"}

def prediction_view():
    from f1assist.prediction import model as PM
    from f1assist.prediction.explain import explain
    from f1assist.prediction.features import NA_FLAGS, SPECS, derive, prefill, to_display, validate
    from f1assist.kg import get_kg

    st.title("Podium prediction")
    st.caption("The saved Milestone 1 model (logistic regression + its preprocessing, loaded from file) scores one pre-race row. "
               f"Decision threshold {PM.threshold():.3f} (chosen on validation in Milestone 1).")
    tables = E._tables()
    drivers = sorted([d for d in tables["drivers"].values() if (d.get("last_year") or 0) >= 1994], key=lambda d: (-d["last_year"], d["surname"]))
    driver_ids = [d["id"] for d in drivers]
    pre = ss.prefill or {}
    races = [r for r in tables["races"] if r["year"] >= 1994]
    race_opts = [None] + [r["id"] for r in reversed(races)]
    if pre.get("driver_id") and pre["driver_id"] not in driver_ids and ss.get("pred_driver") == pre["driver_id"]:
        st.warning(f"{E.driver_name(pre['driver_id'])} last raced before 1994; the Milestone 1 model covers 1994-2024 only. "
                   "Choose a driver below.")
    if pre.get("race_id") and pre["race_id"] not in race_opts and ss.get("pred_race") == pre["race_id"]:
        st.warning(f"The {E.race_label(pre['race_id'])} is before 1994, outside the Milestone 1 model's data. Choose a race below.")
    if ss.get("pred_driver") not in driver_ids:
        ss["pred_driver"] = driver_ids[0]
    if ss.get("pred_race") not in race_opts:
        ss["pred_race"] = None

    c1, c2, c3 = st.columns([1.5, 1.6, 0.7])
    driver_id = c1.selectbox("Driver", driver_ids, key="pred_driver", format_func=E.describe_driver)
    race_id = c2.selectbox("Race (optional)", race_opts, key="pred_race",
                           format_func=lambda r: "— no specific race / a future race —" if r is None else E.race_label(r))
    race = E.race_by_id(race_id) if race_id else None
    # details from the chat message apply only to the driver and race they were given for
    chat = pre if (pre.get("driver_id") == driver_id and pre.get("race_id") == race_id) else {}
    load_key = (driver_id, race_id, chat.get("grid_pos"), chat.get("quali_pos"), bool(chat.get("pit_lane_start")))
    # (re)load whenever the driver or race changes, so the features always belong to the selected pair
    reset = c3.button("Reset to data", width="stretch", help="Discard the edits made in this form and reload the values for this driver and race. Details from your chat message (e.g. the grid slot) are kept: they count as supplied by you.")
    if reset or ss.get("form_loaded_for") != load_key:
        values, source, flags, info = prefill(driver_id, race, chat.get("constructor_id"), chat.get("grid_pos"),
                                              chat.get("quali_pos"), bool(chat.get("pit_lane_start")))
        for s in SPECS:
            if s.kind == "derived":
                continue
            ss[f"f_{s.name}"] = bool(values.get(s.name)) if s.kind == "bool" else to_display(s.name, values.get(s.name))
        for k in NA_FLAGS:
            ss[f"flag_{k}"] = bool(flags.get(k))
        ss["sources"], ss["prefilled"], ss["pred_info"] = source, {s.name: ss.get(f"f_{s.name}") for s in SPECS}, info
        ss["form_loaded_for"] = load_key
        ss.pred_result = None
    source = ss.get("sources", {})
    info = ss.get("pred_info", {})
    st.caption(f"Pre-fill: {info.get('mode', '—')}.  Legend: **black** = supplied by you (in your message or edited here) · "
               "<span style='color:#9aa0a6'>**grey**</span> = not supplied by you: `[data]` computed from races before this one, "
               "`[default]` training median – please check before predicting.", unsafe_allow_html=True)

    # grey styling for default-valued, unedited fields
    css = []
    for s in SPECS:
        key = f"f_{s.name}"
        if source.get(s.name) in ("default", "data") and ss.get(key) == ss.get("prefilled", {}).get(s.name):
            # number inputs: value + label; checkboxes (pit-lane start): their label text
            css.append(f".st-key-{key} input {{ color: #9aa0a6 !important; }} .st-key-{key} p {{ color: #9aa0a6 !important; }}")
    st.markdown(f"<style>{''.join(css)}</style>", unsafe_allow_html=True)

    flags = {}
    fcols = st.columns(3)
    for i, (k, lab) in enumerate(NA_FLAGS.items()):
        flags[k] = fcols[i].checkbox(FLAG_SHORT.get(k, lab), key=f"flag_{k}", help=lab)
    groups = {}
    for s in SPECS:
        groups.setdefault(s.group, []).append(s)
    display = {}
    gcols = st.columns(3)
    for gi, (g, specs) in enumerate(groups.items()):
        with gcols[gi % 3].container(border=True):
            st.markdown(f"**{g}**")
            for s in specs:
                key = f"f_{s.name}"
                tag = {"user": "you", "data": "data", "default": "default"}.get(source.get(s.name), "")
                label = f"{s.label} ({s.unit}) · valid {s.lo:g}–{s.hi:g}" if s.unit else s.label
                if s.kind == "derived":
                    continue
                disabled = bool(s.na_flag and flags.get(s.na_flag))
                if s.kind == "bool":
                    display[s.name] = st.checkbox(s.label, key=key, help=s.help)
                else:
                    kw = {} if key in ss else {"value": None}
                    display[s.name] = st.number_input(label + (f"  [{tag}]" if tag else ""), key=key, **kw,
                                                      step=1.0 if s.kind == "int" else 0.1, format="%g" if s.kind == "int" else "%.2f",
                                                      help=s.help, disabled=disabled, placeholder="required")
            if g in ("Grid", "Qualifying"):
                tmp = derive({"grid_pos": display.get("grid_pos"), "quali_pos": display.get("quali_pos"), "pit_lane_start": display.get("pit_lane_start")})
                if g == "Grid":
                    st.caption(f"Front-row start (computed): {'yes' if tmp.get('front_row') else 'no'}")
                else:
                    st.caption(f"Grid minus qualifying (computed): {tmp.get('grid_vs_quali') if tmp.get('grid_vs_quali') is not None else '—'}")

    expl_model = st.selectbox("Language model for the explanation", list(LLM_MODELS), index=list(LLM_MODELS).index(model_a))
    if st.button("Predict", type="primary"):
        row, errors = validate(display, flags)
        if errors:
            ss.pred_result = {"errors": errors}
        else:
            with st.spinner("Scoring, computing SHAP and LIME, retrieving pre-race graph facts, asking the model…"):
                cons = info.get("constructor_id") or chat.get("constructor_id")
                out = explain(driver_id, race, cons, row, expl_model)
                actual = None
                if race:
                    try:
                        rows = get_kg().run(T["actual_result"].cypher, {"driver_id": driver_id, "race_id": race["id"]})
                        actual = rows[0] if rows else None
                    except Exception:  # noqa: BLE001  - graph down: the prediction itself does not need it
                        actual = None
                ss.pred_result = {"out": out, "row": row, "actual": actual, "driver": E.driver_name(driver_id),
                                  "race": E.race_label(race["id"]) if race else None}
                log_prediction(ss.session, ss.pred_result["driver"], ss.pred_result["race"], row,
                               {s.name: ("user" if ss.get(f"f_{s.name}") != ss.get("prefilled", {}).get(s.name) else source.get(s.name))
                                for s in SPECS if s.kind != "derived"}, out, actual)
    res = ss.pred_result
    if not res:
        return
    if res.get("errors"):
        st.error("Prediction refused – please fix these inputs (no probability is returned for invalid input):")
        for e in res["errors"]:
            st.markdown(f"- {e}")
        return
    out, pred = res["out"], res["out"]["prediction"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Podium probability", f"{pred['probability'] * 100:.1f}%")
    m2.metric("Predicted class", "PODIUM" if pred["podium"] else "NO PODIUM", help=f"threshold {pred['threshold']:.3f}")
    if res["actual"]:
        a = res["actual"]
        fp = a.get("finish_position")
        m3.metric("Actual finish", f"P{fp}" + (" 🏆" if fp and fp <= 3 else "") if fp else "—", help=a.get("status"))
    else:
        m3.metric("Actual finish", "unknown", help="race not in the knowledge graph (or no race selected)")
    # explanation first (full width), then the plots at full width so their labels stay readable
    right = st.container()
    left = st.container()
    with left:
        tab1, tab2 = st.tabs(["SHAP (local)", "LIME (local)"])
        with tab1:
            import shap
            fig = plt.figure(figsize=(10, 5.5))
            shap.plots.waterfall(out["shap"]["explanation"], max_display=10, show=False)
            plt.title(f"SHAP waterfall – {res['driver']}" + (f", {res['race']}" if res["race"] else ""), fontsize=10)
            st.pyplot(plt.gcf(), clear_figure=True)
            st.caption("Probability units; starts at the average prediction on the background rows (base value). Same permutation-SHAP setup as Milestone 1.")
        with tab2:
            w = pd.DataFrame(out["lime"]["weights"], columns=["condition", "weight"]).iloc[::-1]
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(w["condition"], w["weight"], color=["#2a78d6" if v > 0 else "#e34948" for v in w["weight"]])
            ax.axvline(0, color="#898781", linewidth=1)
            ax.set_xlabel("LIME weight")
            st.pyplot(fig, clear_figure=True)
            st.caption(f"Local surrogate R² = {out['lime']['score']:.2f} (LIME is a qualitative cross-check, as in Milestone 1).")
    with right:
        st.markdown(f"**Explanation** · `{out['model']}`")
        if not out["ok"]:
            st.error(API_ERROR)
        st.write(out["explanation"])
        if out.get("unsupported_numbers"):
            st.warning("Grounding check: " + ", ".join(map(str, out["unsupported_numbers"][:6])) +
                       " is not in what the language model was given (features, SHAP values, graph facts). Trust the plot and the facts below.")
        st.caption("Contributions show what the model relies on – they are not causes of a podium.")
        with st.expander("Pre-race graph facts used (strictly before the race date)"):
            if not out["facts"]:
                st.caption("none")
            for f in out["facts"]:
                st.markdown(f"**{f['template']}** – {f.get('sentence') or f['description']}")
                st.json(f["row"], expanded=False)
                st.code(f["cypher"], language="cypher")
        with st.expander("Explanation prompt"):
            for m in out["messages"]:
                st.markdown(f"*{m['role']}*")
                st.text(m["content"])


if ss.view == "Chat":
    chat_view()
else:
    prediction_view()
