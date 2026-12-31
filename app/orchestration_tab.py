"""Distributed training page: an orchestrator, local nodes, and one button per orchestrator process."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from common import intro, page_sections, setting_row, show_figure
from page_runs import keep, on_clear, page_job, report, start_job, watch_job
from model_view import ModelView, model_sections
from diagrams import plot_cluster
from orchestration_example import (
    KEY,
    PHASES,
    STARTED_STAGES,
    Cluster,
    build_network,
    hyperparameters,
    plot_history,
    plot_messages,
)
from polyergalio.utilities import standardize_data
from supervised_data import select_data

CLUSTER = "orchestration_cluster"
ERROR = "orchestration_error"
NEXT_STEP = {
    "listening": "Discover nodes (optional), then Connect + authenticate",
    "connected": "Initialize training",
    "ready": "Dispatch step",
    "stepped": "Aggregate gradients",
    "aggregated": "Apply gradients",
}
LOG_NAME = "collect.log"


def stop_cluster() -> None:
    cluster = st.session_state.pop(CLUSTER, None)
    if cluster is not None and cluster.stage != "stopped":
        cluster.shutdown()


def act(label: str, action, *args) -> None:
    """Run an orchestrator process in the background and redraw; the buttons wait until it is done."""
    st.session_state.pop(ERROR, None)
    start_job(label, attempt, label, action, *args)
    st.rerun()


def attempt(label: str, action, *args) -> None:
    """Run an orchestrator process, keeping any error for the next draw."""
    report(0.0, label)
    try:
        action(*args)
    except Exception as error:
        keep({ERROR: f"{label} failed: {error}"})


def start_cluster(num_nodes: int, key: str) -> None:
    keep({CLUSTER: Cluster(num_nodes, key)})


def render() -> None:
    intro(
        "What do machines say to each other when they train one model?",
        "Every node holds a full copy of the network. Each round the orchestrator hands out different rows, collects the "
        "gradients, averages them and sends the average back, so all copies take the same step and never drift apart. "
        "The nodes here are real servers on this machine, reached over real sockets.",
        ["Press the buttons one by one before using 'Run rounds': each is one phase of a round.",
         "Drop a connection or restart a node mid-training, and watch it being brought back to the same weights.",
         "The gradient figures show why pooling helps: single nodes disagree, their average is steadier."],
    )
    controls, inside, results = page_sections()
    with setting_row(controls):
        num_nodes = int(st.number_input("Nodes", 1, 8, 3, key="orchestration_nodes"))
        hidden = int(st.number_input("Hidden dim", 2, 128, 24, key="orchestration_hidden"))
        activation = st.selectbox("Hidden activation", ["tanh", "relu", "sigmoid"], key="orchestration_activation")
        optimizer = st.selectbox("Optimizer", ["Adam", "SGD"], key="orchestration_optimizer")
        learning_rate = float(st.number_input("Learning rate", 0.001, 1.0, 0.02, step=0.01, format="%.3f", key="orchestration_lr"))
        batch_size = int(st.number_input("Rows per node per step", 1, 512, 32, key="orchestration_batch"))
        rounds = int(st.number_input("Rounds for Run rounds", 1, 1000, 100, key="orchestration_rounds"))
    with setting_row(controls):
        key = st.text_input("Shared key for the nodes", KEY, key="orchestration_key")
        wrong_key = st.checkbox("Orchestrator uses a different key", key="orchestration_wrong_key")

    data = select_data("orchestration", "regression", samples=1000, features=4, settings=controls, regression_task="additive")
    with inside:
        model_sections(
            "orchestration",
            {"The network every node holds": ModelView(lambda: build_network(data.x.shape[1], hidden, activation))},
            {"The network": build_network},
        )
    with results:
        on_clear(stop_cluster)
        if page_job() is not None:
            watch_job()
            return
        x = standardize_data(data.x)
        cut = int(0.8 * len(x))
        held_out = (x[cut:], data.y[cut:])
        cluster = st.session_state.get(CLUSTER)
        stage = cluster.stage if cluster else "idle"
        node_ids = [node.node_id for node in cluster.nodes] if cluster else []
        choices = setting_row(st)
        chosen = choices.multiselect("Nodes to use after discovery", node_ids, default=node_ids, key=f"orchestration_selected_{len(node_ids)}", disabled=cluster is None)
        skip_busy = choices.checkbox("Discovery skips busy nodes", key="orchestration_skip_busy")
        target = choices.selectbox("Node to disturb", node_ids or ["-"], key=f"orchestration_target_{len(node_ids)}", disabled=cluster is None)
        set_up, training, disturb, finish = st.columns(4)
        for column, title in ((set_up, "Set up"), (training, "Train"), (disturb, "Disturb the chosen node"), (finish, "Finish")):
            column.markdown(f"**{title}**")
        start = set_up.button("Start nodes", width="stretch", key="orchestration_start_button")
        discover = set_up.button("Discover nodes", width="stretch", key="orchestration_discover_button", disabled=stage not in STARTED_STAGES)
        connect = set_up.button("Connect + authenticate", width="stretch", key="orchestration_connect_button", disabled=stage not in STARTED_STAGES)
        initialize = set_up.button("Initialize training", width="stretch", key="orchestration_initialize_button", disabled=stage not in ("connected", "ready", "stepped", "aggregated"))
        dispatch = training.button("Dispatch step", width="stretch", key="orchestration_dispatch_button", disabled=stage != "ready")
        aggregate = training.button("Aggregate gradients", width="stretch", key="orchestration_aggregate_button", disabled=stage != "stepped")
        apply = training.button("Apply gradients", width="stretch", key="orchestration_apply_button", disabled=stage != "aggregated")
        one_pass = training.button("Run one pass", width="stretch", key="orchestration_pass_button", disabled=stage != "ready")
        many = training.button("Run rounds", width="stretch", key="orchestration_many_button", disabled=stage != "ready")
        drop = disturb.button("Drop its connection", width="stretch", key="orchestration_drop_button", disabled=stage not in ("ready", "stepped", "aggregated"))
        restart = disturb.button("Restart it on a new port", width="stretch", key="orchestration_restart_button", disabled=stage not in ("ready", "stepped", "aggregated"))
        collect = finish.button("Collect + save model", width="stretch", key="orchestration_collect_button", disabled=stage != "ready")
        shutdown = finish.button("Shut down", width="stretch", key="orchestration_shutdown_button", disabled=cluster is None)

        settings = hyperparameters(optimizer, learning_rate)
        if start:
            stop_cluster()
            act("Starting nodes", start_cluster, num_nodes, key)
        elif shutdown:
            stop_cluster()
            st.rerun()
        elif cluster is not None:
            if discover:
                act("Discovering", cluster.discover, 1.0, skip_busy)
            elif connect:
                act("Connecting", cluster.connect, cluster.key + "-wrong" if wrong_key else None, chosen)
            elif initialize:
                act("Initializing", cluster.initialize, build_network(data.x.shape[1], hidden, activation), settings, x[:cut], data.y[:cut], batch_size, 42, held_out)
            elif dispatch:
                act("Dispatching", cluster.dispatch_step, batch_size)
            elif aggregate:
                act("Aggregating", cluster.aggregate)
            elif apply:
                act("Applying", cluster.apply)
            elif one_pass:
                act("Running a pass", cluster.run_pass, batch_size)
            elif many:
                act(f"Running {rounds} rounds", lambda: [cluster.run_pass(batch_size) for _ in range(rounds)])
            elif drop:
                act("Dropping connection", cluster.drop_connection, target)
            elif restart:
                act("Restarting node", cluster.restart_node, target)
            elif collect:
                act("Collecting the model", cluster.collect_model)

        if ERROR in st.session_state:
            st.error(st.session_state[ERROR])
        if cluster is None:
            st.info("Start the nodes to begin.")
        else:
            if cluster.num_nodes != num_nodes or cluster.key != key:
                st.caption("The node count or key changed since the nodes started. Start nodes again to apply it.")
            if cluster.handler.missing_nodes():
                st.warning(f"Dropped: {', '.join(cluster.handler.missing_nodes())}. The next dispatch redials or rediscovers them and resyncs from a healthy node.")
            if cluster.stage in NEXT_STEP:
                st.caption(f"Stage: {cluster.stage}. Next: {NEXT_STEP[cluster.stage]}.")
            snapshot = cluster.snapshot()
            figure = plot_cluster(snapshot["nodes"], PHASES, snapshot["phase"], snapshot["round"], snapshot["pooled_norm"])
            st.pyplot(figure)
            plt.close(figure)
            if cluster.history:
                latest = cluster.history[-1]
                columns = st.columns(4)
                columns[0].metric("Rounds", latest["round"])
                columns[1].metric("Held-out error", f"{latest['held_out_loss']:.4f}")
                columns[2].metric("Pooled gradient norm", f"{latest['pooled_norm']:.4f}")
                columns[3].metric("Node weight gap", f"{latest['weight_gap']:.1e}")
                show_figure(plot_history(cluster.history))
                st.markdown("##### One round, message by message")
                st.caption("Blue: rows go out, gradients come back. Purple: they are averaged. Green: the average goes to everyone. Red: repairs.")
                chosen_round = int(st.number_input("Round", 1, latest["round"], latest["round"], key=f"orchestration_round_{latest['round']}"))
                show_figure(plot_messages(cluster.events, chosen_round, node_ids))
            if cluster.collected is not None:
                collected = cluster.collected
                message = (
                    f"Collected from {len(collected.deviations)} nodes at {collected.timestamp:%Y-%m-%d %H:%M:%S} UTC. "
                    f"Largest weight deviation {collected.max_deviation:.1e} (tolerance {collected.tolerance:.0e}). "
                    f"Saved to {cluster.checkpoint}"
                )
                (st.error if collected.diverged else st.success)(("Nodes diverged. " if collected.diverged else "") + message)
                log_path = cluster.checkpoint.parent / LOG_NAME
                if log_path.exists():
                    with st.expander("Collect log"):
                        st.code(log_path.read_text())
            if cluster.events:
                with st.expander("Message log"):
                    st.dataframe(pd.DataFrame(cluster.events).iloc[::-1], height=300)

