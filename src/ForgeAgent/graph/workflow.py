from langgraph.graph import END, START, StateGraph

from .nodes import actor_aggregate_node, actor_dispatch_node, actor_dispatch_route, actor_route, actor_worker, final_node, planner_node, verifier_node, verifier_route
from .state import ForgeGraphState


def build_workflow():
    graph = StateGraph(ForgeGraphState)
    graph.add_node("planner", planner_node)
    graph.add_node("actor_dispatch", actor_dispatch_node)
    graph.add_node("actor_worker", actor_worker)
    graph.add_node("actor_aggregate", actor_aggregate_node)
    graph.add_node("verifier", verifier_node)
    graph.add_node("final", final_node)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "actor_dispatch")
    graph.add_conditional_edges("actor_dispatch", actor_dispatch_route, ["actor_worker", "actor_aggregate"])
    graph.add_edge("actor_worker", "actor_aggregate")
    graph.add_conditional_edges("actor_aggregate", actor_route, {"dispatch": "actor_dispatch", "verifier": "verifier"})
    graph.add_conditional_edges("verifier", verifier_route, {"final": "final", "planner": "planner"})
    graph.add_edge("final", END)
    return graph.compile()
