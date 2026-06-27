from typing import List, TypedDict

from langgraph.graph import END, StateGraph


class GraphState(TypedDict, total=False):
    user_input: str
    transcript: str
    context: List[str]
    answer: str


def build_graph():
    workflow = StateGraph(GraphState)

    def transcribe_node(state: GraphState) -> GraphState:
        return {"transcript": state.get("user_input", "")}

    def retrieve_node(state: GraphState) -> GraphState:
        return {"context": [f"Retrieved context for: {state.get('transcript', '')}"]}

    def generate_node(state: GraphState) -> GraphState:
        return {"answer": f"Generated answer for: {state.get('transcript', '')}"}

    workflow.add_node("transcribe", transcribe_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)

    workflow.set_entry_point("transcribe")
    workflow.add_edge("transcribe", "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()


graph_app = build_graph()
