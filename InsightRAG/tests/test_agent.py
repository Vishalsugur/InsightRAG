from fakes import ScriptedChatModel
from langchain_core.messages import AIMessage

SQL = ("SELECT r.region_name, SUM(s.revenue) AS revenue FROM sales s JOIN stores st USING (store_id) "
       "JOIN regions r USING (region_id) WHERE s.sale_date BETWEEN '2025-08-01' AND '2025-08-31' GROUP BY 1")


def _call(name, args, cid):
    return {"name": name, "args": args, "id": cid} 


def test_agent_runs_tools_and_collects_evidence(analyst_factory):
    llm = ScriptedChatModel(messages=iter([
        AIMessage("", tool_calls=[_call("run_sql", {"query": SQL}, "1"),
                                  _call("search_docs", {"query": "West August outage Reno"}, "2")]),
        AIMessage("", tool_calls=[_call("make_chart", {
            "query": SQL, "chart_type": "bar", "x": "region_name", "y": "revenue", "title": "August revenue"}, "3")]),
        AIMessage("<think>scratch</think>West fell sharply because of the Reno DC outage "
                  "[02_incident_report_reno_dc_outage.md]."),
    ]))
    ans = analyst_factory(llm).ask("Why did West sales drop in August?")
    assert ans.answer.startswith("West fell sharply")  # <think> block stripped
    assert ans.tool_calls == ["run_sql", "search_docs", "make_chart"]
    assert ans.sql_queries[0]["row_count"] == 4
    assert any(s["source"] == "02_incident_report_reno_dc_outage.md" for s in ans.sources)
    assert len(ans.charts) == 1 and ans.tool_errors == 0


def test_agent_recovers_from_sql_error(analyst_factory):
    llm = ScriptedChatModel(messages=iter([
        AIMessage("", tool_calls=[_call("run_sql", {"query": "SELECT nope FROM sales"}, "1")]),
        AIMessage("", tool_calls=[_call("run_sql", {"query": "SELECT COUNT(*) AS n FROM stores"}, "2")]),
        AIMessage("BrightCart has 16 stores."),
    ]))
    ans = analyst_factory(llm).ask("How many stores?")
    assert ans.tool_errors == 1 and len(ans.sql_queries) == 1
    assert ans.sql_queries[0]["rows"] == [[16]]


def test_step_budget_forces_an_answer(analyst_factory):
    loop = [AIMessage("", tool_calls=[_call("list_tables", {}, str(i))]) for i in range(20)]
    a = analyst_factory(ScriptedChatModel(messages=iter(loop[:3] + [AIMessage("Final answer.")] + loop)))
    a.settings.max_agent_steps = 3
    ans = a.ask("Loop forever")
    assert ans.answer == "Final answer." and ans.steps == 4


def test_follow_up_questions_share_memory(analyst_factory):
    a = analyst_factory(ScriptedChatModel(messages=iter([AIMessage("First."), AIMessage("Second.")])))
    a.ask("Q1", thread_id="t")
    a.ask("Q2", thread_id="t")
    state = a.graph.get_state({"configurable": {"thread_id": "t"}})
    assert [m.content for m in state.values["messages"]] == ["Q1", "First.", "Q2", "Second."]
