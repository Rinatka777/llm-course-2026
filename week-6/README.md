# Week 6: Tool-using agent

Course Lab 6 code; my agent is `my_agent.py`. `pip install -r requirements.txt`, then:

```bash
export AGENT_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
export AGENT_MODEL=gemini-3.5-flash
export AGENT_API_KEY=...

python3 01_one_call.py
python3 02_workflow.py "Attention Is All You Need"
python3 02_workflow.py "Not A Real Paper q7w8e9r0"
python3 03_agent.py "Attention Is All You Need"
python3 03_agent.py "Not A Real Paper q7w8e9r0"
python3 03_agent.py "What is 2 + 2?"
python3 my_agent.py "Attention Is All You Need"
python3 my_agent.py "summarize this in 5 words"
rm memory.json
python3 my_agent.py "summarize this in 5 words"
python3 my_agent.py "Attention Is All You Need"
python3 my_agent.py "Not A Real Paper q7w8e9r0"
python3 my_agent.py "What is 2 + 2?"
INJECT=1 python3 my_agent.py "Attention Is All You Need"
python3 offline_checks.py > results/offline-checks.txt      # no model needed
```

- Traces: `traces/`. Offline checks: `results/offline-checks.txt`.
