# Vendored from arcprize/ARC-AGI-3-Agents (MIT)

This folder holds one file from the ARC Prize agents harness:
`agents/structs.py` (the `GameAction`, `GameState` and `FrameData` types the
agent imports), copied unchanged from commit
`5a258aa29332dd624b734dd02b6ec706a70276fe` (the commit the capstone repo's
submodule pointed at). Its license is in `LICENSE`.

Why not the whole submodule: `run_local.py` plays the game in-process through
the `arc-agi` engine and only ever loads `agents/structs.py` (it builds a
minimal stand-in for the rest of the `agents` package). The full harness also
pulls in LangChain, OpenAI and other packages this project never uses.

The folder keeps its original name and layout so the baseline files
(`run_local.py`, `custom_agents/action.py`) work without a single edit.
