"""
eval_agent.py — Braintrust offline + remote evaluation for the Playlist Generator.

Run offline:
    uv run braintrust eval eval_agent.py

Run remotely (trigger from Braintrust UI):
    uv run braintrust eval eval_agent.py --remote

Before running evals you need an "InputExamples" dataset in Braintrust:
  1. Run `uv run main.py` to generate traces in the PlaylistGenerator project logs.
  2. In the Braintrust UI, open a trace you like and click "Add to dataset".
  3. Name the dataset "InputExamples" in the "PlaylistGenerator" project.

To experiment with different system prompts via Remote Evals:
  - Add a "system_prompt" key to dataset rows (or leave it out to use the default).
  - Trigger a new experiment from the Braintrust UI with a custom system_prompt override.
"""

from braintrust import Eval, Score, init_dataset
from autoevals import LLMClassifier

from main import run_agent


# ---------------------------------------------------------------------------
# Task function
# ---------------------------------------------------------------------------

def task(input: dict, hooks: dict) -> dict:
    """
    Evaluate the agent on one dataset row.

    The `input` dict must contain "user_request".
    Optionally include "system_prompt" to override the default — this is how
    Remote Evals let you experiment with prompt variations from the UI.
    """
    user_request = input.get("user_request")
    system_prompt = input.get("system_prompt", None)  # None falls back to DEFAULT_SYSTEM_PROMPT
    return run_agent(user_request, system_prompt=system_prompt)


# ---------------------------------------------------------------------------
# Scorer 1: Variety — LLM-as-a-judge
# ---------------------------------------------------------------------------

variety_scorer = LLMClassifier(
    name="Variety",
    prompt_template="""\
You are evaluating a music playlist for variety and diversity.

A playlist with HIGH variety has:
- Songs from multiple different genres (e.g., rock, pop, electronic, hip-hop)
- Songs from different artists (ideally no artist appears more than once)
- A mix of moods or energy levels

A playlist with MEDIUM variety has:
- Some diversity but is repetitive in at least one dimension (genre, artist, or mood)

A playlist with LOW variety has:
- Songs almost all from the same genre
- Heavy repetition of the same artist
- Very similar sound or mood throughout

The playlist output to evaluate is shown below.
{{output}}

Rate the variety of this playlist:
- "high": Excellent diversity across genres, artists, and moods
- "medium": Some variety but noticeably repetitive in one dimension
- "low": Very little variety — mostly the same genre, artist, or mood
""",
    choice_scores={"high": 1.0, "medium": 0.5, "low": 0.0},
    use_cot=True,
)


# ---------------------------------------------------------------------------
# Scorer 2: PlaylistLength — heuristic scorer
# ---------------------------------------------------------------------------

def playlist_length_scorer(output: dict) -> Score:
    """
    Score based on the number of tracks in the generated playlist.

    Scoring scale (normalized 0–1):
      0 tracks  -> 0.0
      5 tracks  -> 0.5
      10+ tracks -> 1.0  (linear, capped at 1.0)
    """
    playlist = output.get("playlist") if output else None
    if not playlist:
        return Score(name="PlaylistLength", score=0.0)

    total_tracks = playlist.get("total_tracks", 0)
    score = min(total_tracks / 10.0, 1.0)
    return Score(name="PlaylistLength", score=score)


# ---------------------------------------------------------------------------
# Eval configuration
# ---------------------------------------------------------------------------

Eval(
    name="PlaylistGenerator",
    task=task,
    data=init_dataset(project="PlaylistGenerator", name="InputExamples"),
    scores=[variety_scorer, playlist_length_scorer],
    trial_count=1,
    # trial_count > 1 runs each input multiple times — useful for measuring
    # consistency / variance across LLM runs.
    #
    # Remote Evals: run `uv run braintrust eval eval_agent.py --remote`
    # This registers the eval so it can be triggered directly from the
    # Braintrust UI with different experiment parameters (e.g. system_prompt).
)
