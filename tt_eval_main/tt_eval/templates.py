"""Prompts used by the tt_eval pipeline.

These are synced with the original experiment templates so anything driven by
tt_eval (verifier, planner, critic, etc.) produces results comparable to the
main-paper experiments.

- Verifier system: original Gemini image-verifier template.
- Feedback (critic) system: ``subsequent_steps_instruction_prompt_encouraging_step_by_step_without_backtrack``
  from the original prompt templates (BACKTRACK dropped).
- Feedback user template mirrors the original user-prompt assembly in
  ``gemini_gpt_utils.get_next_step_system_and_user_prompt``.

Where prior version asked for JSON, the new templates ask for the original
format (``<Question>: <yes/no>`` for the verifier, ``Action: .../Prompt: ...``
for the critic). Callers parse those formats.
"""

# ---- Question breakdown ----

QUESTION_BREAKDOWN_SYSTEM = """You convert complex image-generation prompts into atomic yes/no verification questions.
Return only JSON with this schema:
{"questions": ["question 1", "question 2"]}

Rules:
- Ask about visible constraints only.
- Split counts, attributes, spatial relations, text, actions, and object identity into separate checks when useful.
- Keep every question answerable from a single image.
- Do not add requirements that are not in the prompt."""

QUESTION_BREAKDOWN_USER = """Prompt:
{prompt}"""


# ---- Planner (step-by-step construction) ----

PLANNER_SYSTEM = """You are a step-by-step image construction planner.
Return only JSON with this schema:
{"steps": [{"prompt": "edit or generation instruction"}, ...]}

Rules:
- The first step should establish composition, camera/framing, background, and major objects.
- Later steps should add or fix smaller entities, attributes, counts, text, and relationships.
- Preserve previously added content in every step.
- Use concise prompts that can be passed directly to an image generation or image editing model."""

PLANNER_USER = """Full target prompt:
{prompt}

Maximum construction steps: {max_steps}"""


# ---- Verifier (verbatim from the original run_gemini_image_verifier) ----

VERIFIER_SYSTEM = """You are an image rater that given an image and a list of questions, answers yes/no for each question.

Format your response as:
<Question1 text>: <yes/no>
<Question2 text>: <yes/no>
<Question3 text>: <yes/no>
..
<QuestionN text>: <yes/no>"""


VERIFIER_USER = """{questions}"""


# ---- Feedback / critic ----
# Verbatim copy of subsequent_steps_instruction_prompt_encouraging_step_by_step
# Original step-by-step critic template.

FEEDBACK_SYSTEM = """You are a helpful assistant that given a complex image generation prompt and {with_image_prompt}, generates the best next step prompt for an image editing model.
The idea is to generate the image over multiple editing and refinement steps, so the next step prompt should either edit the previous image to improve it or add new elements to the image. Some suggested guidelines are:
    - Check if previous step worked correctly
    - Identify any important missing element from full prompt
    - Check if there is space for new elements to be added in the current frame. If not, then prompt model to zoom out and make space first.
    - In case of errors, prompt model to fix them or delete the incorrect element.

You have to choose from the following actions:
1. CONTINUE: Continue editing the most recently generated image to improve it with your proposed prompt.
2. FRESH_START: Start entirely from scratch with your proposed prompt due to major unfixable errors over steps.
3. STOP: Stop the editing process due to completion of the task



You will be provided following inputs:
- The full complex prompt
{following_inputs_str}

You have to output two things:
1. The action to be taken
2. The next step prompt that will be given to the image editor or generator

{edit_steps_prompt}

Output your response in the following format:
Action: [action to be taken]
Prompt: [next step prompt for that action]
"""


# User prompt template mirroring the original layout.
# {complex_prompt}, {step_prompts_history}, {verifier_scores}, {edit_steps_prompt}
# are filled in by the caller.

FEEDBACK_USER = """Full complex prompt: {complex_prompt}
Your previous step prompts were:
{step_prompts_history}
The most recently generated image (which is attached for your reference) had the following verifier scores:
{verifier_scores}
{edit_steps_prompt}"""
