import streamlit as st
import json
import base64
import re
import os
from openai import AzureOpenAI

# CONFIG
API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")


# INIT CLIENT

client = AzureOpenAI(
    api_key=API_KEY,
    api_version="2024-02-15-preview",
    azure_endpoint=ENDPOINT
)


# SESSION STATE

if "page" not in st.session_state:
    st.session_state.page = "home"

if "selected_example" not in st.session_state:
    st.session_state.selected_example = None


# DATA PATHS

examples = {
    "Example 1": {
        "prompt": "prompts/example_1.txt",
        "rubric": "rubrics/example_1.json"
    },
    "Example 2": {
        "prompt": "prompts/example_2.txt",
        "rubric": "rubrics/example_2.json"
    },
    "Example 3": {
        "prompt": "prompts/example_3.txt",
        "rubric": "rubrics/example_3.json"
    },
    "Example 4": {
        "prompt": "prompts/example_4.txt",
        "rubric": "rubrics/example_4.json"
    }
}


# HELPERS

def encode_image(file):
    return base64.b64encode(file.read()).decode("utf-8")

def load_file(path):
    with open(path, "r") as f:
        return f.read()

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

def extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group()) if match else None

def build_prompt(instruction, rubric, example_name):
    return f"""
You MUST output ONLY valid JSON.

Instruction:
{instruction}

Rubric:
{json.dumps(rubric)}

GENERAL RULES:
- Evaluate EACH rule independently
- Assign full points or zero
- Provide a scientific explanation

INTERPRETATION:

Example 1:
- dfdx = slope

Example 2:
- slope = velocity
- use slope ONLY (not height)

Example 3:
- dfdx = velocity
- d2fdx2 = acceleration
- curvature matters

Example 4:
- f = velocity (value)
- DO NOT use slope

Output format:
{{
  "total_score": number,
  "max_score": number,
  "rules": [
    {{
      "rule_id": "...",
      "satisfied": true/false,
      "points_awarded": number,
      "max_points": number,
      "explanation": "..."
    }}
  ]
}}
"""

def evaluate(uploaded_file, prompt_path, rubric_path, example_name):
    instruction = load_file(prompt_path)
    rubric = load_json(rubric_path)

    prompt = build_prompt(instruction, rubric, example_name)

    base64_image = encode_image(uploaded_file)

    response = client.chat.completions.create(
        model=DEPLOYMENT,
        messages=[
            {"role": "system", "content": "You are a strict grading engine."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_image}"
                        }
                    }
                ]
            }
        ]
    )

    return extract_json(response.choices[0].message.content)


# HOME PAGE

def show_home():
    st.title("📊 Graph Evaluation System")

    st.markdown("### Choose an exercise")

    cols = st.columns(2)

    for i, name in enumerate(examples.keys()):
        with cols[i % 2]:
            st.markdown(f"#### {name}")

            if st.button(f"Start {name}", key=name):
                st.session_state.selected_example = name
                st.session_state.page = "exercise"
                st.rerun()


# RESULTS DISPLAY

def show_results(result, uploaded_file):
    st.divider()

    st.subheader("📊 Results")

    # Show image again
    #st.image(uploaded_file, caption="Evaluated graph", use_container_width=True)

    # Score
    score = result["total_score"]
    max_score = result["max_score"]

    if score == max_score:
        st.success(f"Perfect Score: {score}/{max_score}")
    elif score > 0:
        st.warning(f"Partial Score: {score}/{max_score}")
    else:
        st.error(f"Score: {score}/{max_score}")

    # Rules
    for rule in result["rules"]:
        with st.expander(f"Rule: {rule['rule_id']}"):

            if rule["satisfied"]:
                st.success(f"✔ {rule['points_awarded']} / {rule['max_points']}")
            else:
                st.error(f"✘ {rule['points_awarded']} / {rule['max_points']}")

            st.write(rule["explanation"])


# EXERCISE PAGE

def show_exercise():
    name = st.session_state.selected_example
    paths = examples[name]

    st.title(name)

    # Back button
    if st.button("⬅ Back"):
        st.session_state.page = "home"
        st.rerun()

    # Instruction
    instruction = load_file(paths["prompt"])

    st.subheader("📘 Instruction")
    st.write(instruction)

    # Upload
    uploaded_file = st.file_uploader("Upload your graph (.png)", type=["png"])

    if uploaded_file:
        st.subheader("🖼 Submitted Graph")
        st.image(uploaded_file, use_container_width=True)

    # Evaluate
    if uploaded_file and st.button("🚀 Evaluate"):

        with st.spinner("Evaluating..."):
            result = evaluate(
                uploaded_file,
                paths["prompt"],
                paths["rubric"],
                name
            )

        if result:
            show_results(result, uploaded_file)
        else:
            st.error("Failed to evaluate. Try again.")


# ROUTER

if st.session_state.page == "home":
    show_home()

elif st.session_state.page == "exercise":
    show_exercise()