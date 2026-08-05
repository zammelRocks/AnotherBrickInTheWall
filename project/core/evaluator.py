import json
import base64
import re
from openai import AzureOpenAI


class GraphEvaluator:
    def __init__(self, api_key, endpoint, deployment):
        self.client = AzureOpenAI(
            api_key=api_key,
            api_version="2024-02-15-preview",
            azure_endpoint=endpoint
        )
        self.deployment = deployment

    def encode_image(self, image_file):
        return base64.b64encode(image_file.read()).decode("utf-8")

    def load_prompt(self, path):
        with open(path, "r") as f:
            return f.read()

    def load_rubric(self, path):
        with open(path, "r") as f:
            return json.load(f)

    def build_prompt(self, instruction, rubric, example_id):
        return f"""
You MUST output ONLY valid JSON.

Instruction:
{instruction}

Rubric:
{json.dumps(rubric)}

Evaluation rules:

GENERAL:
- Evaluate EACH rule independently
- Assign full points or zero

INTERPRETATION:

Example 1:
- dfdx = slope

Example 2:
- slope = velocity
- use slope only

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

    def extract_json(self, text):
        match = re.search(r"\{.*\}", text, re.DOTALL)
        return json.loads(match.group()) if match else None

    def evaluate(self, image_file, prompt_path, rubric_path, example_id):
        instruction = self.load_prompt(prompt_path)
        rubric = self.load_rubric(rubric_path)

        prompt = self.build_prompt(instruction, rubric, example_id)

        base64_image = self.encode_image(image_file)

        response = self.client.chat.completions.create(
            model=self.deployment,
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

        return self.extract_json(response.choices[0].message.content)