import os
import json
from google import genai

def generate_script(topic):
    client = genai.Client(apiKey=os.environ["GEMINI_API_KEY"])
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=f"Generate a 45-second science communication script about: {topic}. Provide the response as a JSON with keys 'hook', 'body', and 'call_to_action'."
    )
    return json.loads(response.text)
