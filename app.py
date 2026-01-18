import os
from dotenv import load_dotenv
from smolagents import ToolCallingAgent, GradioUI, WebSearchTool
from smolagents.models import InferenceClientModel
from tools import generate_image

load_dotenv()

model = InferenceClientModel(
    model_id="moonshotai/Kimi-K2-Instruct",
    api_key=os.getenv("HF_TOKEN"),
)

agent = ToolCallingAgent(
    model=model,
    tools=[
        WebSearchTool(),
        generate_image,  # ✅ image tool added
    ]
)

ui = GradioUI(agent, reset_agent_memory=True)
ui.launch()
