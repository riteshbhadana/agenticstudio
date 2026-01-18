import os
from smolagents import tool
from huggingface_hub import InferenceClient
from PIL import Image

@tool
def generate_image(prompt: str) -> Image.Image:
    """
    Generate an image from a text prompt.

    Args:
        prompt (str): A detailed description of the image to generate.

    Returns:
        Image.Image: The generated image.
    """
    client = InferenceClient(
        model="stabilityai/stable-diffusion-xl-base-1.0",
        token=os.getenv("HF_TOKEN"),
    )

    image = client.text_to_image(prompt)
    return image
