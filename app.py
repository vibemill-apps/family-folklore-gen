import os
import gradio as gr
from openai import OpenAI
from prompts import SYSTEM_PROMPT, STORY_FORMATS

def weave(user_input, format_choice, temperature):
    """Call OpenAI to generate folklore from user input."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "⚠️ Please set the OPENAI_API_KEY secret in your Space's settings to enable generation."

    # Build the user message with format instruction
    format_instruction = f"Format: {format_choice}"
    user_message = f"{user_input}\n\n{format_instruction}"

    try:
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message}
            ],
            temperature=temperature,
            max_tokens=1024
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"⚠️ Generation failed: {str(e)}"

# Example inputs (based on real family story gathering techniques)
example_inputs = [
    ["My grandmother used to tell me about the time she hid in a root cellar during a tornado in Kansas, clutching her mother's china doll.", "Short Story", 0.7],
    ["Describe a family photo: three generations on a porch in rural Alabama, 1950s. Grandpa is holding a fishing rod and laughing.", "Poem", 0.9],
    ["A voice recording of my uncle telling the story of how he stowed away on a freighter from Greece to New York in 1962.", "Narrative Passage", 0.8],
]

# Build the Blocks interface
with gr.Blocks(title="FolkWeave", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🧶 FolkWeave
        Turn your family stories, old photos, and voice recordings into illustrated short stories, poems, or narrative passages that capture your family's oral history.
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            input_text = gr.Textbox(
                label="Your family story, photo description, or voice recording transcript",
                placeholder="Paste a memory, describe a photo, or transcribe a recording...",
                lines=6
            )
            with gr.Row():
                format_choice = gr.Radio(
                    choices=["Short Story", "Poem", "Narrative Passage"],
                    label="Output format",
                    value="Short Story"
                )
                temperature = gr.Slider(
                    minimum=0.2, maximum=1.5, value=0.7, step=0.1,
                    label="Creativity (temperature)"
                )
            weave_btn = gr.Button("🧶 Weave Folklore", variant="primary")

        with gr.Column(scale=3):
            output = gr.Markdown(label="Your Folklore", line_breaks=True)

    weave_btn.click(
        fn=weave,
        inputs=[input_text, format_choice, temperature],
        outputs=output
    )

    gr.Markdown("### 📚 Example inputs to get started")
    gr.Examples(
        examples=example_inputs,
        inputs=[input_text, format_choice, temperature],
        outputs=output,
        fn=weave,
        cache_examples=False
    )

    gr.Markdown(
        """
        ---
        *Built for college students documenting grandparents' stories before they're lost.*
        """
    )

if __name__ == "__main__":
    demo.launch()
# nudge
# recheck this
# works
# good enough
# good enough
# recheck this
