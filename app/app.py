"""Tamil tokenizer playground: see how five tokenizers cut the same Tamil text.

Run locally:   python app/app.py            (then open http://127.0.0.1:7860)
Settings:      TAMILTOK_SEGMENTER=crf        the segmenter behind the morph-aware tokenizers (default:
                                             segmenter.txt next to this file, as in the Space, else suffix)
               TAMILTOK_MODELS=path          where the trained files are (default: models/ next to this
                                             file if it exists, as in the Space, else the repo's models/)

All logic is in src/tamiltok/playground.py; this file only lays out the page.
"""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE / "models").is_dir():  # the Space layout: models/ ships next to app.py
    os.environ.setdefault("TAMILTOK_MODELS", str(HERE / "models"))
# No outbound calls at run time: Gradio's usage analytics off unless asked for.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

from tamiltok.playground import CSS, EXAMPLES, STATS_HEADERS, Playground  # noqa: E402

# Loaded once, when the app starts. Loading takes seconds; tokenizing takes milliseconds.
# The Space folder records its segmenter in segmenter.txt (written by scripts/build_space.py).
SEGMENTER_FILE = HERE / "segmenter.txt"
DEFAULT_SEGMENTER = SEGMENTER_FILE.read_text(encoding="utf-8").strip() if SEGMENTER_FILE.exists() else "suffix"
PLAYGROUND = Playground(os.environ.get("TAMILTOK_SEGMENTER", DEFAULT_SEGMENTER))


def run(text: str):
    chips, explanation, table = PLAYGROUND.analyse(text)
    return chips, explanation, table


with gr.Blocks(title="Tamil tokenizer playground") as demo:
    gr.Markdown(
        "# Tamil tokenizer playground\n"
        "How do different tokenizers cut Tamil words into pieces? The *morph-aware* ones first split each "
        "word at its morpheme boundaries (வீடு + கள் + இல், 'house + plural + in'), then learn pieces inside them."
    )
    text = gr.Textbox(label="Tamil text", lines=3, value=EXAMPLES[0][0], placeholder="Type or paste Tamil text")
    button = gr.Button("Tokenize", variant="primary")
    # Outputs are created first (unrendered) so the examples can fill them, then placed below the examples.
    chips = gr.HTML(render=False)
    explanation = gr.HTML(render=False)
    stats = gr.Dataframe(headers=STATS_HEADERS, label="Counts (GPT rows show what the same text costs in OpenAI models)",
                         interactive=False, wrap=True, render=False)  # fmt: skip
    gr.Examples(examples=[[t] for t, _ in EXAMPLES], inputs=text, outputs=[chips, explanation, stats], fn=run,
                run_on_click=True, cache_examples=False, api_visibility="private", example_labels=[label for _, label in EXAMPLES],
                label="Examples (the last three are Sri Lankan Tamil)")  # fmt: skip
    chips.render()
    explanation.render()
    stats.render()
    gr.Markdown(
        "Text is normalized first (Unicode NFC, invisible characters removed), as in training. "
        "*Tokens per word* is fertility: lower means shorter sequences. Characters are Unicode code points."
    )

    # Event handlers: when the event fires, Gradio calls run() with the current value of each input
    # component and puts the returned values into the output components, in order.
    button.click(run, inputs=text, outputs=[chips, explanation, stats], api_name="tokenize")
    text.submit(run, inputs=text, outputs=[chips, explanation, stats], api_visibility="private")  # Enter in the textbox
    demo.load(run, inputs=text, outputs=[chips, explanation, stats], api_visibility="private")  # fill the page on first load

if __name__ == "__main__":
    demo.launch(css=CSS)
