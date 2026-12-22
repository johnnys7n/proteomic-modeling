from pathlib import Path
from tempfile import mkdtemp

from proteomic_modeling.data import join_samples, read_table


def join_files(samples, left, metadata, right):
    rows = join_samples(
        read_table(samples, [left]), read_table(metadata, [right]), left, right
    )
    output = Path(mkdtemp()) / "joined.csv"
    rows.to_csv(output, index=False)
    return str(output), int(rows.match.eq("left_only").sum())


def build_app():
    import gradio as gr

    return gr.Interface(
        join_files,
        [
            gr.File(label="Samples"),
            gr.Textbox(label="Sample key"),
            gr.File(label="Metadata"),
            gr.Textbox(label="Metadata key"),
        ],
        [gr.File(label="Joined samples"), gr.Number(label="Unmatched samples")],
        title="Join sample metadata",
    )


if __name__ == "__main__":
    build_app().launch(share=False)
