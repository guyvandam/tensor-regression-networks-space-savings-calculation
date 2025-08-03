import torch.nn as nn


def numel(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def pct_savings(baseline: int, new: int) -> float:
    return ((baseline - new) / baseline) * 100


def save_md_table(
    filename: str,
    table_data: list[tuple],
    headers: list[str],
    baseline_numel: int,
    baseline_head_numel: int,
    model_name: str,
    table_number: str,
) -> None:
    """Generic function to save markdown table with results."""
    # create markdown table
    header_row = "| " + " | ".join(headers) + " |\n"
    separator_row = "|" + "|".join(["-" * (len(h) + 2) for h in headers]) + "|\n"

    md_table = header_row + separator_row

    for row in table_data:
        formatted_row = (
            "| "
            + " | ".join(
                [
                    str(item) if not isinstance(item, float) else f"{item:.1f}"
                    for item in row
                ]
            )
            + " |\n"
        )
        md_table += formatted_row

    # save to file
    with open(filename, "w") as f:
        f.write(
            f"{model_name} numel: {baseline_numel:,} | of which FC head numel: {baseline_head_numel:,} which accounts for {((baseline_head_numel / baseline_numel) * 100):.1f}% of the baseline parameters\n\n"
        )
        f.write(f"# {table_number}\n")
        f.write(md_table)
