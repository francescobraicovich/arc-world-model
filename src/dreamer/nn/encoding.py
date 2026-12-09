"""Encode a grid of a batch together with its own metadata."""

GRID_FIELDS = {"": "state", "next": "next_state", "target": "target_state"}


def encode_grid(encoder, batch, device, which="", return_tokens=False):
    """Encode one grid of the batch with the statistics that belong to it.

    `which` is "" (the current state), "next" or "target". Reading the grid and
    its metadata from the same place is what stops a caller from encoding, say,
    next_state with the current state's shape and colour counts.

    With `return_tokens`, returns the whole token sequence and its padding mask
    rather than the pooled CLS latent.
    """
    suffix = f"_{which}" if which else ""
    if not getattr(encoder, "use_grid_statistics", True):
        # Statistics off: the encoder ignores them, and data v2 does not store them.
        return encoder(batch[GRID_FIELDS[which]].to(device), return_tokens=return_tokens)
    return encoder(
        batch[GRID_FIELDS[which]].to(device),
        shape_h=batch[f"shape_h{suffix}"].to(device),
        shape_w=batch[f"shape_w{suffix}"].to(device),
        num_unique_colors=batch[f"num_colors_grid{suffix}"].to(device),
        most_common_color=batch[f"most_present_color{suffix}"].to(device),
        least_common_color=batch[f"least_present_color{suffix}"].to(device),
        return_tokens=return_tokens,
    )
