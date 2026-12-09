"""The world model, trained end to end in grid space.

One pass: encode the grid to tokens, predict which colour the colour function
picks, use that to predict the selection mask cell by cell, then use the colour,
the mask and the transform to predict the next grid cell by cell. The three
losses are summed and the gradient reaches the encoder through all of them.

Each head hands its refined token sequence to the next, so what passes down the
chain is everything the previous head computed and not just the 12 numbers or
100 numbers it was scored on. See `nn/prediction_heads.py`; an ablation of a trained
checkpoint (`scripts/world_model/ablate_chain.py`) measures how much each of those channels carries.

Three things distinguish it from predicting in a pooled latent space:

* the encoder's whole token sequence is used, not its CLS token, so *where*
  something is survives into every head;
* the mask is predicted as a per-cell logit and scored with binary
  cross-entropy against the true mask, so there is no mask encoder, no mask
  decoder and no latent mask width to keep in step;
* the next state is scored as cross-entropy over colours per cell, not as a
  distance in latent space, so there is no EMA target encoder and no way for
  the representation to collapse into an easy answer.

`changed_accuracy` is the metric to watch. Only ~31% of cells change, so
`cell_accuracy` and the loss are both dominated by cells whose right answer is
"unchanged": copying the input scores `copy_accuracy`, reported alongside, and
zero on `changed_accuracy`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dreamer.data.buffer import reward_statistics
from src.dreamer.data.holdout import triple_ids
from src.dreamer.losses.grid import PAD_VALUE, grid_cross_entropy
from src.dreamer.nn import build
from src.dreamer.nn.action_embed import ActionEmbedder
from src.dreamer.nn.encoding import encode_grid
from src.dreamer.stages.base import EncoderStage, StepOutput
from src.dreamer.utils import one_hot


def predicted_next_state(next_state_logits, state):
    """The next grid the model predicts, padded exactly like the grid it came from.

    The next-state loss ignores padding, so the head is never told what to emit
    on a padded cell and its argmax there is arbitrary. That is safe only
    because padding is *copied* from the input rather than predicted, which is
    what `WorldModelStage.check_padding` insists on.

    So anything reading a predicted grid goes through here rather than taking
    the argmax itself. It matters most for the thing this model exists to do:
    roll it forward several steps, feeding each predicted grid back into the
    encoder, where an arbitrary cell would stop being ignorable and become a
    real colour.
    """
    rows = state.shape[0]
    # Class c + 1 means colour c; class 0 is padding (see grid_cross_entropy).
    # Class 0 is never a target, so its logit is untrained and must not win the
    # argmax on a real cell: a predicted -1 inside the grid would be read back
    # as padding by the next step of a rollout.
    predicted = next_state_logits[..., 1:].argmax(dim=-1).view(rows, -1)
    return predicted.where(state.view(rows, -1) != PAD_VALUE,
                           torch.full_like(predicted, PAD_VALUE))


class WorldModelStage(EncoderStage):
    name = "world_model"
    checkpoint_name = "best_model_world_model.pth"
    # Links of the chain to feed the truth instead of a prediction; see
    # `predict`. Empty while training. scripts/evaluate.py sets it.
    oracle = ()
    # One embedding row per whole action instead of one per factor (config `action_embedding: holistic`).
    holistic = False
    # A head that predicts the step's reward from the predicted next grid and the target (config `reward_head`).
    predicts_reward = False

    def setup(self, config, device, train_subset):
        self.height, self.width = config["encoder_params"]["image_size"]
        self.num_arc_colors = config["num_arc_colors"]
        self.num_color_fns = build.num_actions(config, "color")
        self.num_selection_fns = build.num_actions(config, "selection")
        self.num_transform_fns = build.num_actions(config, "transform")
        self.weights = config["loss_weights"]
        # Feed the true mask to the next-state head for this fraction of samples
        # *while training*; validation always uses the predicted mask. 0 is the
        # end-to-end model. See configs/world_model.yaml.
        self.teacher_forcing = config["teacher_forcing"]
        self.check_padding(train_subset, config["buffer_path"])

        state_encoder = self.build_encoder()
        self.holistic = config.get("action_embedding", "compositional") == "holistic"
        if self.holistic and (config.get("action_vae") or {}).get("enabled"):
            raise ValueError("action_embedding: holistic has no variational form")
        prefix = state_encoder.num_prefix_tokens
        self.modules = {"state_encoder": state_encoder, **self.build_embedders(config, device)}
        self.modules.update({
            "color_head": build.color_head(config, prefix).to(device),
            "mask_head": build.mask_head(config, prefix).to(device),
            "next_state_head": build.next_state_head(config, prefix).to(device),
        })
        # Built last, so the modules above draw the same initial weights with and without the reward head.
        self.predicts_reward = bool((config.get("reward_head") or {}).get("enabled"))
        if self.predicts_reward:
            self.modules["target_block"] = build.target_block(config).to(device)
            self.modules["reward_head"] = build.reward_head(config, prefix).to(device)
            if "reward" in train_subset.dataset.data:      # absent when a trained run is loaded without its rewards
                mean, std = reward_statistics(train_subset)
                self.modules["reward_head"].mean.fill_(mean)
                self.modules["reward_head"].std.fill_(std)
        self.trainable = dict(self.modules)
        self.color_criterion = nn.CrossEntropyLoss()

    def build_embedders(self, config, device):
        """The action embedders. Compositional: one table per factor (23, 5 and 18 rows). Holistic: one table with a
        row per whole action (23 x 5 x 18 = 2,070 rows), as wide as the three together and cut into the three
        slices the colour, mask and next-state heads read, so the heads see the same shapes either way."""
        if not self.holistic:
            return {"colour_embedder": build.action_embedder(config, "color").to(device),
                    "selection_embedder": build.action_embedder(config, "selection").to(device),
                    "transform_embedder": build.action_embedder(config, "transform").to(device)}
        widths = [build.embed_dim(config, which) for which in ("color", "selection", "transform")]
        params = config["action_embedders"]["action_color_embedder"]
        total = self.num_color_fns * self.num_selection_fns * self.num_transform_fns
        self.slices = dict(zip(("color", "selection", "transform"),
                               [(sum(widths[:i]), sum(widths[:i + 1])) for i in range(3)]))
        embedder = ActionEmbedder(total, sum(widths), params["dropout_p"])
        # The table is three times as wide, which would shrink the default initial scale (1 / sqrt(width)); keep the
        # per-slice scale of the compositional tables so the heads start from inputs of the same size.
        torch.nn.init.normal_(embedder.weight, std=config.get("holistic_init_std") or 1.0 / widths[0] ** 0.5)
        return {"action_embedder": embedder.to(device)}

    @staticmethod
    def check_padding(train_subset, buffer_path):
        """The next grid and the mask must be padded exactly like the current grid.

        Everything here assumes it: the padding mask comes from the current
        state and is then used to score the mask and the next state. It holds
        for the buffers this was written against, where no action changes the
        grid's shape, but it is a property of the DSL rather than of the code,
        so a buffer that broke it would otherwise train against padding.
        """
        data = train_subset.dataset.data
        padded = data["state"] == PAD_VALUE
        for field in ("next_state", "selection_mask"):
            if not torch.equal(padded, data[field] == PAD_VALUE):
                raise ValueError(
                    f"{buffer_path}: '{field}' is not padded like 'state'. The world model "
                    "scores both against the current grid's padding, so they must agree.")

    def kl_term(self):
        """The action VAE's KL, weighted and warmed up, or zero when the embeddings are plain."""
        vae = self.config.get("action_vae") or {}
        if not vae.get("enabled"):
            return torch.zeros((), device=self.device), 0.0
        kl = sum(self.modules[name].kl for name in ("colour_embedder", "selection_embedder", "transform_embedder"))
        warm = max(1, vae.get("warmup_steps", 0))
        scale = min(1.0, self._steps / warm) if warm > 1 else 1.0
        return vae["kl_weight"] * scale * kl, float(kl.detach())

    _steps = 0

    def after_step(self):
        self._steps += 1

    def embed_action(self, which, batch):
        if self.holistic:
            actions = triple_ids({"action_colour": batch["action_colour"], "action_selection": batch["action_selection"],
                                  "action_transform": batch["action_transform"]},
                                 self.num_selection_fns, self.num_transform_fns).to(self.device)
            low, high = self.slices[which]
            return self.modules["action_embedder"](actions)[..., low:high]
        field, size = {"color": ("action_colour", self.num_color_fns),
                       "selection": ("action_selection", self.num_selection_fns),
                       "transform": ("action_transform", self.num_transform_fns)}[which]
        embedder = self.modules[{"color": "colour_embedder", "selection": "selection_embedder",
                                 "transform": "transform_embedder"}[which]]
        return embedder(one_hot(batch[field].to(self.device), size))

    def predict(self, batch, oracle=()):
        """Logits for the colour, the mask and the next grid.

        `oracle` may name "colour" and/or "mask": that link of the chain is fed
        the true value instead of the prediction, which is how
        `scripts/evaluate.py` measures what each upstream head costs the one
        below it. Only the batch's grids, metadata and actions are read unless
        an oracle asks for its target -- a rollout can pass a predicted grid.

        With a reward head, and a `target_state` in the batch, also the predicted reward in normalised units
        (`reward`). While training, the head reads the current grid's tokens and the predicted next grid without
        sending gradient back into them, so the reward loss reaches the world model only through the target's
        encoding; outside training nothing is cut, so the reward is differentiable in the action.
        """
        device, modules = self.device, self.modules
        state = batch["state"].to(device)
        rows = state.shape[0]

        tokens, pad_mask = encode_grid(modules["state_encoder"], batch, device, return_tokens=True)
        state_tokens, state_pad_mask = tokens, pad_mask

        # Each head starts from the sequence the previous one refined, not from
        # the encoder again, so the only thing discarded between them is nothing.
        colour_embedding = self.embed_action("color", batch)
        color_logits, tokens = modules["color_head"](tokens, pad_mask, colour_embedding, state)
        color_probabilities = color_logits.softmax(dim=1)
        if "colour" in oracle:
            color_probabilities = F.one_hot(batch["colour"].to(device), self.num_arc_colors).float()

        selection_embedding = self.embed_action("selection", batch)
        mask_logits, tokens = modules["mask_head"](
            tokens, pad_mask, color_probabilities, selection_embedding)

        mask_input = mask_logits.sigmoid()
        if "mask" in oracle or (self.training and self.teacher_forcing > 0):
            mask_target = (batch["selection_mask"].to(device).view(rows, -1) == 1).float()
            if "mask" in oracle:
                mask_input = mask_target
            else:
                true_mask = (torch.rand(rows, 1, device=device) < self.teacher_forcing).float()
                mask_input = true_mask * mask_target + (1 - true_mask) * mask_input

        transform_embedding = self.embed_action("transform", batch)
        next_state_logits = modules["next_state_head"](
            tokens, pad_mask, color_probabilities, mask_input, transform_embedding, state
        ).view(rows, self.height, self.width, -1)
        out = {"color_logits": color_logits, "mask_logits": mask_logits, "next_state_logits": next_state_logits}
        if self.predicts_reward and "target_state" in batch:
            out["reward"] = self.predict_reward(batch, state_tokens, state_pad_mask, next_state_logits)
        return out

    def predict_reward(self, batch, state_tokens, state_pad_mask, next_state_logits):
        """The reward head's reading of (current grid, predicted next grid, target), in normalised units."""
        modules, rows = self.modules, len(state_tokens)
        prefix = modules["state_encoder"].num_prefix_tokens
        padded = state_pad_mask[:, prefix:]
        # Class 0 (padding) is never a target of the next-state loss, so its logit is untrained: the probabilities
        # are over the colours, and a padded cell is padding with certainty (see `predicted_next_state`).
        logits = next_state_logits.reshape(rows, self.height * self.width, -1)
        probabilities = torch.cat([torch.zeros_like(logits[..., :1]), logits[..., 1:].float().softmax(dim=-1)], dim=-1)
        padding = F.one_hot(torch.zeros_like(padded, dtype=torch.long), probabilities.shape[-1]).to(probabilities.dtype)
        probabilities = torch.where(padded.unsqueeze(-1), padding, probabilities)
        if self.training:
            state_tokens, probabilities = state_tokens.detach(), probabilities.detach()
        target_tokens, target_pad_mask = encode_grid(modules["state_encoder"], batch, self.device, which="target",
                                                     return_tokens=True)
        target_tokens = modules["target_block"](target_tokens, src_key_padding_mask=target_pad_mask)
        return modules["reward_head"](state_tokens, probabilities.to(state_tokens.dtype), target_tokens,
                                      padded & target_pad_mask[:, prefix:])

    def forward(self, batch):
        device = self.device
        state = batch["state"].to(device)
        next_state = batch["next_state"].to(device)
        target_colour = batch["colour"].to(device)
        rows = state.shape[0]
        out = self.predict(batch, self.oracle)
        color_logits, mask_logits = out["color_logits"], out["mask_logits"]
        next_state_logits = out["next_state_logits"]
        color_loss = self.color_criterion(color_logits, target_colour)

        # Padding cells have no mask to predict. They are scored as zeros and
        # then weighted out, rather than indexed out, so the shapes stay static
        # and a padded target can never reach the loss.
        cells = (state.view(rows, -1) != PAD_VALUE).float()
        mask_target = (batch["selection_mask"].to(device).view(rows, -1) == 1).float()
        per_cell = F.binary_cross_entropy_with_logits(mask_logits, mask_target, reduction="none")
        mask_loss = (per_cell * cells).sum() / cells.sum()
        next_state_loss = grid_cross_entropy(next_state_logits, next_state)

        loss = (self.weights["color"] * color_loss + self.weights["mask"] * mask_loss
                + self.weights["next_state"] * next_state_loss)
        kl_loss, kl_value = self.kl_term()
        if self.training:
            loss = loss + kl_loss
        reward_metrics = {}
        if self.predicts_reward:
            # A robust loss on the normalised reward: one-colour steps cost 100, which makes the targets heavy-tailed.
            head = self.modules["reward_head"]
            reward = batch["reward"].to(device)
            reward_loss = F.smooth_l1_loss(out["reward"].float(), (reward - head.mean) / head.std)
            loss = loss + self.weights.get("reward", 1.0) * reward_loss
            reward_metrics = {"reward_loss": reward_loss.item(),
                              "reward_error": (out["reward"].float() * head.std + head.mean - reward).abs().mean().item()}
        return StepOutput(loss=loss,
                          metrics={"color_loss": color_loss.item(), "mask_loss": mask_loss.item(),
                                   "next_state_loss": next_state_loss.item(), "kl": kl_value,
                                   "color_accuracy": (color_logits.argmax(dim=1)
                                                      == target_colour).float().mean().item(), **reward_metrics},
                          collect=self.counts(state, next_state, next_state_logits, cells.bool(),
                                              mask_logits, mask_target))

    @staticmethod
    def counts(state, next_state, next_state_logits, cells, mask_logits=None, mask_target=None):
        """Per-sample tallies, so the epoch's ratios divide real totals.

        Accuracy over cells cannot be averaged batch by batch the way a
        per-sample ratio can: grids differ in how many cells they have and in
        how many of them change, so the counts are carried to `epoch_metrics`
        and divided there.
        """
        with torch.no_grad():
            rows = state.shape[0]
            predicted = predicted_next_state(next_state_logits, state)
            correct = (predicted == next_state.view(rows, -1)) & cells
            changed = (next_state.view(rows, -1) != state.view(rows, -1)) & cells
            counts = {"cell_correct": correct.sum(1), "cell_total": cells.sum(1),
                      "changed_correct": (correct & changed).sum(1), "changed_total": changed.sum(1),
                      # The whole grid right, padding included by construction.
                      "exact": (correct | ~cells).all(1).long()}
            if mask_logits is None:
                return counts
            predicted_mask, true_mask = mask_logits > 0, mask_target.bool()
            return {**counts,
                    "mask_correct": ((predicted_mask == true_mask) & cells).sum(1),
                    "mask_true_positive": (predicted_mask & true_mask & cells).sum(1),
                    "mask_false_positive": (predicted_mask & ~true_mask & cells).sum(1),
                    "mask_false_negative": (~predicted_mask & true_mask & cells).sum(1)}

    def epoch_metrics(self, metrics, collected):
        total = {key: value.sum().item() for key, value in collected.items()}

        def ratio(numerator, denominator):
            return numerator / denominator if denominator else 0.0

        metrics = {**metrics,
                   "cell_accuracy": ratio(total["cell_correct"], total["cell_total"]),
                   # The share of cells the action leaves alone: what you score by
                   # returning the input unchanged. `cell_accuracy` below it is
                   # not worth anything.
                   "copy_accuracy": 1.0 - ratio(total["changed_total"], total["cell_total"]),
                   "changed_accuracy": ratio(total["changed_correct"], total["changed_total"]),
                   "exact_match": ratio(total["exact"], len(collected["exact"]))}
        if "mask_true_positive" not in total:
            return metrics
        true_positive = total["mask_true_positive"]
        return {**metrics,
                "mask_accuracy": ratio(total["mask_correct"], total["cell_total"]),
                "mask_f1": ratio(2 * true_positive, 2 * true_positive
                                 + total["mask_false_positive"] + total["mask_false_negative"])}


class FlatWorldModelStage(WorldModelStage):
    """The chain's encoder and copy path, with the colour and mask heads taken out.

    One head maps (grid tokens, all three action embeddings) to the next grid,
    trained on the next-state loss alone. See `FlatNextStateHead`.
    """

    name = "flat_world_model"
    checkpoint_name = "best_model_flat_world_model.pth"

    def setup(self, config, device, train_subset):
        self.height, self.width = config["encoder_params"]["image_size"]
        self.num_arc_colors = config["num_arc_colors"]
        self.num_color_fns = build.num_actions(config, "color")
        self.num_selection_fns = build.num_actions(config, "selection")
        self.num_transform_fns = build.num_actions(config, "transform")
        self.check_padding(train_subset, config["buffer_path"])

        state_encoder = self.build_encoder()
        self.modules = {
            "state_encoder": state_encoder,
            "colour_embedder": build.action_embedder(config, "color").to(device),
            "selection_embedder": build.action_embedder(config, "selection").to(device),
            "transform_embedder": build.action_embedder(config, "transform").to(device),
            "next_state_head": build.flat_next_state_head(
                config, state_encoder.num_prefix_tokens).to(device),
        }
        self.trainable = dict(self.modules)

    def action_condition(self, batch):
        return torch.cat([self.embed_action(which, batch)
                          for which in ("color", "selection", "transform")], dim=-1)

    def predict(self, batch, oracle=()):
        if oracle:
            raise ValueError(f"{self.name} has no colour or mask to replace with an oracle")
        state = batch["state"].to(self.device)
        tokens, pad_mask = encode_grid(self.modules["state_encoder"], batch, self.device,
                                       return_tokens=True)
        logits = self.modules["next_state_head"](tokens, pad_mask, self.action_condition(batch), state)
        return {"next_state_logits": logits.view(state.shape[0], self.height, self.width, -1)}

    def forward(self, batch):
        state = batch["state"].to(self.device)
        next_state = batch["next_state"].to(self.device)
        logits = self.predict(batch)["next_state_logits"]
        loss = grid_cross_entropy(logits, next_state)
        grid_loss = loss.item()
        kl_loss, kl_value = self.kl_term()
        if self.training:
            loss = loss + kl_loss
        cells = state.view(state.shape[0], -1) != PAD_VALUE
        return StepOutput(loss=loss, metrics={"next_state_loss": grid_loss, "kl": kl_value},
                          collect=self.counts(state, next_state, logits, cells))


class CNNWorldModelStage(FlatWorldModelStage):
    """The simple reference: a FiLM-conditioned residual CNN. See `nn/baselines.py`."""

    name = "cnn_world_model"
    checkpoint_name = "best_model_cnn_world_model.pth"

    def setup(self, config, device, train_subset):
        self.height, self.width = config["encoder_params"]["image_size"]
        self.num_arc_colors = config["num_arc_colors"]
        self.num_color_fns = build.num_actions(config, "color")
        self.num_selection_fns = build.num_actions(config, "selection")
        self.num_transform_fns = build.num_actions(config, "transform")
        self.check_padding(train_subset, config["buffer_path"])
        self.modules = {
            "colour_embedder": build.action_embedder(config, "color").to(device),
            "selection_embedder": build.action_embedder(config, "selection").to(device),
            "transform_embedder": build.action_embedder(config, "transform").to(device),
            "cnn": build.action_cnn(config).to(device),
        }
        self.trainable = dict(self.modules)

    def predict(self, batch, oracle=()):
        if oracle:
            raise ValueError(f"{self.name} has no colour or mask to replace with an oracle")
        state = batch["state"].to(self.device)
        logits = self.modules["cnn"](state, self.action_condition(batch))
        return {"next_state_logits": logits.view(state.shape[0], self.height, self.width, -1)}
