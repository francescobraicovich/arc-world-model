"""Build each module from the config.

Every stage that needs a state encoder used to construct one itself, from its
own reading of the config, which is how two scripts can end up with subtly
different encoders while appearing to share one. Each module is built in exactly
one place here, so a config key is read the same way wherever it is used.
"""
from src.dreamer.nn.action_embed import ActionEmbedder, VariationalActionEmbedder
from src.dreamer.nn.baselines import ActionCNN
from src.dreamer.nn.state_encoder import StateEncoder
from src.dreamer.nn.blocks import PreNormTransformerBlock
from src.dreamer.nn.prediction_heads import ColourHead, FlatNextStateHead, MaskHead, NextStateHead, RewardHead

ACTION_EMBEDDER_CONFIG_KEYS = {"color": "action_color_embedder",
                               "selection": "action_selection_embedder",
                               "transform": "action_transform_embedder"}


def image_size(config):
    return config["encoder_params"]["image_size"]


def state_encoder(config):
    return StateEncoder(image_size=image_size(config),
                        input_channels=config["encoder_params"]["input_channels"],
                        latent_dim=config["latent_dim"],
                        encoder_params=config["encoder_params"])


def action_embedder(config, which):
    params = config["action_embedders"][ACTION_EMBEDDER_CONFIG_KEYS[which]]
    vae = config.get("action_vae") or {}
    if vae.get("enabled"):
        return VariationalActionEmbedder(num_actions=params["num_actions"], embed_dim=params["embed_dim"],
                                         dropout_p=params["dropout_p"],
                                         logvar_init=vae.get("logvar_init", -4.0))
    return ActionEmbedder(num_actions=params["num_actions"], embed_dim=params["embed_dim"],
                          dropout_p=params["dropout_p"])


def num_actions(config, which):
    return config["action_embedders"][ACTION_EMBEDDER_CONFIG_KEYS[which]]["num_actions"]


# --- the heads, which work on tokens rather than a pooled latent ---
# `num_prefix_tokens` comes from the encoder that produced the tokens, not from
# the config, so the two cannot disagree about where the grid starts.

def embed_dim(config, which):
    return config["action_embedders"][ACTION_EMBEDDER_CONFIG_KEYS[which]]["embed_dim"]


def color_head(config, num_prefix_tokens):
    params = config["world_model"]["color_head"]
    return ColourHead(dim=config["latent_dim"], action_embed_dim=embed_dim(config, "color"),
                      num_colors=config["num_arc_colors"], num_prefix_tokens=num_prefix_tokens,
                      depth=params["depth"], heads=params["heads"], mlp_dim=params["mlp_dim"],
                      dropout=params["dropout"])


def mask_head(config, num_prefix_tokens):
    params = config["world_model"]["mask_head"]
    return MaskHead(dim=config["latent_dim"], action_embed_dim=embed_dim(config, "selection"),
                    num_colors=config["num_arc_colors"], num_prefix_tokens=num_prefix_tokens,
                    depth=params["depth"], heads=params["heads"], mlp_dim=params["mlp_dim"],
                    dropout=params["dropout"])


def next_state_head(config, num_prefix_tokens):
    params = config["world_model"]["next_state_head"]
    return NextStateHead(dim=config["latent_dim"], action_embed_dim=embed_dim(config, "transform"),
                         num_colors=config["num_arc_colors"],
                         vocab_size=config["encoder_params"]["colors_vocab_size"],
                         num_prefix_tokens=num_prefix_tokens, depth=params["depth"],
                         heads=params["heads"], mlp_dim=params["mlp_dim"],
                         dropout=params["dropout"], pointer=params.get("pointer", False))


def target_block(config):
    """The one block applied to the target's tokens after the shared encoder (config `reward_head`)."""
    params = config["reward_head"]
    return PreNormTransformerBlock(emb_dim=config["latent_dim"], heads=params["heads"], mlp_dim=params["mlp_dim"],
                                   dropout=params["dropout"])


def reward_head(config, num_prefix_tokens):
    params = config["reward_head"]
    return RewardHead(dim=config["latent_dim"], vocab_size=config["encoder_params"]["colors_vocab_size"],
                      num_prefix_tokens=num_prefix_tokens, depth=params["depth"], heads=params["heads"],
                      mlp_dim=params["mlp_dim"], dropout=params["dropout"])


def flat_next_state_head(config, num_prefix_tokens):
    params = config["world_model"]["flat_head"]
    condition_dim = sum(embed_dim(config, which) for which in ACTION_EMBEDDER_CONFIG_KEYS)
    return FlatNextStateHead(dim=config["latent_dim"], condition_dim=condition_dim,
                             vocab_size=config["encoder_params"]["colors_vocab_size"],
                             num_prefix_tokens=num_prefix_tokens, depth=params["depth"],
                             heads=params["heads"], mlp_dim=params["mlp_dim"],
                             dropout=params["dropout"], pointer=params.get("pointer", False))


def action_cnn(config):
    params = config["cnn"]
    condition_dim = sum(embed_dim(config, which) for which in ACTION_EMBEDDER_CONFIG_KEYS)
    return ActionCNN(vocab_size=config["encoder_params"]["colors_vocab_size"],
                     condition_dim=condition_dim, channels=params["channels"],
                     depth=params["depth"])


EMBEDDERS = ACTION_EMBEDDER_CONFIG_KEYS
