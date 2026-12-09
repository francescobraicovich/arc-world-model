import torch
import torch.nn as nn

class ActionEmbedder(nn.Module):
    """
    Generic embedding layer for one-hot encoded actions or action indices,
    with optional dropout on the embeddings.

    This module supports two types of inputs:
      - Integer indices of shape (batch_size,) or (batch_size, seq_len)
      - One-hot encoded vectors of shape (batch_size, num_actions) or (batch_size, seq_len, num_actions)

    Args:
        num_actions (int): Total number of distinct actions.
        embed_dim (int): Dimension of the embedding space.
        dropout_p (float): Dropout probability applied to embeddings (default: 0.0).

    Usage:
        embedder = ActionEmbedder(num_actions=10, embed_dim=32, dropout_p=0.1)
        idx = torch.LongTensor([0, 3, 5])
        out = embedder(idx)

        one_hot = torch.eye(10)[idx]
        out = embedder(one_hot)
    """
    def __init__(self, num_actions: int, embed_dim: int, dropout_p: float = 0.0):
        super().__init__()
        self.num_actions = num_actions
        self.embed_dim = embed_dim
        self.dropout_p = dropout_p

        # learnable embedding matrix
        self.weight = nn.Parameter(torch.Tensor(num_actions, embed_dim))
        # dropout layer
        self.dropout = nn.Dropout(p=dropout_p)
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize embedding weights with a normal distribution."""
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / (self.embed_dim ** 0.5))

    def forward(self, actions):
        """
        Forward pass to embed actions and apply dropout.

        Args:
            actions (Tensor): Either LongTensor of indices or FloatTensor one-hot vectors.
        Returns:
            Tensor: Embedded representations of shape (..., embed_dim)
        """
        # Compute embeddings
        if actions.dtype in (torch.long, torch.int):
            embed = torch.nn.functional.embedding(actions, self.weight)
        else:
            # assume float one-hot vectors
            original_shape = actions.shape
            # reshape sequences to 2D if necessary
            if actions.dim() > 2:
                flat_batch = int(torch.prod(torch.tensor(original_shape[:-1])))
                one_hot_flat = actions.view(flat_batch, self.num_actions)
                embed_flat = one_hot_flat.matmul(self.weight)
                embed = embed_flat.view(*original_shape[:-1], self.embed_dim)
            else:
                embed = actions.matmul(self.weight)

        # Apply dropout
        return self.dropout(embed)

class VariationalActionEmbedder(ActionEmbedder):
    """An action embedding that is a distribution, not a point: a conditional VAE on the action.

    The looked-up row `e` is passed through two heads that give the mean and the
    log-variance of a Gaussian over a latent `z` of the same width. Training
    samples `z = mu + sigma * eps` (so the network must work for a cloud of
    latents around each action) and adds the KL to a standard normal, which stops
    the network from escaping the noise by scaling the rows apart and keeps the
    clouds of different actions overlapping. Where clouds overlap, the same latent
    is trained with different actions' effects as targets, and the best answer
    there is a blend: that is what gives the space slopes between actions.

    At evaluation `z = mu`. Soft actions (a probability vector over the rows, as
    the gradient search uses) work as before: the mix is taken in embedding
    space and then mapped to a mean.
    """

    def __init__(self, num_actions, embed_dim, dropout_p=0.0, logvar_init=-4.0):
        super().__init__(num_actions, embed_dim, dropout_p)
        self.mu_head = nn.Linear(embed_dim, embed_dim)
        self.logvar_head = nn.Linear(embed_dim, embed_dim)
        with torch.no_grad():
            self.mu_head.weight.copy_(torch.eye(embed_dim))
            self.mu_head.bias.zero_()
            self.logvar_head.weight.zero_()
            self.logvar_head.bias.fill_(logvar_init)
        self.kl = torch.zeros(())

    def forward(self, actions):
        e = super().forward(actions)
        mu, logvar = self.mu_head(e), self.logvar_head(e)
        # Mean over the batch, sum over latent dimensions: nats per sample.
        self.kl = 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1).sum(-1).mean()
        if self.training:
            return mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return mu


VAEActionEmbedder = VariationalActionEmbedder


if __name__ == "__main__":
    # simple sanity check
    embedder = ActionEmbedder(num_actions=5, embed_dim=8, dropout_p=0.2)
    idx = torch.LongTensor([0, 2, 4])
    print('Indices input:', embedder(idx).shape)
    oh = torch.eye(5)[idx]
    print('One-hot input:', embedder(oh).shape)
