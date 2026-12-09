import torch


def r2_score(y_true, y_pred):
    """Coefficient of determination. Returns 0.0 when the target is constant or the result is not finite."""
    total_sum_of_squares = torch.sum((y_true - torch.mean(y_true)) ** 2)
    residual_sum_of_squares = torch.sum((y_true - y_pred) ** 2)
    if total_sum_of_squares == 0:
        return 1.0 if residual_sum_of_squares == 0 else 0.0
    r2 = 1 - residual_sum_of_squares / total_sum_of_squares
    if torch.isnan(r2) or torch.isinf(r2):
        return 0.0
    return r2.item()
