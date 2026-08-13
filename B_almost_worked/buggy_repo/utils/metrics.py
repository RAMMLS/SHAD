from torch import Tensor


def accuracy(predictions: Tensor, targets: Tensor) -> float:
    """Compute the fraction of correctly classified messages."""
    return (predictions == targets).float().mean().item()


def macro_f1(predictions: Tensor, targets: Tensor, num_classes: int = 3) -> float:
    """Compute a per-class F1 average from predicted and true class IDs."""
    scores = []
    for class_id in range(num_classes):
        true_positive = ((predictions == class_id) & (targets == class_id)).sum().item()
        false_positive = ((predictions == class_id) & (targets != class_id)).sum().item()
        false_negative = ((predictions != class_id) & (targets == class_id)).sum().item()
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        scores.append(2.0 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / num_classes
