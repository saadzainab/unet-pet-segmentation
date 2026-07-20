import torch


def dice_loss(pred, target, smooth=1):

    pred = torch.sigmoid(pred)# returns probabilities between 0 and 1 as unet returns logits = raw scores


    pred = pred.view(-1)
    target = target.view(-1)  # flatten the tensors to 1D for easier computation

    intersection = (pred * target).sum() # overlap between the predicted and target masks


    dice = (
        (2 * intersection + smooth)
        /
        (pred.sum() + target.sum() + smooth)
    )

    return 1 - dice